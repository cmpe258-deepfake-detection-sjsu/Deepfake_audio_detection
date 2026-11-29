"""
CMPE 258 - can codec-augmented training fix XLS-R's C07 false alarms?
=====================================================================

Question: XLS-R (frozen) rejects about half of genuine C07 speech at a fixed
threshold. If we retrain only its small head on a mix of clean and
MP3+Encodec-compressed TRAINING audio, does it stop rejecting genuine C07
speech, and what does that cost in fakes accepted?

Rules that keep this honest:
  * Eval is test-only. Training audio comes from ASVspoof 5 TRAIN, compressed
    by us. Codec settings come from the ASVspoof 5 paper's published ranges
    (MP3 first, then Encodec), not from eval files.
  * Shriya's 40 held-out training speakers are excluded (train_kept_speakers.txt).
  * Fair comparison: a BASELINE head (clean only) and an AUGMENTED head (each
    file shown clean or compressed with probability 0.5) see the same files,
    the same number of updates, the same seeds and the same recipe as
    Zahira's head (baselines/zahira_ssl.py: 64,600-sample crop, 25 layers
    mean+std pooled, AdamW lr 1e-3, wd 1e-4, batch 256). Fixed epochs, no
    early stopping, so neither head gets a selection advantage.
  * Each head's threshold is its EER point on CLEAN validation audio from
    held-apart training speakers, then locked for all eval conditions.
  * Eval set: Shriya's boundary-matched VAD audio, uncoded and C07 versions of
    the same 5,000 originals. Trimmed, but C07 boundaries matched the
    originals in the VAD check, and every head is scored on the same files.
    Zahira's original head on these files (xlsr_eval_vad_trimmed.tsv, dev
    threshold 1.1714) is shown as the reference.

Run in Colab with Drive mounted. On a GPU it runs the full size (about 2 hours
on a T4); on CPU it runs a smaller subset (about 3 hours). Resumable: the
compressed audio and the XLS-R features are saved to Drive in chunks, so after
a disconnect you rerun the script and it picks up where it stopped (only the
training tar is downloaded again).

  PART 0  find inputs
  PART 1  download and unpack one training tar
  PART 2  choose a balanced subset of kept speakers; split train/val by speaker
  PART 3  make MP3 -> Encodec copies (settings drawn from the published ranges)
  PART 4  XLS-R features: train clean, train coded, eval uncoded and C07
  PART 5  train baseline and augmented heads, 3 seeds each
  PART 6  results: four numbers per head, with speaker-bootstrap intervals
"""

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from torch import nn

# ------------------------------------------------------------------- config
DRIVE = '/content/drive/MyDrive'
SHRIYA = f'{DRIVE}/shriya_aasist'
OUT = f'{DRIVE}/c07_mitigation'                 # small results and settings
WORK = '/content/c07work'                       # big files, Colab disk
TRAIN_TARS = ['flac_T_aa.tar']                  # add 'flac_T_ab.tar' for more bona fide
ZENODO = 'https://zenodo.org/records/14498691/files/{}?download=1'

GPU = torch.cuda.is_available()
# Size: full on a GPU; a smaller run on CPU (about 3 hours on Colab's free CPU).
MAX_BONAFIDE = 6000 if GPU else 1000      # cap per class in the training subset
EVAL_ORIGINALS = None if GPU else 1000    # eval originals to use (None = all 5,000)
SIZE_TAG = f'b{MAX_BONAFIDE}_e{EVAL_ORIGINALS or "all"}'
FEAT_DIR = f'{OUT}/features_{SIZE_TAG}'   # on Drive, saved in chunks, so a disconnect resumes
CHUNK = 250
VAL_SPEAKER_FRAC = 0.15
SEEDS = (258, 259, 260)
EPOCHS = 10
BATCH = 256
P_CODED = 0.5                 # augmented head: chance a file is shown compressed
B_BOOT = 1000
XLSR = 'facebook/wav2vec2-xls-r-300m'
SR = 16000
CROP = 64600

# ASVspoof 5 database paper, Table 3: C05 MP3 45-256 kbit/s, C04 Encodec 1.5-24 kbit/s,
# C07 = MP3 then Encodec. LAME at 16 kHz tops out at 160 kbit/s, so we stop there.
MP3_KBPS = [48, 56, 64, 80, 96, 112, 128, 144, 160]
ENCODEC_KBPS = [1.5, 3.0, 6.0, 12.0, 24.0]
ZAHIRA_DEV_THRESHOLD = 1.1714

PROTO_COLS = ['SPEAKER_ID', 'FLAC_FILE_NAME', 'SPEAKER_GENDER', 'CODEC', 'CODEC_Q',
              'CODEC_SEED', 'ATTACK_TAG', 'ATTACK_LABEL', 'KEY', 'TMP']


def say(title):
    print(f'\n\n{title}\n' + '=' * len(title))


def find_file(root, name):
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        if name in filenames:
            return os.path.join(dirpath, name)
    return None


def read_proto(path):
    return pd.read_csv(path, sep=r'\s+', header=None, names=PROTO_COLS, dtype=str)


def crop(w):
    """Zahira's prepare_waveform: mono, tile if short, first 64,600 samples."""
    if w.ndim > 1:
        w = w.mean(axis=1)
    if w.size == 0:
        return np.zeros(CROP, 'float32')
    if w.size < CROP:
        w = np.tile(w, CROP // w.size + 1)
    return np.ascontiguousarray(w[:CROP], dtype='float32')


def load16(path):
    w, sr = sf.read(path, dtype='float32')
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR:
        w = torchaudio.functional.resample(torch.from_numpy(w), sr, SR).numpy()
    return w


# ------------------------------------------------------------------- PART 0
def fetch_train_protocol():
    """The train protocol isn't in Shriya's folder: take it from the official protocols archive."""
    saved = os.path.join(OUT, 'ASVspoof5.train.tsv')
    if os.path.exists(saved):
        return saved
    arch = os.path.join(WORK, 'ASVspoof5_protocols.tar.gz')
    print('  train protocol not in shriya_aasist: downloading the protocols archive from Zenodo ...')
    urllib.request.urlretrieve(ZENODO.format('ASVspoof5_protocols.tar.gz'), arch)
    with tarfile.open(arch) as tf:
        names = [m for m in tf.getmembers() if m.isfile() and m.name.endswith('.tsv')
                 and 'train' in os.path.basename(m.name).lower()
                 and '..' not in m.name and not m.name.startswith('/')]
        print('  train files in the archive: ' + ', '.join(os.path.basename(m.name) for m in names))
        pick = [m for m in names if os.path.basename(m.name) == 'ASVspoof5.train.tsv'] or names
        if not pick:
            return None
        with tf.extractfile(pick[0]) as src, open(saved, 'wb') as dst:
            shutil.copyfileobj(src, dst)
    return saved


def part0():
    say('PART 0. INPUTS')
    if shutil.which('ffmpeg') is None:
        raise SystemExit('  [FAIL] ffmpeg missing. Run: !apt-get -qq install ffmpeg')
    if GPU:
        print(f'  GPU: {torch.cuda.get_device_name(0)}; full-size run ({SIZE_TAG})')
    else:
        torch.set_num_threads(os.cpu_count() or 2)
        print(f'  CPU run ({SIZE_TAG}): smaller subset, roughly 3 hours. Keep this tab open;')
        print('  if the session drops, rerun the script and it resumes from the saved chunks.')
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    p = {
        'train_proto': find_file(SHRIYA, 'ASVspoof5.train.tsv'),
        'eval_proto': find_file(SHRIYA, 'ASVspoof5.eval.track_1.tsv'),
        'kept': find_file(SHRIYA, 'train_kept_speakers.txt'),
        'vad_sel': find_file(SHRIYA, 'vad_selection.tsv'),
        'trimmed_dir': os.path.join(SHRIYA, 'vad', 'trimmed_audio'),
        'zahira_trimmed': find_file(DRIVE + '/XLS-R', 'xlsr_eval_vad_trimmed.tsv'),
    }
    if p['train_proto'] is None:
        p['train_proto'] = fetch_train_protocol()
    for k, v in p.items():
        ok = v is not None and os.path.exists(v)
        print(f'    [{"PASS" if ok else "MISSING"}] {k:<15} {v}')
    need = ['train_proto', 'eval_proto', 'kept', 'vad_sel', 'trimmed_dir']
    if any(p[k] is None or not os.path.exists(p[k]) for k in need):
        raise SystemExit('  A required input is missing. Paste this output.')
    if p['zahira_trimmed'] is None:
        print('    [NOTE] no xlsr_eval_vad_trimmed.tsv: the reference row will be skipped.')
    return p


# ------------------------------------------------------------------- PART 1
def part1():
    say('PART 1. TRAINING AUDIO')
    audio_root = os.path.join(WORK, 'train_audio')
    done = os.path.join(audio_root, '.done')
    if os.path.exists(done):
        n = sum(len(f) for _, _, f in os.walk(audio_root))
        print(f'  already unpacked ({n:,} files)')
        return audio_root
    os.makedirs(audio_root, exist_ok=True)
    for tar_name in TRAIN_TARS:
        tar_path = os.path.join(WORK, tar_name)
        if not os.path.exists(tar_path):
            print(f'  downloading {tar_name} from Zenodo ...')
            t0 = time.time()
            urllib.request.urlretrieve(ZENODO.format(tar_name), tar_path + '.part')
            os.replace(tar_path + '.part', tar_path)
            print(f'  {os.path.getsize(tar_path) / 2**30:.1f} GB in {(time.time() - t0) / 60:.0f} min')
        print(f'  unpacking {tar_name} ...')
        with tarfile.open(tar_path) as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith('.flac')
                       and '..' not in m.name and not m.name.startswith('/')]
            tf.extractall(audio_root, members=members, filter='data')
        os.remove(tar_path)
    open(done, 'w').close()
    return audio_root


# ------------------------------------------------------------------- PART 2
def part2(p, audio_root):
    say('PART 2. TRAINING SUBSET')
    cache = os.path.join(OUT, f'train_subset_{SIZE_TAG}.csv')
    if os.path.exists(cache):
        sub = pd.read_csv(cache, dtype=str)
        print(f'  cached: {len(sub):,} files')
        return sub
    have = {}
    for dirpath, _, files in os.walk(audio_root):
        for f in files:
            if f.endswith('.flac'):
                have[f[:-5]] = os.path.join(dirpath, f)
    proto = read_proto(p['train_proto'])
    kept = set(open(p['kept']).read().split())
    all_spk = set(proto.SPEAKER_ID)
    held_out = all_spk - kept
    print(f'  train protocol {len(proto):,} files, {len(all_spk)} speakers; kept {len(kept)}, held out {len(held_out)}')
    df = proto[proto.FLAC_FILE_NAME.isin(have)].copy()
    print(f'  in the downloaded tar(s): {len(df):,} files')
    df = df[df.SPEAKER_ID.isin(kept)]
    print(f'  after dropping held-out speakers: {len(df):,}')
    assert not set(df.SPEAKER_ID) & held_out, 'held-out speaker leaked into the training subset'
    rng = np.random.default_rng(258)
    bona = df[df.KEY == 'bonafide']
    bona = bona.iloc[rng.permutation(len(bona))[:MAX_BONAFIDE]]
    spoof = df[df.KEY == 'spoof']
    spoof = spoof.iloc[rng.permutation(len(spoof))[:len(bona)]]
    sub = pd.concat([bona, spoof])
    speakers = np.array(sorted(sub.SPEAKER_ID.unique()))
    val_spk = set(rng.choice(speakers, max(1, int(round(VAL_SPEAKER_FRAC * len(speakers)))), replace=False))
    sub['part'] = np.where(sub.SPEAKER_ID.isin(val_spk), 'val', 'train')
    sub['path'] = sub.FLAC_FILE_NAME.map(have)
    sub = sub[['FLAC_FILE_NAME', 'SPEAKER_ID', 'KEY', 'ATTACK_LABEL', 'part', 'path']].reset_index(drop=True)
    print(sub.groupby(['part', 'KEY']).size().unstack().to_string())
    print(f'  speakers: train {sub[sub.part == "train"].SPEAKER_ID.nunique()}, val {len(val_spk)} (disjoint)')
    sub.to_csv(cache, index=False)
    return sub


# ------------------------------------------------------------------- PART 3
class Encodec:
    def __init__(self):
        from transformers import EncodecModel
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = EncodecModel.from_pretrained('facebook/encodec_24khz').to(self.dev).eval()

    @torch.inference_mode()
    def roundtrip(self, w16, kbps):
        x = torchaudio.functional.resample(torch.from_numpy(w16), SR, 24000).view(1, 1, -1).to(self.dev)
        enc = self.model.encode(x, bandwidth=kbps)
        y = self.model.decode(enc.audio_codes, enc.audio_scales)[0].view(-1)[: x.shape[-1]].float().cpu()
        return torchaudio.functional.resample(y, 24000, SR).numpy()


def mp3_roundtrip(w, kbps):
    with tempfile.TemporaryDirectory() as tmp:
        src, mp3, out = (os.path.join(tmp, n) for n in ('a.wav', 'b.mp3', 'c.wav'))
        sf.write(src, w, SR)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-codec:a', 'libmp3lame',
                        '-b:a', f'{kbps}k', mp3], check=True)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp3, '-ar', str(SR), '-ac', '1', out],
                       check=True)
        y, _ = sf.read(out, dtype='float32')
    return y


# Three augmentation sets, all from the same clean files with the same per-file settings,
# so the only difference between the augmented heads is which codec(s) were applied:
#   mp3enc : MP3 then Encodec (C07-like), saved in train_coded (already done in the first run)
#   mp3    : MP3 only (C05-like)
#   enc    : Encodec only (C04-like)
CODED_SETS = {'mp3enc': 'train_coded', 'mp3': 'train_mp3', 'enc': 'train_encodec'}


def code_set(sub, kind, settings, enc_model):
    coded_dir = os.path.join(OUT, CODED_SETS[kind])        # on Drive: survives a disconnect
    os.makedirs(coded_dir, exist_ok=True)
    todo = [i for i, f in enumerate(sub.FLAC_FILE_NAME) if not os.path.exists(os.path.join(coded_dir, f + '.flac'))]
    print(f'  {kind:<7} {len(sub) - len(todo):,} done, {len(todo):,} to code')
    if not todo:
        return coded_dir, enc_model
    if kind != 'mp3' and enc_model is None:
        enc_model = Encodec()

    def first_step(i):
        w = crop(load16(sub.path.iloc[i]))
        return i, (w if kind == 'enc' else mp3_roundtrip(w, int(settings.mp3_kbps.iloc[i])))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for k, (i, m) in enumerate(pool.map(first_step, todo), 1):
            y = m if kind == 'mp3' else enc_model.roundtrip(m, float(settings.encodec_kbps.iloc[i]))
            y = crop(np.asarray(y, dtype='float32'))
            sf.write(os.path.join(coded_dir, sub.FLAC_FILE_NAME.iloc[i] + '.flac'), y, SR)
            if k % 1000 == 0 or k == len(todo):
                print(f'    {k:,}/{len(todo):,}  ({(time.time() - t0) / 60:.1f} min)')
    return coded_dir, enc_model


def part3(sub):
    say('PART 3. COMPRESSED COPIES OF THE TRAINING SUBSET (MP3+Encodec, MP3 only, Encodec only)')
    rng = np.random.default_rng(259)
    settings = pd.DataFrame({'FLAC_FILE_NAME': sub.FLAC_FILE_NAME,
                             'mp3_kbps': rng.choice(MP3_KBPS, len(sub)),
                             'encodec_kbps': rng.choice(ENCODEC_KBPS, len(sub))})
    settings.to_csv(os.path.join(OUT, f'codec_settings_{SIZE_TAG}.csv'), index=False)
    dirs, enc_model = {}, None
    for kind in CODED_SETS:
        dirs[kind], enc_model = code_set(sub, kind, settings, enc_model)
    del enc_model
    if GPU:
        torch.cuda.empty_cache()
    return dirs


# ------------------------------------------------------------------- PART 4
class FrozenXLSR:
    """Same pooling as Zahira's FrozenXLSR.encode."""

    def __init__(self):
        from transformers import AutoFeatureExtractor, AutoModel
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.ext = AutoFeatureExtractor.from_pretrained(XLSR)
        self.model = AutoModel.from_pretrained(XLSR, output_hidden_states=True).to(self.dev).eval()
        self.layers = int(self.model.config.num_hidden_layers) + 1
        self.dim = 2 * int(self.model.config.hidden_size)

    @torch.inference_mode()
    def encode(self, waves):
        x = self.ext(waves, sampling_rate=SR, return_tensors='pt', padding=True)['input_values'].to(self.dev)
        hs = self.model(x, output_hidden_states=True).hidden_states
        st = [torch.cat((h.mean(dim=1), h.std(dim=1, unbiased=False)), dim=-1) for h in hs]
        return torch.stack(st, dim=1).to('cpu', torch.float16).numpy()


def extract(xlsr, paths, name, batch=8 if GPU else 2):
    """Features saved to Drive in chunks of CHUNK files; existing chunks are skipped."""
    os.makedirs(FEAT_DIR, exist_ok=True)
    final = os.path.join(FEAT_DIR, f'{name}.npy')
    if os.path.exists(final):
        f = np.load(final, mmap_mode='r')
        if f.shape[0] == len(paths):
            print(f'  {name}: cached {f.shape}')
            return f
    n_chunks = (len(paths) + CHUNK - 1) // CHUNK
    t0 = time.time()
    done_before = sum(os.path.exists(os.path.join(FEAT_DIR, f'{name}_{c:04d}.npy')) for c in range(n_chunks))
    if done_before:
        print(f'  {name}: resuming, {done_before}/{n_chunks} chunks already saved')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c in range(n_chunks):
            part = os.path.join(FEAT_DIR, f'{name}_{c:04d}.npy')
            if os.path.exists(part):
                continue
            chunk_paths = paths[c * CHUNK:(c + 1) * CHUNK]
            out = []
            for s in range(0, len(chunk_paths), batch):
                waves = list(pool.map(lambda q: crop(load16(q)), chunk_paths[s:s + batch]))
                out.append(xlsr.encode(waves))
            np.save(part + '.tmp.npy', np.concatenate(out))
            os.replace(part + '.tmp.npy', part)
            print(f'    {name}: chunk {c + 1}/{n_chunks}  ({(time.time() - t0) / 60:.1f} min this session)')
    feats = np.concatenate([np.load(os.path.join(FEAT_DIR, f'{name}_{c:04d}.npy')) for c in range(n_chunks)])
    assert feats.shape[0] == len(paths), (feats.shape, len(paths))
    np.save(final, feats)
    for c in range(n_chunks):
        os.remove(os.path.join(FEAT_DIR, f'{name}_{c:04d}.npy'))
    print(f'  {name}: done {feats.shape}')
    return np.load(final, mmap_mode='r')


def eval_files(p):
    sel = pd.read_csv(p['vad_sel'], sep='\t', dtype=str)
    sel = sel[sel.condition.isin(['uncoded', 'C07'])].copy()
    if EVAL_ORIGINALS:
        originals = np.array(sorted(sel.seed.unique()))
        keep = set(np.random.default_rng(258).choice(originals, min(EVAL_ORIGINALS, len(originals)), replace=False))
        sel = sel[sel.seed.isin(keep)].copy()
    # Match by the ASVspoof file ID inside the name, so 'E_123.wav', 'E_123_trimmed.flac'
    # or 'uncoded/E_123.flac' all work.
    import re
    id_re = re.compile(r'[A-Z]_\d{4,}')
    # Shriya's trimmed clips are stored as tars (vad_trimmed_flac_E_*.tar). Unpack them
    # to local disk once; a marker file per tar makes reruns skip this.
    import glob
    audio_dir = p['trimmed_dir']
    tars = sorted(glob.glob(os.path.join(p['trimmed_dir'], '*.tar')))
    if tars:
        audio_dir = os.path.join(WORK, 'trimmed_eval')
        os.makedirs(audio_dir, exist_ok=True)
        for t in tars:
            done = os.path.join(audio_dir, '.done_' + os.path.basename(t))
            if os.path.exists(done):
                continue
            t0 = time.time()
            subprocess.run(['tar', '-xf', t, '-C', audio_dir], check=True)
            open(done, 'w').close()
            print(f'    unpacked {os.path.basename(t)} ({(time.time() - t0) / 60:.1f} min)')
    have, seen = {}, []
    for dirpath, _, files in os.walk(audio_dir, followlinks=True):
        for f in files:
            if f.lower().endswith(('.flac', '.wav')):
                if len(seen) < 5:
                    seen.append(os.path.relpath(os.path.join(dirpath, f), audio_dir))
                m = id_re.search(f)
                if m:
                    have[m.group(0)] = os.path.join(dirpath, f)
    sel['path'] = sel.filename.map(have)
    missing = int(sel.path.isna().sum())
    if missing:
        print(f'  [NOTE] {missing:,} of {len(sel):,} selected eval files not found in trimmed_audio; dropped')
    sel = sel.dropna(subset=['path'])
    if sel.empty:
        raise SystemExit(
            f'No eval audio matched. trimmed_audio has {len(have):,} audio files.\n'
            f'  example files there: {seen or "(none)"}\n'
            f'  example names in vad_selection.tsv: {list(pd.read_csv(p["vad_sel"], sep=chr(9), dtype=str).filename.head(3))}')
    # Keep only originals that have both versions, so the comparison stays paired.
    both = sel.groupby('seed').condition.nunique()
    sel = sel[sel.seed.isin(both[both == 2].index)]
    proto = read_proto(p['eval_proto'])[['FLAC_FILE_NAME', 'SPEAKER_ID']]
    sel = sel.merge(proto, left_on='filename', right_on='FLAC_FILE_NAME')
    return sel.reset_index(drop=True)


def part4(p, sub, coded_dirs):
    say('PART 4. XLS-R FEATURES')
    ev = eval_files(p)
    print(f'  eval files: {len(ev):,}  ' + str(ev.groupby(['condition', 'KEY']).size().to_dict()))
    xlsr = FrozenXLSR()
    f_clean = extract(xlsr, list(sub.path), 'train_clean')
    f_coded = {kind: extract(xlsr, [os.path.join(d, f + '.flac') for f in sub.FLAC_FILE_NAME], os.path.basename(d))
               for kind, d in coded_dirs.items()}
    f_eval = extract(xlsr, list(ev.path), 'eval_trimmed')
    del xlsr
    if GPU:
        torch.cuda.empty_cache()
    return f_clean, f_coded, f_eval, ev


# ------------------------------------------------------------------- PART 5
class LayerWeightedHead(nn.Module):
    """Zahira's head, unchanged."""

    def __init__(self, num_layers, feature_dim):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.classifier = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 256),
                                        nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2))

    def forward(self, x):
        w = torch.softmax(self.layer_weights, dim=0)
        return self.classifier((x * w[None, :, None]).sum(dim=1))


def scores(model, feats, dev, bs=1024):
    model.eval()
    out = []
    with torch.inference_mode():
        for s in range(0, feats.shape[0], bs):
            lg = model(torch.from_numpy(np.asarray(feats[s:s + bs], dtype=np.float32)).to(dev)).cpu().numpy()
            out.append(lg[:, 1] - lg[:, 0])
    return np.concatenate(out)


def train_head(f_clean, f_coded, y, idx, seed, p_coded, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LayerWeightedHead(f_clean.shape[1], f_clean.shape[2]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xc = torch.from_numpy(np.asarray(f_clean[idx]))      # float16 on CPU, cast per batch
    Xa = torch.from_numpy(np.asarray(f_coded[idx]))
    Y = torch.from_numpy(y[idx])
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(len(idx))
        coded = rng.random(len(idx)) < p_coded          # drawn every epoch, for both heads
        for s in range(0, len(idx), BATCH):
            b = order[s:s + BATCH]
            m = torch.from_numpy(coded[b])
            x = torch.where(m[:, None, None], Xa[b], Xc[b]).to(dev).float()
            loss = nn.functional.cross_entropy(model(x), Y[b].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model


def eer_threshold(bona, spoof):
    cand = np.unique(np.concatenate([bona, spoof]))
    b, s = np.sort(bona), np.sort(spoof)
    frr = np.searchsorted(b, cand, side='left') / b.size
    far = 1 - np.searchsorted(s, cand, side='left') / s.size
    i = int(np.argmin(np.abs(frr - far)))
    return float(cand[i]), 100 * float((frr[i] + far[i]) / 2)


HEADS = [('baseline (clean only)', None),
         ('aug MP3+Encodec', 'mp3enc'),
         ('aug MP3 only', 'mp3'),
         ('aug Encodec only', 'enc')]


def part5(f_clean, f_coded, f_eval, sub):
    say('PART 5. TRAIN HEADS')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    y = (sub.KEY == 'bonafide').to_numpy().astype(np.int64)
    tr = np.where(sub.part == 'train')[0]
    va = np.where(sub.part == 'val')[0]
    isb_va = y[va] == 1
    heads = {}
    for name, kind in HEADS:
        aug = f_coded[kind] if kind else f_clean
        p_coded = P_CODED if kind else 0.0
        val_clean, val_c07, ev = [], [], []
        for seed in SEEDS:
            m = train_head(f_clean, aug, y, tr, seed, p_coded, dev)
            val_clean.append(scores(m, f_clean[va], dev))
            val_c07.append(scores(m, f_coded['mp3enc'][va], dev))
            ev.append(scores(m, f_eval, dev))
        vc, vk, e = (np.mean(a, axis=0) for a in (val_clean, val_c07, ev))
        # (1) threshold from clean validation only (as before)
        thr, val_eer = eer_threshold(vc[isb_va], vc[~isb_va])
        # (2) recalibrated: EER point on validation clean + our own MP3->Encodec copies.
        #     Uses only training-speaker audio we coded ourselves, never eval files.
        pool = np.concatenate([vc, vk])
        pb = np.concatenate([isb_va, isb_va])
        thr_rc, val_eer_rc = eer_threshold(pool[pb], pool[~pb])
        seed_eers = [eer_threshold(v[isb_va], v[~isb_va])[1] for v in val_clean]
        print(f'  {name}')
        print(f'    clean val EER {val_eer:.2f}% (seeds {min(seed_eers):.2f}-{max(seed_eers):.2f}); threshold {thr:.3f}')
        print(f'    our MP3->Encodec val copies: genuine rejected {100 * float((vk[isb_va] < thr).mean()):.1f}% '
              f'at that threshold')
        print(f'    recalibrated on clean+coded val: EER {val_eer_rc:.2f}%, threshold {thr_rc:.3f}')
        heads[name] = {'eval': e, 'threshold': thr, 'threshold_rc': thr_rc, 'val_eer': val_eer,
                       'val_eer_rc': val_eer_rc}
    return heads


# ------------------------------------------------------------------- PART 6
def rates(ev, s, thr, cond, rng_draws, speakers):
    out = {}
    for key, name in [('bonafide', 'genuine_rejected_%'), ('spoof', 'fakes_accepted_%')]:
        m = ((ev.condition == cond) & (ev.KEY == key)).to_numpy()
        err = (s[m] < thr) if key == 'bonafide' else (s[m] >= thr)
        idx = pd.Index(speakers).get_indexer(ev.SPEAKER_ID[m])
        e = np.bincount(idx, weights=err.astype(float), minlength=len(speakers))
        n = np.bincount(idx, minlength=len(speakers)).astype(float)
        num, den = e[rng_draws].sum(1), n[rng_draws].sum(1)
        boot = 100 * num[den > 0] / den[den > 0]
        out[name] = (100 * e.sum() / max(n.sum(), 1), *np.percentile(boot, [2.5, 97.5]), int(n.sum()))
    return out


def part6(p, heads, ev):
    say(f'PART 6. RESULTS ON REAL EVAL AUDIO (uncoded vs C07, same {ev.seed.nunique():,} originals, trimmed)')
    everyone = np.ones(len(ev), bool)
    # row name -> (mask of eval files it covers, scores, threshold)
    rows = {}
    zmask = None
    if p['zahira_trimmed']:
        z = pd.read_csv(p['zahira_trimmed'], sep='\t', dtype={'filename': str})
        col = 'cm-score' if 'cm-score' in z.columns else z.columns[1]
        zs = ev[['filename']].merge(z[['filename', col]].drop_duplicates('filename'),
                                    on='filename', how='left')[col].to_numpy(dtype=float)
        have = np.isfinite(zs)
        # keep the pairing: only originals where she has both the uncoded and the C07 file
        ok_seed = pd.Series(have).groupby(ev.seed.to_numpy()).transform('all').to_numpy()
        zmask = have & ok_seed
        rows['reference: Zahira head (full train), dev threshold'] = (zmask, zs, ZAHIRA_DEV_THRESHOLD)
        print(f'  Zahira reference: {int(zmask.sum()):,} of {len(ev):,} eval files '
              f'({ev.seed[zmask].nunique():,} complete pairs)')
    for name, h in heads.items():
        rows[f'{name} | clean-val threshold'] = (everyone, h['eval'], h['threshold'])
        rows[f'{name} | recalibrated threshold'] = (everyone, h['eval'], h['threshold_rc'])

    speakers = np.sort(ev.SPEAKER_ID.unique())
    draws = np.random.default_rng(258).integers(0, len(speakers), (B_BOOT, len(speakers)))
    table = []
    for name, (mask, s, thr) in rows.items():
        e_sub, s_sub = ev[mask].reset_index(drop=True), s[mask]
        for cond in ['uncoded', 'C07']:
            r = rates(e_sub, s_sub, thr, cond, draws, speakers)
            for metric, (v, lo, hi, n) in r.items():
                table.append({'row': name, 'condition': cond, 'metric': metric,
                              'rate': round(v, 2), 'lo': round(lo, 2), 'hi': round(hi, 2), 'n': n})
    t = pd.DataFrame(table)
    pd.set_option('display.width', 250)
    for metric, label in [('genuine_rejected_%', 'GENUINE REJECTED %'), ('fakes_accepted_%', 'FAKES ACCEPTED %')]:
        sub_t = t[t.metric == metric]
        piv = sub_t.assign(cell=sub_t.apply(lambda r: f'{r.rate:6.2f} [{r.lo:.2f}, {r.hi:.2f}]', axis=1)) \
                   .pivot_table(index='row', columns='condition', values='cell', aggfunc='first')[['uncoded', 'C07']]
        print(f'\n  {label}  (95% speaker-bootstrap interval)')
        print(piv.reindex(list(rows)).to_string())

    # Threshold-free: EER per condition, plus a bootstrap interval on the difference vs baseline.
    print('\n  EER % on eval (no threshold involved)')
    print(f'    {"head":<48}{"uncoded":>10}{"C07":>10}{"both":>10}')
    isb = (ev.KEY == 'bonafide').to_numpy()
    eer_rows = {}
    if zmask is not None:
        eer_rows['reference: Zahira head (full train)'] = (zmask, rows['reference: Zahira head (full train), dev threshold'][1])
        eer_rows['baseline (clean only), same files as Zahira'] = (zmask, heads['baseline (clean only)']['eval'])
    for name, h in heads.items():
        eer_rows[name] = (everyone, h['eval'])
    eer_table = []
    for name, (mask, s) in eer_rows.items():
        cells = []
        for cond in ['uncoded', 'C07', None]:
            m_c = mask & (everyone if cond is None else (ev.condition == cond).to_numpy())
            cells.append(eer_threshold(s[m_c & isb], s[m_c & ~isb])[1])
        eer_table.append({'head': name, 'uncoded': cells[0], 'C07': cells[1], 'both': cells[2]})
        print(f'    {name:<48}' + ''.join(f'{c:10.2f}' for c in cells))

    # Bootstrap the EER change vs baseline over originals (pairs), so uncoded and C07 move together.
    base = heads['baseline (clean only)']['eval']
    seeds_u = np.sort(ev.seed.unique())
    seed_idx = pd.Index(seeds_u).get_indexer(ev.seed)
    by_seed = [np.where(seed_idx == k)[0] for k in range(len(seeds_u))]
    rng = np.random.default_rng(260)
    n_boot = 200
    print(f'\n  EER change vs baseline, percentage points (95% bootstrap over originals, {n_boot} draws)')
    print(f'    {"head":<48}{"uncoded":>22}{"C07":>22}')
    for name, h in heads.items():
        if name == 'baseline (clean only)':
            continue
        diffs = {c: [] for c in ['uncoded', 'C07']}
        for _ in range(n_boot):
            pick = np.concatenate([by_seed[k] for k in rng.integers(0, len(seeds_u), len(seeds_u))])
            for c in diffs:
                m_c = pick[(ev.condition.to_numpy()[pick] == c)]
                b_, s_ = isb[m_c], ~isb[m_c]
                diffs[c].append(eer_threshold(h['eval'][m_c][b_], h['eval'][m_c][s_])[1]
                                - eer_threshold(base[m_c][b_], base[m_c][s_])[1])
        cells = []
        for c in ['uncoded', 'C07']:
            m_c = (ev.condition == c).to_numpy()
            point = (eer_threshold(h['eval'][m_c & isb], h['eval'][m_c & ~isb])[1]
                     - eer_threshold(base[m_c & isb], base[m_c & ~isb])[1])
            lo, hi = np.percentile(diffs[c], [2.5, 97.5])
            cells.append(f'{point:+6.2f} [{lo:+.2f}, {hi:+.2f}]')
        print(f'    {name:<48}' + ''.join(f'{c:>22}' for c in cells))

    # Paired flips on genuine C07 clips, each head vs the baseline at its clean-val threshold.
    m = ((ev.condition == 'C07') & (ev.KEY == 'bonafide')).to_numpy()
    b0 = heads['baseline (clean only)']
    rej_base = b0['eval'][m] < b0['threshold']
    print(f'\n  Genuine C07 clips vs baseline at its clean-val threshold (n={int(m.sum()):,}): fixed / newly broken')
    for name, (mask, s, thr) in rows.items():
        if name.startswith('reference') or name == 'baseline (clean only) | clean-val threshold':
            continue
        rej = s[m] < thr
        print(f'    {name:<56}{int((rej_base & ~rej).sum()):>6,} / {int((~rej_base & rej).sum()):,}')

    sc = ev[['filename', 'seed', 'condition', 'KEY', 'SPEAKER_ID']].copy()
    for name, h in heads.items():
        sc[name] = h['eval']
    if zmask is not None:
        sc['reference: Zahira head'] = np.where(zmask, rows['reference: Zahira head (full train), dev threshold'][1], np.nan)
    sc.to_csv(os.path.join(OUT, f'c07_mitigation_scores_{SIZE_TAG}.csv'), index=False)
    t.to_csv(os.path.join(OUT, f'c07_mitigation_results_{SIZE_TAG}.csv'), index=False)
    pd.DataFrame(eer_table).to_csv(os.path.join(OUT, f'c07_mitigation_eer_{SIZE_TAG}.csv'), index=False)
    with open(os.path.join(OUT, f'c07_mitigation_settings_{SIZE_TAG}.json'), 'w') as fh:
        json.dump({'train_tars': TRAIN_TARS, 'max_bonafide': MAX_BONAFIDE, 'seeds': SEEDS, 'epochs': EPOCHS,
                   'batch': BATCH, 'p_coded': P_CODED, 'eval_originals': EVAL_ORIGINALS, 'size_tag': SIZE_TAG,
                   'mp3_kbps': MP3_KBPS, 'encodec_kbps': ENCODEC_KBPS,
                   'thresholds': {k: v['threshold'] for k, v in heads.items()},
                   'thresholds_recalibrated': {k: v['threshold_rc'] for k, v in heads.items()},
                   'val_eer': {k: v['val_eer'] for k, v in heads.items()},
                   'val_eer_recalibrated': {k: v['val_eer_rc'] for k, v in heads.items()}}, fh, indent=2)
    print(f'\n  saved to {OUT}: c07_mitigation_results / _eer / _scores / _settings ({SIZE_TAG})')
    print('\n\nDONE. Paste the output back.')
    return t


def main():
    p = part0()
    audio_root = part1()
    sub = part2(p, audio_root)
    coded_dirs = part3(sub)
    f_clean, f_coded, f_eval, ev = part4(p, sub, coded_dirs)
    heads = part5(f_clean, f_coded, f_eval, sub)
    return part6(p, heads, ev)


if __name__ == '__main__':
    c07_results = main()
