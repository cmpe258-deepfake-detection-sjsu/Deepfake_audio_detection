"""
Does a newer encoder fail the same way? XLS-R 300M (2021) vs WavLM Large, same recipe.

Same frozen-encoder + layer-weighted head recipe as c07_mitigation.py (same 6,836 training
clips, same seeds, same pooling, same thresholds rule), so the encoder is the only change.
Both encoders have 25 hidden states of size 1024, so the head is identical.

Test sets: the 5,000 eval originals uncoded and as C07 (trimmed, paired), DFADD (3,755),
and the F5-TTS set (600). Two heads per encoder: clean only, and MP3+Encodec augmentation.
Thresholds: clean-validation EER point, and recalibrated on validation clean + our own coded
copies (no eval data touches any choice).

GPU run, about 40 min if the training audio is still on this Colab disk; add ~35 min if it has
to be downloaded again (the script then keeps a Drive copy of the 6,836 clips so it never has to
download again). XLS-R features already cached by c07_mitigation.py are reused.

  PART 0  inputs
  PART 1  training audio (Drive copy, local disk, or download)
  PART 2  test sets (C07 pairs, DFADD, F5-TTS)
  PART 3  features for both encoders (cached in chunks on Drive; resumes after a disconnect)
  PART 4  heads and thresholds
  PART 5  results: EER and errors at the frozen threshold, WavLM vs XLS-R with paired intervals
"""
import glob
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from torch import nn

if not os.path.ismount('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')

DRIVE = '/content/drive/MyDrive'
SHRIYA = f'{DRIVE}/shriya_aasist'
OUT = f'{DRIVE}/c07_mitigation'
WORK = '/content/c07work'
TAG = 'b6000_eall'
ENCODERS = {'XLS-R': ('facebook/wav2vec2-xls-r-300m', f'{OUT}/features_{TAG}'),
            'WavLM': ('microsoft/wavlm-large', f'{OUT}/features_{TAG}_wavlm')}
TRAIN_TARS = ['flac_T_aa.tar']
ZENODO = 'https://zenodo.org/records/14498691/files/{}?download=1'
SEEDS = (258, 259, 260)
EPOCHS, BATCH, P_CODED = 10, 256, 0.5
SR, CROP, CHUNK = 16000, 64600, 250
B_BOOT = 1000
GPU = torch.cuda.is_available()


def say(t):
    print(f'\n\n{t}\n' + '=' * len(t))


def find_file(root, name):
    for dirpath, dirnames, files in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        if name in files:
            return os.path.join(dirpath, name)
    return None


def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def crop(w):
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


def unpack(tar_path, dest):
    done = os.path.join(dest, '.done_' + os.path.basename(tar_path))
    if not os.path.exists(done):
        os.makedirs(dest, exist_ok=True)
        t0 = time.time()
        subprocess.run(['tar', '-xf', tar_path, '-C', dest], check=True)
        open(done, 'w').close()
        print(f'    unpacked {os.path.basename(tar_path)} ({(time.time() - t0) / 60:.1f} min)')


def index_audio(root, key=stem):
    have = {}
    for dirpath, _, files in os.walk(root, followlinks=True):
        for f in files:
            if f.lower().endswith(('.flac', '.wav')):
                k = key(f)
                if k:
                    have[k] = os.path.join(dirpath, f)
    return have


def stage(files, name):
    """Copy files from Drive to local disk with many threads. Reading clip by clip from Drive
    is ~8x slower than local disk, so this pays for itself many times over."""
    dst = os.path.join(WORK, 'staged', name)
    os.makedirs(dst, exist_ok=True)
    todo = [f for f in files if not os.path.exists(os.path.join(dst, os.path.basename(f)))]
    if todo:
        t0 = time.time()
        def copy_one(f):
            final = os.path.join(dst, os.path.basename(f))
            shutil.copy(f, final + '.part')
            os.replace(final + '.part', final)

        with ThreadPoolExecutor(32) as pool:
            list(pool.map(copy_one, todo))
        print(f'    staged {len(todo):,} {name} clips to local disk ({(time.time() - t0) / 60:.1f} min)')
    out = [os.path.join(dst, os.path.basename(f)) for f in files]
    missing = [q for q in out if not os.path.exists(q)]
    if missing:
        raise SystemExit(f'{len(missing)} {name} clips failed to stage, e.g. {missing[:2]}')
    return out


# ------------------------------------------------------------------ PART 0-1
def part0():
    say('PART 0. INPUTS')
    print(f'  GPU: {torch.cuda.get_device_name(0) if GPU else "none (this will be very slow; use a GPU runtime)"}')
    p = {'subset': f'{OUT}/train_subset_{TAG}.csv',
         'c07_scores': f'{OUT}/c07_mitigation_scores_{TAG}.csv',
         'coded_dir': f'{OUT}/train_coded',
         'trimmed_dir': f'{SHRIYA}/vad/trimmed_audio',
         'dfadd_proto': find_file(SHRIYA, 'dfadd_test_protocol.tsv'),
         'dfadd_tar': find_file(SHRIYA, 'dfadd_test_16k.tar'),
         'f5_proto': find_file(f'{SHRIYA}/fresh_tts', 'fresh_tts_protocol.tsv')}
    for k, v in p.items():
        print(f'    [{"PASS" if v and os.path.exists(v) else "MISSING"}] {k:<12} {v or ""}')
    for k in ('subset', 'c07_scores', 'coded_dir', 'trimmed_dir'):
        if not (p[k] and os.path.exists(p[k])):
            raise SystemExit(f'{k} is required (made by c07_mitigation.py)')
    return p


def part1(p):
    """The 6,836 clean training clips: Drive copy > local disk > download."""
    say('PART 1. TRAINING AUDIO')
    sub = pd.read_csv(p['subset'], dtype=str)
    drive_copy = f'{OUT}/train_clean_audio'
    os.makedirs(drive_copy, exist_ok=True)
    on_drive = index_audio(drive_copy)
    if set(sub.FLAC_FILE_NAME) <= set(on_drive):
        print(f'  using the Drive copy ({len(sub):,} clips)')
        sub['path'] = stage(list(sub.FLAC_FILE_NAME.map(on_drive)), 'train_clean')
        return sub
    local_root = os.path.join(WORK, 'train_audio')
    local = index_audio(local_root) if os.path.isdir(local_root) else {}
    if not set(sub.FLAC_FILE_NAME) <= set(local):
        os.makedirs(WORK, exist_ok=True)
        for tar_name in TRAIN_TARS:
            tar_path = os.path.join(WORK, tar_name)
            print(f'  downloading {tar_name} from Zenodo (about 35 min) ...')
            urllib.request.urlretrieve(ZENODO.format(tar_name), tar_path + '.part')
            os.replace(tar_path + '.part', tar_path)
            want = set(sub.FLAC_FILE_NAME)
            with tarfile.open(tar_path) as tf:
                members = [m for m in tf.getmembers() if m.isfile() and stem(m.name) in want
                           and '..' not in m.name and not m.name.startswith('/')]
                tf.extractall(local_root, members=members, filter='data')
            os.remove(tar_path)
        local = index_audio(local_root)
    missing = set(sub.FLAC_FILE_NAME) - set(local)
    if missing:
        raise SystemExit(f'{len(missing)} training clips not found, e.g. {sorted(missing)[:3]}')
    print(f'  copying the {len(sub):,} clips to Drive so later sessions skip the download ...')
    todo = [f for f in sub.FLAC_FILE_NAME if f not in on_drive]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda f: shutil.copy(local[f], os.path.join(drive_copy, os.path.basename(local[f]))), todo))
    sub['path'] = sub.FLAC_FILE_NAME.map(local)
    return sub


# ------------------------------------------------------------------ PART 2
def part2(p, sub):
    say('PART 2. TEST SETS')
    sets = {}
    # C07 pairs, in exactly the order of the cached XLS-R eval features
    ev = pd.read_csv(p['c07_scores'], dtype=str)[['filename', 'seed', 'condition', 'KEY', 'SPEAKER_ID']]
    for t in sorted(glob.glob(os.path.join(p['trimmed_dir'], '*.tar'))):
        unpack(t, os.path.join(WORK, 'trimmed_eval'))
    id_re = re.compile(r'[A-Z]_\d{4,}')
    have = index_audio(os.path.join(WORK, 'trimmed_eval'),
                       key=lambda f: (id_re.search(f) or [None])[0])
    ev['path'] = ev.filename.map(have)
    if ev.path.isna().any():
        raise SystemExit(f'{int(ev.path.isna().sum())} C07-pair clips missing after unpacking')
    sets['eval_trimmed'] = ev.rename(columns={'SPEAKER_ID': 'speaker'})

    if p['dfadd_proto'] and p['dfadd_tar']:
        unpack(p['dfadd_tar'], os.path.join(WORK, 'dfadd'))
        d = pd.read_csv(p['dfadd_proto'], sep='\t', dtype=str)
        d['filename'] = d.filename.map(stem)
        d['path'] = d.filename.map(index_audio(os.path.join(WORK, 'dfadd')))
        print(f'  DFADD: {d.path.notna().sum():,} of {len(d):,} files found')
        d = d.dropna(subset=['path']).rename(columns={'SPEAKER_ID': 'speaker'})
        sets['dfadd'] = d[['filename', 'speaker', 'KEY', 'GENERATOR', 'path']].reset_index(drop=True)
    if p['f5_proto']:
        f = pd.read_csv(p['f5_proto'], sep='\t', dtype=str)
        f['filename'] = f.filename.map(stem)
        f['path'] = f.filename.map(index_audio(os.path.dirname(p['f5_proto'])))
        print(f'  F5-TTS: {f.path.notna().sum():,} of {len(f):,} files found')
        sets['f5'] = f.dropna(subset=['path'])[['filename', 'speaker', 'KEY', 'path']].reset_index(drop=True)
    for k, v in sets.items():
        print(f'  {k:<13} {len(v):>6,} files  {v.KEY.value_counts().to_dict()}')
    return sets


# ------------------------------------------------------------------ PART 3
class FrozenEncoder:
    """Same pooling as Zahira's FrozenXLSR.encode: mean + std of every hidden state."""

    def __init__(self, name):
        from transformers import AutoFeatureExtractor, AutoModel
        self.dev = 'cuda' if GPU else 'cpu'
        self.ext = AutoFeatureExtractor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, output_hidden_states=True).to(self.dev).eval()

    @torch.inference_mode()
    def encode(self, waves):
        x = self.ext(waves, sampling_rate=SR, return_tensors='pt', padding=True)['input_values'].to(self.dev)
        hs = self.model(x, output_hidden_states=True).hidden_states
        st = [torch.cat((h.mean(dim=1), h.std(dim=1, unbiased=False)), dim=-1) for h in hs]
        return torch.stack(st, dim=1).to('cpu', torch.float16).numpy()


def extract(enc, paths, name, feat_dir, batch=8):
    os.makedirs(feat_dir, exist_ok=True)
    final = os.path.join(feat_dir, f'{name}.npy')
    if os.path.exists(final):
        f = np.load(final, mmap_mode='r')
        if f.shape[0] == len(paths):
            print(f'    {name}: cached {f.shape}')
            return f
    if enc[0] is None:
        enc[0] = FrozenEncoder(enc[1])
    n_chunks = (len(paths) + CHUNK - 1) // CHUNK
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c in range(n_chunks):
            part = os.path.join(feat_dir, f'{name}_{c:04d}.npy')
            if os.path.exists(part):
                continue
            cp = paths[c * CHUNK:(c + 1) * CHUNK]
            out = [enc[0].encode(list(pool.map(lambda q: crop(load16(q)), cp[s:s + batch])))
                   for s in range(0, len(cp), batch)]
            np.save(part + '.tmp.npy', np.concatenate(out))
            os.replace(part + '.tmp.npy', part)
            if (c + 1) % 5 == 0 or c + 1 == n_chunks:
                print(f'    {name}: chunk {c + 1}/{n_chunks}  ({(time.time() - t0) / 60:.1f} min)')
    feats = np.concatenate([np.load(os.path.join(feat_dir, f'{name}_{c:04d}.npy')) for c in range(n_chunks)])
    assert feats.shape[0] == len(paths)
    np.save(final, feats)
    for c in range(n_chunks):
        os.remove(os.path.join(feat_dir, f'{name}_{c:04d}.npy'))
    print(f'    {name}: done {feats.shape}')
    return np.load(final, mmap_mode='r')


def part3(p, sub, sets):
    say('PART 3. FEATURES')
    coded = [os.path.join(p['coded_dir'], f + '.flac') for f in sub.FLAC_FILE_NAME]
    if any(not os.path.exists(os.path.join(ENCODERS[e][1], 'train_coded.npy')) for e in ENCODERS):
        coded = stage(coded, 'train_coded')
    feats = {}
    for enc_name, (model, feat_dir) in ENCODERS.items():
        print(f'  {enc_name} ({model})')
        enc = [None, model]
        f = {'train_clean': extract(enc, list(sub.path), 'train_clean', feat_dir),
             'train_coded': extract(enc, coded, 'train_coded', feat_dir)}
        for k, d in sets.items():
            f[k] = extract(enc, list(d.path), k, feat_dir)
        feats[enc_name] = f
        if enc[0] is not None:
            del enc[0]
            if GPU:
                torch.cuda.empty_cache()
    return feats


# ------------------------------------------------------------------ PART 4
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
    """Identical to c07_mitigation.py."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LayerWeightedHead(f_clean.shape[1], f_clean.shape[2]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xc, Xa = torch.from_numpy(np.asarray(f_clean[idx])), torch.from_numpy(np.asarray(f_coded[idx]))
    Y = torch.from_numpy(y[idx])
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(len(idx))
        coded = rng.random(len(idx)) < p_coded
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


def part4(sub, sets, feats):
    say('PART 4. HEADS (3 seeds each, logits averaged)')
    dev = 'cuda' if GPU else 'cpu'
    y = (sub.KEY == 'bonafide').to_numpy().astype(np.int64)
    tr, va = np.where(sub.part == 'train')[0], np.where(sub.part == 'val')[0]
    isb = y[va] == 1
    heads = {}
    for enc_name, f in feats.items():
        for head_name, p_coded in [('clean only', 0.0), ('aug MP3+Encodec', P_CODED)]:
            out = {k: [] for k in ['val_clean', 'val_coded', *sets]}
            for seed in SEEDS:
                m = train_head(f['train_clean'], f['train_coded'], y, tr, seed, p_coded, dev)
                out['val_clean'].append(scores(m, f['train_clean'][va], dev))
                out['val_coded'].append(scores(m, f['train_coded'][va], dev))
                for k in sets:
                    out[k].append(scores(m, f[k], dev))
            out = {k: np.mean(v, axis=0) for k, v in out.items()}
            thr, val_eer = eer_threshold(out['val_clean'][isb], out['val_clean'][~isb])
            pool = np.concatenate([out['val_clean'], out['val_coded']])
            pb = np.concatenate([isb, isb])
            thr_rc, _ = eer_threshold(pool[pb], pool[~pb])
            name = f'{enc_name} | {head_name}'
            heads[name] = {'scores': {k: out[k] for k in sets}, 'thr': thr, 'thr_rc': thr_rc}
            print(f'  {name:<28} clean val EER {val_eer:.2f}%  threshold {thr:.3f}  recalibrated {thr_rc:.3f}')
    return heads


# ------------------------------------------------------------------ PART 5
def rate_ci(df, s, thr, mask, kind, draws, speakers):
    sub = df[mask]
    sc = s[mask]
    err = (sc < thr) if kind == 'frr' else (sc >= thr)
    idx = pd.Index(speakers).get_indexer(sub.speaker)
    e = np.bincount(idx, weights=err.astype(float), minlength=len(speakers))
    n = np.bincount(idx, minlength=len(speakers)).astype(float)
    num, den = e[draws].sum(1), n[draws].sum(1)
    v = 100 * num[den > 0] / den[den > 0]
    return 100 * e.sum() / n.sum(), np.percentile(v, 2.5), np.percentile(v, 97.5)


def views(sets):
    """(label, dataset key, row mask) for each test condition."""
    out = []
    ev = sets['eval_trimmed']
    for c in ('uncoded', 'C07'):
        out.append((f'eval {c}', 'eval_trimmed', (ev.condition == c).to_numpy()))
    for k, label in (('dfadd', 'DFADD'), ('f5', 'F5-TTS')):
        if k in sets:
            out.append((label, k, np.ones(len(sets[k]), bool)))
    return out


def part5(sets, heads):
    say('PART 5. RESULTS: does WavLM fail the same way as XLS-R? (same recipe, same files)')
    rng = np.random.default_rng(258)
    vs = views(sets)
    eer_rows, err_rows = [], []
    for name, h in heads.items():
        r = {'head': name}
        for label, k, m in vs:
            d = sets[k]
            b = (d.KEY == 'bonafide').to_numpy()
            r[label] = eer_threshold(h['scores'][k][m & b], h['scores'][k][m & ~b])[1]
        eer_rows.append(r)
    e = pd.DataFrame(eer_rows).set_index('head').round(2)
    print('  EER % (threshold-free)')
    print(e.to_string())

    for label, k, m in vs:
        d = sets[k]
        b = (d.KEY == 'bonafide').to_numpy()
        speakers = np.sort(d.speaker.unique())
        draws = rng.integers(0, len(speakers), (B_BOOT, len(speakers)))
        for name, h in heads.items():
            for tname in ('thr', 'thr_rc'):
                for kind, mask in (('real rejected', m & b), ('fakes accepted', m & ~b)):
                    v, lo, hi = rate_ci(d, h['scores'][k], h[tname], mask, 'frr' if kind == 'real rejected' else 'far',
                                        draws, speakers)
                    err_rows.append({'test': label, 'head': name,
                                     'threshold': 'clean-val' if tname == 'thr' else 'recalibrated',
                                     'metric': kind, 'rate': v, 'lo': lo, 'hi': hi})
    t = pd.DataFrame(err_rows)
    t['cell'] = t.apply(lambda r: f'{r.rate:5.1f} [{r.lo:4.1f},{r.hi:5.1f}]', axis=1)
    pd.set_option('display.width', 250)
    for thr_name in ('clean-val', 'recalibrated'):
        print(f'\n  Errors at the {thr_name} threshold, % [95% speaker-bootstrap interval]')
        x = t[t.threshold == thr_name]
        print(x.pivot_table(index='head', columns=['test', 'metric'], values='cell', aggfunc='first')
              [[(lab, met) for lab, _, _ in vs for met in ('real rejected', 'fakes accepted')]].to_string())

    # Paired EER difference WavLM - XLS-R (clean-only heads), bootstrap over originals / files
    print('\n  EER change, WavLM minus XLS-R (clean-only heads), percentage points [95% bootstrap]')
    a, b_ = heads['WavLM | clean only'], heads['XLS-R | clean only']
    for label, k, m in vs:
        d = sets[k]
        isb = (d.KEY == 'bonafide').to_numpy()
        unit = d.seed.to_numpy() if k == 'eval_trimmed' else d.filename.to_numpy()
        units = np.unique(unit[m])
        groups = pd.Series(np.where(m)[0]).groupby(unit[m]).apply(np.array).reindex(units).to_list()
        point = (eer_threshold(a['scores'][k][m & isb], a['scores'][k][m & ~isb])[1]
                 - eer_threshold(b_['scores'][k][m & isb], b_['scores'][k][m & ~isb])[1])
        diffs = []
        for _ in range(200):
            pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            pb, ps = pick[isb[pick]], pick[~isb[pick]]
            diffs.append(eer_threshold(a['scores'][k][pb], a['scores'][k][ps])[1]
                         - eer_threshold(b_['scores'][k][pb], b_['scores'][k][ps])[1])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f'    {label:<14} {point:+6.2f} [{lo:+.2f}, {hi:+.2f}]')

    e.to_csv(f'{OUT}/258_encoder_compare_eer.csv')
    t.drop(columns=['cell']).to_csv(f'{OUT}/258_encoder_compare_errors.csv', index=False)
    sc = []
    for k, d in sets.items():
        x = d.drop(columns=['path']).assign(test_set=k)
        for name, h in heads.items():
            x[name] = h['scores'][k]
        sc.append(x)
    pd.concat(sc, ignore_index=True).to_csv(f'{OUT}/258_encoder_compare_scores.csv', index=False)
    with open(f'{OUT}/258_encoder_compare_settings.json', 'w') as fh:
        json.dump({'encoders': {k: v[0] for k, v in ENCODERS.items()}, 'seeds': SEEDS, 'epochs': EPOCHS,
                   'batch': BATCH, 'p_coded': P_CODED,
                   'thresholds': {n: {'clean_val': h['thr'], 'recalibrated': h['thr_rc']} for n, h in heads.items()}},
                  fh, indent=2)
    print(f'\n  saved to {OUT}: 258_encoder_compare_eer.csv, _errors.csv, _scores.csv, _settings.json')
    print('\n  Afterwards, run layer_probe.py again for the figure; it now includes WavLM.')


# ------------------------------------------------------------------ PART 6 (dev-selected layers)
DEV_TARS = ['flac_D_aa.tar']
DEV_PER_CLASS = 2000


def dev_set():
    """A balanced dev sample (unseen attacks A09-A16) for choosing layers. Kept on Drive after the first run."""
    say('PART 6a. DEV SAMPLE FOR LAYER SELECTION (attacks not seen in training)')
    proto_path = find_file(DRIVE, 'ASVspoof5.dev.track_1.tsv')
    if not proto_path:
        print('  [SKIP] ASVspoof5.dev.track_1.tsv not on Drive (diagnosis_to_fix.py saves it)')
        return None
    cols = ['SPEAKER_ID', 'FLAC_FILE_NAME', 'SPEAKER_GENDER', 'CODEC', 'CODEC_Q', 'CODEC_SEED',
            'ATTACK_TAG', 'ATTACK_LABEL', 'KEY', 'TMP']
    proto = pd.read_csv(proto_path, sep=r'\s+', header=None, names=cols, dtype=str)
    drive_dir = f'{OUT}/dev_audio'
    os.makedirs(drive_dir, exist_ok=True)
    sel_path = f'{OUT}/dev_selection.csv'
    if os.path.exists(sel_path):
        sel = pd.read_csv(sel_path, dtype=str)
        have = index_audio(drive_dir)
        if set(sel.FLAC_FILE_NAME) <= set(have):
            sel['path'] = stage(list(sel.FLAC_FILE_NAME.map(have)), 'dev')
            print(f'  cached: {len(sel):,} dev clips on Drive')
            return sel.rename(columns={'SPEAKER_ID': 'speaker'})
    local = os.path.join(WORK, 'dev_audio')
    for tar_name in DEV_TARS:
        tar_path = os.path.join(WORK, tar_name)
        print(f'  downloading {tar_name} from Zenodo ...')
        t0 = time.time()
        try:
            urllib.request.urlretrieve(ZENODO.format(tar_name), tar_path + '.part')
        except Exception as e:
            print(f'  [SKIP] could not download {tar_name}: {e}')
            return None
        os.replace(tar_path + '.part', tar_path)
        print(f'  {os.path.getsize(tar_path) / 2**30:.1f} GB in {(time.time() - t0) / 60:.0f} min; unpacking ...')
        with tarfile.open(tar_path) as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith('.flac')
                       and '..' not in m.name and not m.name.startswith('/')]
            tf.extractall(local, members=members, filter='data')
        os.remove(tar_path)
    have = index_audio(local)
    d = proto[proto.FLAC_FILE_NAME.isin(have)]
    rng = np.random.default_rng(258)
    bona = d[d.KEY == 'bonafide']
    bona = bona.iloc[rng.permutation(len(bona))[:DEV_PER_CLASS]]
    spoof = d[d.KEY == 'spoof']
    per = max(1, DEV_PER_CLASS // max(1, spoof.ATTACK_LABEL.nunique()))
    spoof = spoof.groupby('ATTACK_LABEL', group_keys=False).apply(
        lambda g: g.iloc[rng.permutation(len(g))[:per]])
    sel = pd.concat([bona, spoof])[['FLAC_FILE_NAME', 'SPEAKER_ID', 'KEY', 'ATTACK_LABEL']].reset_index(drop=True)
    for f in sel.FLAC_FILE_NAME:
        shutil.copy(have[f], os.path.join(drive_dir, os.path.basename(have[f])))
    sel.to_csv(sel_path, index=False)
    sel['path'] = sel.FLAC_FILE_NAME.map(index_audio(drive_dir))
    print(f'  dev sample: {sel.KEY.value_counts().to_dict()}, attacks {sorted(sel.ATTACK_LABEL.unique())}')
    return sel.rename(columns={'SPEAKER_ID': 'speaker'})


def layer_select(sub, sets, feats, dev):
    """Per-layer linear probes trained on the training clips; layers chosen by EER on the dev
    sample (unseen attacks); threshold = dev EER point. Then tested once on every test set."""
    from sklearn.linear_model import LogisticRegression
    say('PART 6b. LAYERS CHOSEN ON DEV, TESTED ONCE ON EVAL')
    y = (sub.KEY == 'bonafide').to_numpy().astype(int)
    tr = (sub.part == 'train').to_numpy()
    dvb = (dev.KEY == 'bonafide').to_numpy()
    vs = views(sets)
    rows, curve = [], []
    for enc_name, f in feats.items():
        n_layers = f['train_clean'].shape[1]
        dec = {}
        for layer in range(n_layers):
            X = np.asarray(f['train_clean'][:, layer, :], dtype=np.float32)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            clf = LogisticRegression(C=0.1, max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
            g = lambda F: clf.decision_function((np.asarray(F[:, layer, :], dtype=np.float32) - mu) / sd)
            dec[layer] = {'dev': g(f['dev']), **{k: g(f[k]) for k in sets}}
            dv = dec[layer]['dev']
            curve.append({'encoder': enc_name, 'layer': layer, 'dev EER': eer_threshold(dv[dvb], dv[~dvb])[1]})
        c = pd.DataFrame([r for r in curve if r['encoder'] == enc_name])
        order = c.sort_values(['dev EER', 'layer']).layer.to_list()
        print(f'  {enc_name}: dev EER by layer: ' + ' '.join(f'{int(r.layer)}:{r["dev EER"]:.1f}' for _, r in c.iterrows()))
        for label, layers in ((f'best dev layer ({order[0]})', order[:1]), (f'top 5 dev layers {sorted(order[:5])}', order[:5])):
            ref = {l: (dec[l]['dev'].mean(), dec[l]['dev'].std()) for l in layers}
            z = lambda k: np.mean([(dec[l][k] - ref[l][0]) / ref[l][1] for l in layers], axis=0)
            dv = z('dev')
            thr = eer_threshold(dv[dvb], dv[~dvb])[0]
            r = {'encoder': enc_name, 'probe': label, 'dev EER': eer_threshold(dv[dvb], dv[~dvb])[1]}
            for tlabel, k, m in vs:
                s = z(k)
                b = (sets[k].KEY == 'bonafide').to_numpy()
                r[f'{tlabel} EER'] = eer_threshold(s[m & b], s[m & ~b])[1]
                r[f'{tlabel} real rej'] = 100 * float((s[m & b] < thr).mean())
                r[f'{tlabel} fakes acc'] = 100 * float((s[m & ~b] >= thr).mean())
            rows.append(r)
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 300)
    print('\n  Probes on dev-chosen layers (threshold = dev EER point):')
    print(t.round(2).T.to_string(header=False))
    pd.DataFrame(curve).to_csv(f'{OUT}/258_layer_dev_curve.csv', index=False)
    t.to_csv(f'{OUT}/258_layer_dev_pick.csv', index=False)
    print(f'\n  saved {OUT}/258_layer_dev_curve.csv and 258_layer_dev_pick.csv')


def main():
    p = part0()
    sub = part1(p)
    sets = part2(p, sub)
    dev = dev_set()
    feats = part3(p, sub, sets)
    if dev is not None:
        for enc_name, (model, feat_dir) in ENCODERS.items():
            feats[enc_name]['dev'] = extract([None, model], list(dev.path), 'dev_sample', feat_dir)
    heads = part4(sub, sets, feats)
    part5(sets, heads)
    if dev is not None:
        layer_select(sub, sets, feats, dev)
    print('\n\nDONE. Paste the output back.')


if __name__ == '__main__':
    main()
