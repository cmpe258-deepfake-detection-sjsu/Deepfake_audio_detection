"""
NOTE: this is the original F5-TTS-only run (600 clips). For the two-generator set
(F5-TTS + CosyVoice 2, 900 clips) use eval/fresh_tts_systems.py, which scores each
generator separately and reproduces this script's F5-TTS numbers.

Fresh TTS test set (F5-TTS vs matched LibriTTS): score with XLS-R, then compare both detectors.

Run in Colab on a GPU (a CPU also works, ~10-15 min for 600 clips). Nothing here trains or tunes
on these files: XLS-R uses Zahira's three trained heads as they are, and both detectors use the
thresholds fixed on ASVspoof 5 dev (AASIST 7.528, XLS-R 1.1714 on cm-score).

Part 1  find inputs (Shriya's fresh_tts folder, her AASIST scores, Zahira's checkpoints)
Part 2  XLS-R scores: Zahira's preprocessing and pooling, mean logits over the 3 seeds
Part 3  results for both detectors: EER, errors at the fixed dev threshold (which side fails),
        matched-pair check (is each fake scored below its own real clip?), speaker bootstrap
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch import nn

if not os.path.ismount('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')

DRIVE = '/content/drive/MyDrive'
FRESH = f'{DRIVE}/shriya_aasist/fresh_tts'
OUT = f'{DRIVE}/fresh_tts_results'
XLSR = 'facebook/wav2vec2-xls-r-300m'
SEEDS = (258, 259, 260)
SR, CROP = 16000, 64600
THRESHOLDS = {'AASIST': 7.527943, 'XLS-R': 1.1714}   # dev EER points, fixed before this test
B_BOOT = 2000
REAL_WORDS = {'bonafide', 'bona-fide', 'bona fide', 'real', 'genuine', 'human', 'libritts'}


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


# ------------------------------------------------------------------ PART 1
def load_protocol(path):
    """Long format, one row per clip: filename, KEY (bonafide/spoof), speaker, pair.
    Accepts either one row per clip or one row per pair (a real column and a fake column)."""
    pr = pd.read_csv(path, sep='\t', dtype=str)
    cols = {c.lower(): c for c in pr.columns}
    print(f'  protocol columns: {list(pr.columns)}  ({len(pr)} rows)')

    def pick(*names):
        for n in names:
            for lc, c in cols.items():
                if lc == n:
                    return c
        for n in names:
            for lc, c in cols.items():
                if n in lc:
                    return c
        return None

    spk = pick('speaker_id', 'speaker', 'spk')
    real_col = pick('real_file', 'bonafide_file', 'real_filename', 'real_path', 'real')
    fake_col = pick('fake_file', 'spoof_file', 'fake_filename', 'fake_path', 'f5_file', 'fake')
    if real_col and fake_col and real_col != fake_col:              # one row per pair
        pr = pr.reset_index().rename(columns={'index': '_pair'})
        pair = pick('pair_id', 'pair') or '_pair'
        a = pd.DataFrame({'filename': pr[real_col].map(stem), 'KEY': 'bonafide'})
        b = pd.DataFrame({'filename': pr[fake_col].map(stem), 'KEY': 'spoof'})
        for d in (a, b):
            d['speaker'] = pr[spk].values if spk else 'all'
            d['pair'] = pr[pair].astype(str).values
        return pd.concat([a, b], ignore_index=True)
    fn = pick('filename', 'file', 'flac', 'path', 'utt')
    key = pick('key', 'label', 'class', 'type', 'source', 'system')
    if not fn or not key:
        sys.exit(f'Could not read the protocol: need a filename and a label column, found {list(pr.columns)}')
    out = pd.DataFrame({'filename': pr[fn].map(stem),
                        'KEY': np.where(pr[key].str.strip().str.lower().isin(REAL_WORDS), 'bonafide', 'spoof')})
    out['speaker'] = pr[spk].values if spk else 'all'
    pair = pick('pair_id', 'pair', 'text_id', 'sentence_id', 'sentence', 'utt_id')
    out['pair'] = pr[pair].astype(str).values if pair else out['speaker'] + '_' + out.groupby(['speaker', 'KEY']).cumcount().astype(str)
    return out


def part1():
    say('PART 1. INPUTS')
    proto = find_file(FRESH, 'fresh_tts_protocol.tsv')
    aasist = find_file(f'{DRIVE}/shriya_aasist', 'aasist_fresh_tts.tsv')
    ckpts = [find_file(f'{DRIVE}/XLS-R', f'xlsr_seed_{s}.pt') for s in SEEDS]
    for name, v in [('protocol', proto), ('AASIST scores', aasist)] + [(f'XLS-R seed {s}', c) for s, c in zip(SEEDS, ckpts)]:
        print(f'    [{"PASS" if v else "MISSING"}] {name:<14} {v or ""}')
    if not proto or not all(ckpts):
        sys.exit('Missing inputs above. Checkpoints are looked for under MyDrive/XLS-R (xlsr_seed_258.pt etc).')
    df = load_protocol(proto)
    audio = {}
    for f in glob.glob(f'{FRESH}/**/*', recursive=True):
        if f.lower().endswith(('.flac', '.wav')):
            audio[stem(f)] = f
    df['path'] = df.filename.map(audio)
    if df.path.isna().any():
        print(f'  [NOTE] {int(df.path.isna().sum())} protocol files have no audio; dropped. '
              f'e.g. {list(df.filename[df.path.isna()][:3])}')
        df = df.dropna(subset=['path'])
    if aasist:
        a = pd.read_csv(aasist, sep='\t', dtype={'filename': str})
        a['filename'] = a.filename.map(stem)
        df = df.merge(a[['filename', 'cm-score']].rename(columns={'cm-score': 'AASIST'}), on='filename', how='left')
        if df.AASIST.isna().any():
            print(f'  [NOTE] {int(df.AASIST.isna().sum())} files have no AASIST score')
    print(f'  clips: {df.KEY.value_counts().to_dict()}, speakers {df.speaker.nunique()}, pairs {df.pair.nunique()}')
    if df.filename.duplicated().any():
        sys.exit('Duplicate filenames in the protocol')
    return df.reset_index(drop=True), ckpts


# ------------------------------------------------------------------ PART 2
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


def prepare(path):
    """Zahira's prepare_waveform: 16 kHz required, mono, tile if short, first 64,600 samples."""
    w, sr = sf.read(path, dtype='float32')
    if sr != SR:
        raise ValueError(f'{path}: {sr} Hz, expected 16 kHz')
    if w.ndim > 1:
        w = w.mean(axis=1)
    if w.size == 0:
        return np.zeros(CROP, 'float32')
    if w.size < CROP:
        w = np.tile(w, CROP // w.size + 1)
    return np.ascontiguousarray(w[:CROP], dtype='float32')


def part2(df, ckpts):
    say('PART 2. XLS-R SCORES')
    os.makedirs(OUT, exist_ok=True)
    out_path = f'{OUT}/xlsr_fresh_tts.tsv'
    if os.path.exists(out_path):
        s = pd.read_csv(out_path, sep='\t', dtype={'filename': str})
        if set(s.filename) >= set(df.filename):
            print(f'  cached: {out_path}')
            return df.merge(s[['filename', 'cm-score']].rename(columns={'cm-score': 'XLS-R'}), on='filename')
    from transformers import AutoFeatureExtractor, AutoModel
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ext = AutoFeatureExtractor.from_pretrained(XLSR)
    model = AutoModel.from_pretrained(XLSR, output_hidden_states=True).to(dev).eval()
    feats = []
    with torch.inference_mode():
        for s in range(0, len(df), 8):
            waves = [prepare(p) for p in df.path.iloc[s:s + 8]]
            x = ext(waves, sampling_rate=SR, return_tensors='pt', padding=True)['input_values'].to(dev)
            hs = model(x, output_hidden_states=True).hidden_states
            st = [torch.cat((h.mean(dim=1), h.std(dim=1, unbiased=False)), dim=-1) for h in hs]
            feats.append(torch.stack(st, dim=1).to('cpu', torch.float16).numpy())
            if (s // 8) % 25 == 0:
                print(f'    {s + len(waves)}/{len(df)}')
    feats = torch.from_numpy(np.concatenate(feats)).float()
    del model
    logits = []
    for c in ckpts:
        ck = torch.load(c, map_location='cpu', weights_only=True)
        if ck.get('model_name', XLSR) != XLSR:
            sys.exit(f'{c} was trained on {ck["model_name"]}')
        head = LayerWeightedHead(ck['num_layers'], ck['feature_dim'])
        head.load_state_dict(ck['state_dict'])
        head.eval()
        with torch.inference_mode():
            logits.append(torch.cat([head(feats[i:i + 256]) for i in range(0, len(feats), 256)]).numpy())
        print(f'    scored with seed {ck["seed"]}')
    lg = np.mean(logits, axis=0)                                      # same ensemble as Zahira's score_split
    s = pd.DataFrame({'filename': df.filename, 'cm-score': lg[:, 1] - lg[:, 0],
                      'logit_spoof': lg[:, 0], 'logit_bonafide': lg[:, 1]})
    s.to_csv(out_path, sep='\t', index=False)
    print(f'  saved {out_path}')
    return df.merge(s[['filename', 'cm-score']].rename(columns={'cm-score': 'XLS-R'}), on='filename')


# ------------------------------------------------------------------ PART 3
def eer(bona, spoof):
    cand = np.unique(np.concatenate([bona, spoof]))
    b, s = np.sort(bona), np.sort(spoof)
    frr = np.searchsorted(b, cand, side='left') / b.size
    far = 1 - np.searchsorted(s, cand, side='left') / s.size
    i = int(np.argmin(np.abs(frr - far)))
    return 100 * float((frr[i] + far[i]) / 2)


def stats(d, det, thr):
    b, s = d[d.KEY == 'bonafide'][det].to_numpy(), d[d.KEY == 'spoof'][det].to_numpy()
    p = d.pivot_table(index='pair', columns='KEY', values=det, aggfunc='first').dropna()
    return {'EER %': eer(b, s),
            'genuine rejected %': 100 * float((b < thr).mean()),
            'fakes accepted %': 100 * float((s >= thr).mean()),
            'pairs fake below its real %': 100 * float((p.spoof < p.bonafide).mean()) if len(p) else np.nan}


def part3(df):
    say('PART 3. RESULTS: F5-TTS vs matched LibriTTS (thresholds fixed on ASVspoof 5 dev)')
    dets = [d for d in ('AASIST', 'XLS-R') if d in df and df[d].notna().all()]
    speakers = np.array(sorted(df.speaker.unique()))
    rng = np.random.default_rng(258)
    by_spk = {k: g for k, g in df.groupby('speaker')}
    rows = []
    for det in dets:
        point = stats(df, det, THRESHOLDS[det])
        boot = []
        for _ in range(B_BOOT):
            pick = rng.choice(speakers, len(speakers), replace=True)
            d = pd.concat([by_spk[k].assign(pair=by_spk[k].pair + f'#{j}') for j, k in enumerate(pick)])
            boot.append(stats(d, det, THRESHOLDS[det]))
        boot = pd.DataFrame(boot)
        for m, v in point.items():
            lo, hi = np.nanpercentile(boot[m], [2.5, 97.5])
            rows.append({'detector': det, 'metric': m, 'value': round(v, 2), 'lo': round(lo, 2), 'hi': round(hi, 2)})
        med = df.groupby('KEY')[det].median()
        print(f'  {det}: median score real {med.get("bonafide", np.nan):.2f}, fake {med.get("spoof", np.nan):.2f}; '
              f'dev threshold {THRESHOLDS[det]}')
    t = pd.DataFrame(rows)
    t['cell'] = t.apply(lambda r: f'{r.value:6.2f} [{r.lo:.2f}, {r.hi:.2f}]', axis=1)
    print(f'\n  95% speaker-bootstrap intervals ({len(speakers)} speakers, {B_BOOT} draws)')
    print(t.pivot(index='metric', columns='detector', values='cell')
           .reindex(['EER %', 'genuine rejected %', 'fakes accepted %', 'pairs fake below its real %']).to_string())
    print('\n  How to read it: EER = how well the detector ranks real above fake here.')
    print('  Genuine rejected / fakes accepted = what actually happens at the cut-off tuned on ASVspoof dev.')
    print('  Pairs = same speaker, same sentence: does the fake score below its own real clip? 50% = chance.')
    if len(dets) == 2:
        r = df[['AASIST', 'XLS-R']].corr(method='spearman').iloc[0, 1]
        print(f'\n  Spearman correlation between the two detectors\' scores: {r:.2f}')
    df.drop(columns=['path']).to_csv(f'{OUT}/fresh_tts_scores_both.tsv', sep='\t', index=False)
    t.drop(columns=['cell']).to_csv(f'{OUT}/fresh_tts_results.csv', index=False)
    with open(f'{OUT}/fresh_tts_settings.json', 'w') as fh:
        json.dump({'thresholds': THRESHOLDS, 'xlsr_seeds': SEEDS, 'bootstrap': B_BOOT,
                   'n': df.KEY.value_counts().to_dict(), 'speakers': int(len(speakers))}, fh, indent=2)
    print(f'\n  saved to {OUT}: xlsr_fresh_tts.tsv, fresh_tts_scores_both.tsv, fresh_tts_results.csv')
    print('\n\nDONE. Paste the output back.')
    return t


if __name__ == '__main__':
    _df, _ck = part1()
    _df = part2(_df, _ck)
    fresh_results = part3(_df)
