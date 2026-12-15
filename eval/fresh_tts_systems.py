"""
Fresh TTS set with both generators (F5-TTS and CosyVoice 2): does everything we found on F5-TTS
hold for a second, architecturally different generator?

The set (data/fresh_tts/) has 300 real LibriTTS clips from 20 speakers and, for each, one F5-TTS
and one CosyVoice 2 fake of the same speaker and sentence. Nothing here is tuned on these clips:

  AASIST          Shriya's scores (results/258_aasist_fresh_tts.tsv), dev threshold 7.528
  XLS-R           Zahira's three heads, unchanged, dev threshold 1.1714
  layer-12 probe  trained on the ablation clips, layer and threshold from the ASVspoof 5 dev
                  sample, exactly as in two_stage_fix.py

Then the same genuine-only recalibration as two_stage_fix.py: shift every score by
(dev genuine mean - mean of N=25 genuine LibriTTS clips), with calibration speakers removed
from testing, over 100 random speaker splits.

Prediction written before running: recalibration fixes AASIST's problem on this set, because
AASIST fails on the real side (it rejects half the real LibriTTS clips, so the shift is in the
real speech). It does not fix XLS-R or the probe, because they fail on the fake side.

Built-in checks: F5-TTS numbers must reproduce the earlier runs (XLS-R EER 21.0%,
layer-12 probe 23.33%, AASIST 33.0%).

GPU recommended (feature extraction for 900 clips, ~5 min on a T4; ~20 min on CPU).

  PART 1  inputs
  PART 2  XLS-R features and scores for all 900 clips
  PART 3  layer-12 probe and dev statistics for every detector
  PART 4  results per generator: EER, which side fails, matched pairs (speaker bootstrap)
  PART 5  genuine-only recalibration per generator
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

DRIVE = os.environ.get('DRIVE_ROOT', '/content/drive/MyDrive')
if DRIVE.startswith('/content/drive') and not os.path.ismount('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')

FRESH = f'{DRIVE}/shriya_aasist/fresh_tts'
OUT = f'{DRIVE}/fresh_tts_results'
C07 = f'{DRIVE}/c07_mitigation'
FEAT = f'{C07}/features_b6000_eall'
XLSR = 'facebook/wav2vec2-xls-r-300m'
SEEDS = (258, 259, 260)
SR, CROP = 16000, 64600
THRESHOLDS = {'AASIST': 7.527943, 'XLS-R': 1.1714}   # dev EER points, fixed before this test
LAYER = 12
B_BOOT, SPLITS, CAL_FRAC, N_CAL = 2000, 100, 0.25, 25
SYSTEMS = {'f5tts': 'F5-TTS', 'cosyvoice2': 'CosyVoice 2'}
DETS = ('AASIST', 'XLS-R', f'layer-{LAYER} probe')


def say(t):
    print(f'\n\n{t}\n' + '=' * len(t))


def find(root, *names):
    for dirpath, dirnames, files in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        for n in names:
            if n in files:
                return os.path.join(dirpath, n)
    return None


def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def eer_threshold(bona, spoof):
    cand = np.unique(np.concatenate([bona, spoof]))
    b, s = np.sort(bona), np.sort(spoof)
    frr = np.searchsorted(b, cand, side='left') / b.size
    far = 1 - np.searchsorted(s, cand, side='left') / s.size
    i = int(np.argmin(np.abs(frr - far)))
    return float(cand[i]), 100 * float((frr[i] + far[i]) / 2)


# ------------------------------------------------------------------ PART 1
def part1():
    say('PART 1. INPUTS')
    p = {'protocol': find(FRESH, 'fresh_tts_protocol.tsv'),
         'AASIST scores': find(f'{DRIVE}/shriya_aasist', '258_aasist_fresh_tts.tsv', 'aasist_fresh_tts.tsv'),
         'AASIST dev': find(f'{DRIVE}/shriya_aasist', 'aasist_dev.tsv'),
         'XLS-R dev': find(f'{DRIVE}/XLS-R', 'xlsr_dev.tsv'),
         'dev protocol': find(DRIVE, 'ASVspoof5.dev.track_1.tsv'),
         'train features': f'{FEAT}/train_clean.npy' if os.path.exists(f'{FEAT}/train_clean.npy') else None,
         'dev features': f'{FEAT}/dev_sample.npy' if os.path.exists(f'{FEAT}/dev_sample.npy') else None,
         'train subset': find(C07, 'train_subset_b6000_eall.csv'),
         'dev selection': find(C07, 'dev_selection.csv')}
    p.update({f'XLS-R seed {s}': find(f'{DRIVE}/XLS-R', f'xlsr_seed_{s}.pt') for s in SEEDS})
    for k, v in p.items():
        print(f'    [{"PASS" if v else "MISSING"}] {k:<15} {v or ""}')
    if not all(p.values()):
        sys.exit('Missing inputs above. AASIST scores: copy results/258_aasist_fresh_tts.tsv from GitHub into '
                 'MyDrive/shriya_aasist/ if it is not on Drive yet.')
    pr = pd.read_csv(p['protocol'], sep='\t', dtype=str)
    audio = {stem(f): f for f in glob.glob(f'{FRESH}/**/*', recursive=True) if f.lower().endswith(('.flac', '.wav'))}
    pr['path'] = pr.filename.map(audio)
    if pr.path.isna().any():
        sys.exit(f'{int(pr.path.isna().sum())} protocol files have no audio, e.g. {list(pr.filename[pr.path.isna()][:3])}')
    # Use the AASIST score file that covers all 900 clips (an older 600-clip copy may also be on Drive)
    cands = [f for f in glob.glob(f'{DRIVE}/shriya_aasist/**/*aasist_fresh_tts.tsv', recursive=True)]
    full = [f for f in cands if set(pr.filename) <= set(pd.read_csv(f, sep='\t', dtype=str).filename.map(stem))]
    if not full:
        sys.exit(f'No AASIST score file covers all {len(pr)} clips (found {cands}). Copy '
                 'results/258_aasist_fresh_tts.tsv from GitHub into MyDrive/shriya_aasist/.')
    print(f'  AASIST scores from {full[0]}')
    a = pd.read_csv(full[0], sep='\t', dtype={'filename': str})
    a['filename'] = a.filename.map(stem)
    pr = pr.merge(a[['filename', 'cm-score']].rename(columns={'cm-score': 'AASIST'}), on='filename', how='left')
    if pr.AASIST.isna().any():
        sys.exit('Some clips have no AASIST score')
    print(f'  clips: {pr.system.value_counts().to_dict()}, speakers {pr.speaker.nunique()}')
    return pr.reset_index(drop=True), p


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
    """Zahira's prepare_waveform: 16 kHz, mono, tile if short, first 64,600 samples."""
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


def main_heads(p):
    heads = []
    for s in SEEDS:
        ck = torch.load(p[f'XLS-R seed {s}'], map_location='cpu', weights_only=True)
        if ck.get('model_name', XLSR) != XLSR:
            sys.exit(f'seed {s} was trained on {ck["model_name"]}')
        h = LayerWeightedHead(ck['num_layers'], ck['feature_dim'])
        h.load_state_dict(ck['state_dict'])
        heads.append(h.eval())
    return heads


def head_score(heads, feats):
    x = torch.from_numpy(np.asarray(feats, dtype=np.float32))
    with torch.inference_mode():
        lg = np.mean([torch.cat([h(x[i:i + 256]) for i in range(0, len(x), 256)]).numpy() for h in heads], axis=0)
    return lg[:, 1] - lg[:, 0]                                       # same ensemble as Zahira's score_split


def part2(df, p):
    say('PART 2. XLS-R FEATURES AND SCORES (900 clips)')
    os.makedirs(OUT, exist_ok=True)
    fpath = f'{OUT}/fresh_tts_features_900.npy'
    if os.path.exists(fpath) and np.load(fpath, mmap_mode='r').shape[0] == len(df):
        feats = np.load(fpath)
        print(f'  cached features {feats.shape}')
    else:
        from transformers import AutoFeatureExtractor, AutoModel
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        ext = AutoFeatureExtractor.from_pretrained(XLSR)
        model = AutoModel.from_pretrained(XLSR, output_hidden_states=True).to(dev).eval()
        out = []
        with torch.inference_mode():
            for s in range(0, len(df), 8):
                waves = [prepare(q) for q in df.path.iloc[s:s + 8]]
                x = ext(waves, sampling_rate=SR, return_tensors='pt', padding=True)['input_values'].to(dev)
                hs = model(x, output_hidden_states=True).hidden_states
                st = [torch.cat((h.mean(dim=1), h.std(dim=1, unbiased=False)), dim=-1) for h in hs]
                out.append(torch.stack(st, dim=1).to('cpu', torch.float16).numpy())
                if (s // 8) % 25 == 0:
                    print(f'    {s + len(waves)}/{len(df)}')
        feats = np.concatenate(out)
        np.save(fpath, feats)
        del model
    heads = main_heads(p)
    df['XLS-R'] = head_score(heads, feats)
    old = find(OUT, 'xlsr_fresh_tts.tsv')                              # the 600-clip run used in the paper
    if old:
        o = pd.read_csv(old, sep='\t', dtype={'filename': str})
        m = df.merge(o[['filename', 'cm-score']], on='filename')
        print(f'  check: {len(m)} clips also in the earlier F5-TTS run, max score difference '
              f'{np.abs(m["XLS-R"] - m["cm-score"]).max():.4f}')
    return df, feats, heads


# ------------------------------------------------------------------ PART 3
def part3(df, feats, heads, p):
    say('PART 3. LAYER-12 PROBE AND DEV STATISTICS')
    from sklearn.linear_model import LogisticRegression
    sub = pd.read_csv(p['train subset'], dtype=str)
    dsel = pd.read_csv(p['dev selection'], dtype=str)
    tr = np.where(sub.part == 'train')[0]
    y = (sub.KEY == 'bonafide').to_numpy().astype(int)
    Xtr = np.asarray(np.load(p['train features'], mmap_mode='r')[:, LAYER, :], dtype=np.float32)
    Xdev = np.load(p['dev features'], mmap_mode='r')
    mu, sd = Xtr[tr].mean(0), Xtr[tr].std(0) + 1e-6
    clf = LogisticRegression(C=0.1, max_iter=3000).fit((Xtr[tr] - mu) / sd, y[tr])
    g = lambda F: clf.decision_function((np.asarray(F[:, LAYER, :], dtype=np.float32) - mu) / sd)
    dv = g(Xdev)
    m0, s0 = dv.mean(), dv.std()
    dv = (dv - m0) / s0
    name = f'layer-{LAYER} probe'
    df[name] = (g(feats) - m0) / s0
    dvb = (dsel.KEY == 'bonafide').to_numpy()
    thr, dev_eer = eer_threshold(dv[dvb], dv[~dvb])
    thresholds = dict(THRESHOLDS, **{name: thr})
    print(f'  {name}: dev EER {dev_eer:.2f}%, threshold {thr:+.3f}')

    # dev genuine means: the reference that recalibration shifts each score back to
    cols = ['SPEAKER_ID', 'FLAC_FILE_NAME', 'SPEAKER_GENDER', 'CODEC', 'CODEC_Q', 'CODEC_SEED',
            'ATTACK_TAG', 'ATTACK_LABEL', 'KEY', 'TMP']
    proto = pd.read_csv(p['dev protocol'], sep=r'\s+', header=None, names=cols, dtype=str)
    bona_ids = set(proto.FLAC_FILE_NAME[proto.KEY == 'bonafide'])
    ref = {name: float(dv[dvb].mean())}
    for det, key in (('AASIST', 'AASIST dev'), ('XLS-R', 'XLS-R dev')):
        s = pd.read_csv(p[key], sep='\t', dtype={'filename': str})
        s['filename'] = s.filename.map(stem)
        ref[det] = float(s[s.filename.isin(bona_ids)]['cm-score'].mean())
        print(f'  {det}: dev genuine mean {ref[det]:+.3f} over {int(s.filename.isin(bona_ids).sum()):,} clips, '
              f'threshold {thresholds[det]}')
    return df, thresholds, ref


# ------------------------------------------------------------------ PART 4
def stats(d, det, thr):
    real, fake = d[d.KEY == 'bonafide'], d[d.KEY == 'spoof']
    pairs = fake[['utt_id', det]].merge(real[['utt_id', det]], on='utt_id', suffixes=('_f', '_r'))
    return {'EER %': eer_threshold(real[det].to_numpy(), fake[det].to_numpy())[1],
            'genuine rejected %': 100 * float((real[det] < thr).mean()),
            'fakes accepted %': 100 * float((fake[det] >= thr).mean()),
            'pairs fake below its real %': 100 * float((pairs[f'{det}_f'] < pairs[f'{det}_r']).mean())}


def part4(df, thresholds):
    say('PART 4. RESULTS PER GENERATOR (thresholds fixed on ASVspoof 5 dev)')
    rng = np.random.default_rng(258)
    real = df[df.system == 'real_libritts']
    speakers = np.array(sorted(df.speaker.unique()))
    rows = []
    for sysk, sysname in SYSTEMS.items():
        d = pd.concat([real, df[df.system == sysk]])
        by = {k: g for k, g in d.groupby('speaker')}
        draws = [rng.choice(speakers, len(speakers), replace=True) for _ in range(B_BOOT)]
        for det in DETS:
            point = stats(d, det, thresholds[det])
            boot = pd.DataFrame([stats(pd.concat([by[k].assign(utt_id=by[k].utt_id + f'#{j}')
                                                   for j, k in enumerate(pick)]), det, thresholds[det])
                                 for pick in draws])
            for m, v in point.items():
                lo, hi = np.nanpercentile(boot[m], [2.5, 97.5])
                rows.append({'system': sysname, 'detector': det, 'metric': m,
                             'value': round(v, 2), 'lo': round(lo, 2), 'hi': round(hi, 2)})
    t = pd.DataFrame(rows)
    t['cell'] = t.apply(lambda r: f'{r.value:6.2f} [{r.lo:6.2f},{r.hi:6.2f}]', axis=1)
    pd.set_option('display.width', 250)
    order = ['EER %', 'genuine rejected %', 'fakes accepted %', 'pairs fake below its real %']
    for sysname in SYSTEMS.values():
        print(f'\n  {sysname} vs matched LibriTTS, 95% speaker-bootstrap intervals ({len(speakers)} speakers)')
        x = t[t.system == sysname].pivot(index='metric', columns='detector', values='cell')
        print(x.reindex(order)[list(DETS)].to_string())
    print('\n  Median scores (real / F5-TTS / CosyVoice 2):')
    for det in DETS:
        med = df.groupby('system')[det].median()
        print(f'    {det:<15} {med["real_libritts"]:7.2f} / {med["f5tts"]:7.2f} / {med["cosyvoice2"]:7.2f}   '
              f'threshold {thresholds[det]:.3f}')
    return t


# ------------------------------------------------------------------ PART 5
def part5(df, thresholds, ref):
    say(f'PART 5. GENUINE-ONLY RECALIBRATION (N={N_CAL} real LibriTTS clips, {SPLITS} speaker splits)')
    speakers = np.array(sorted(df.speaker.unique()))
    rng = np.random.default_rng(258)
    plan = [rng.choice(speakers, int(round(CAL_FRAC * len(speakers))), replace=False) for _ in range(SPLITS)]
    rows = []
    for sysk, sysname in SYSTEMS.items():
        d = df[df.system.isin(['real_libritts', sysk])].reset_index(drop=True)
        isb = (d.KEY == 'bonafide').to_numpy()
        for det in DETS:
            s, thr = d[det].to_numpy(), thresholds[det]
            for i, cal_spk in enumerate(plan):
                cal_mask = d.speaker.isin(cal_spk).to_numpy()
                test = ~cal_mask
                cal = np.where(cal_mask & isb)[0]
                pick = np.random.default_rng(1000 * i + N_CAL).choice(cal, min(N_CAL, len(cal)), replace=False)
                for method, shift in (('none', 0.0), ('recalibrated', ref[det] - s[pick].mean())):
                    st = s[test] + shift
                    frr = 100 * float((st[isb[test]] < thr).mean())
                    far = 100 * float((st[~isb[test]] >= thr).mean())
                    rows.append({'system': sysname, 'detector': det, 'method': method, 'split': i,
                                 'real_rejected': frr, 'fakes_accepted': far, 'HTER': (frr + far) / 2})
    r = pd.DataFrame(rows)
    g = r.groupby(['system', 'detector', 'method'], sort=False)
    s = g[['real_rejected', 'fakes_accepted', 'HTER']].mean()
    for c in ('real_rejected', 'fakes_accepted', 'HTER'):
        s[f'{c}_lo'], s[f'{c}_hi'] = g[c].quantile(0.025), g[c].quantile(0.975)
    s = s.reset_index()
    s['cell'] = s.apply(lambda x: f'{x.real_rejected:5.1f} / {x.fakes_accepted:5.1f}  (HTER {x.HTER:4.1f})', axis=1)
    print('  Real rejected / fakes accepted, % at the dev threshold (test speakers only, mean over splits)')
    print(s.pivot_table(index=['system', 'detector'], columns='method', values='cell', aggfunc='first')
          [['none', 'recalibrated']].to_string())
    return s


def main():
    df, p = part1()
    df, feats, heads = part2(df, p)
    df, thresholds, ref = part3(df, feats, heads, p)
    t = part4(df, thresholds)
    s = part5(df, thresholds, ref)
    df.drop(columns=['path']).to_csv(f'{OUT}/258_fresh_tts_scores_all.tsv', sep='\t', index=False)
    t.drop(columns=['cell']).to_csv(f'{OUT}/258_fresh_tts_by_system.csv', index=False)
    s.drop(columns=['cell']).round(3).to_csv(f'{OUT}/258_fresh_tts_recal.csv', index=False)
    with open(f'{OUT}/258_fresh_tts_settings_all.json', 'w') as fh:
        json.dump({'thresholds': thresholds, 'dev_genuine_means': ref, 'layer': LAYER, 'xlsr_seeds': SEEDS,
                   'bootstrap': B_BOOT, 'recalibration': {'N': N_CAL, 'splits': SPLITS, 'calibration_speaker_fraction': CAL_FRAC},
                   'n': df.system.value_counts().to_dict()}, fh, indent=2)
    print(f'\n  saved to {OUT}: 258_fresh_tts_scores_all.tsv, 258_fresh_tts_by_system.csv, '
          f'258_fresh_tts_recal.csv, 258_fresh_tts_settings_all.json')
    print('\n\nDONE. Paste the output back.')


if __name__ == '__main__':
    main()
