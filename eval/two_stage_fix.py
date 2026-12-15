"""
Diagnosis-guided fix: change the representation where the ranking broke, then recalibrate
with a few genuine clips from the new condition.

The report diagnoses two kinds of failure. A threshold problem (ranking intact, threshold wrong)
should be fixed by recalibration alone. A ranking problem should need a representation change,
and because a better ranking does not move the threshold, it should then need recalibration too.
This script tests that prediction with a 2 x 2 design on the same test files:

                         no recalibration      recalibrated with N genuine clips
  full head              (A) baseline          (B) threshold fix only
  layer-12 probe         (C) features only     (D) both, as the diagnosis prescribes

Predictions written before running:
  - eval C07 (ranking problem): B trades rejected real speech for accepted fakes, because the
    ranking is still poor; C keeps rejecting about half of real speech; D is best of the four.
  - DFADD (threshold problem): B already fixes most of it; C alone does not.
  - eval uncoded (no problem): recalibration does no harm.

Recalibration needs only genuine audio from the new condition, which an operator can collect
(their own channel), never fakes. With N genuine clips, every score is shifted by
  dev genuine mean - mean of the N clips,
so the frozen dev threshold applies again. A global shift cannot change EER, only where the
errors fall.

Leakage rules: the layer (12) and every threshold come from the ASVspoof 5 dev sample
(attacks A09-A16), chosen in encoder_compare.py Part 6. Calibration clips come from speakers
that are removed from testing (25% of speakers per split; DFADD has only two speakers, so
there the split is by file). Each setting is repeated over 100 random splits; we report the
mean and the 2.5-97.5 percentile range across splits.

Needs only cached features and files already on Drive (made by c07_mitigation.py and
encoder_compare.py): no audio and no GPU. About 5-10 minutes on a CPU runtime.

  PART 0  inputs and row order
  PART 1  the two detectors (full head retrained, layer-12 probe), thresholds on dev
  PART 2  recalibration with N genuine clips, 100 speaker-disjoint splits
  PART 3  results and files
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from torch import nn

DRIVE = os.environ.get('DRIVE_ROOT', '/content/drive/MyDrive')
if DRIVE.startswith('/content/drive') and not os.path.ismount('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')

OUT = f'{DRIVE}/c07_mitigation'
TAG = 'b6000_eall'
FEAT = f'{OUT}/features_{TAG}'
LAYER = 12                       # chosen on dev in encoder_compare.py Part 6 (258_layer_dev_pick.csv)
SEEDS, EPOCHS, BATCH = (258, 259, 260), 10, 256
SPLITS, CAL_FRAC = 100, 0.25
N_GRID = (5, 10, 25, 50, 100)
N_MAIN = 25
GPU = torch.cuda.is_available()


def say(t):
    print(f'\n\n{t}\n' + '=' * len(t))


def eer_threshold(bona, spoof):
    cand = np.unique(np.concatenate([bona, spoof]))
    b, s = np.sort(bona), np.sort(spoof)
    frr = np.searchsorted(b, cand, side='left') / b.size
    far = 1 - np.searchsorted(s, cand, side='left') / s.size
    i = int(np.argmin(np.abs(frr - far)))
    return float(cand[i]), 100 * float((frr[i] + far[i]) / 2)


# ------------------------------------------------------------------ PART 0
def part0():
    say('PART 0. INPUTS')
    need = {'train_clean': f'{FEAT}/train_clean.npy', 'dev_sample': f'{FEAT}/dev_sample.npy',
            'eval_trimmed': f'{FEAT}/eval_trimmed.npy', 'dfadd': f'{FEAT}/dfadd.npy', 'f5': f'{FEAT}/f5.npy',
            'subset': f'{OUT}/train_subset_{TAG}.csv', 'dev_selection': f'{OUT}/dev_selection.csv',
            'scores': f'{OUT}/258_encoder_compare_scores.csv'}
    for k, v in need.items():
        print(f'    [{"PASS" if os.path.exists(v) else "MISSING"}] {k:<14} {v}')
    if not all(os.path.exists(v) for v in need.values()):
        raise SystemExit('Missing inputs: run c07_mitigation.py and encoder_compare.py (with Part 6) first.')
    feats = {k: np.load(need[k], mmap_mode='r') for k in ('train_clean', 'dev_sample', 'eval_trimmed', 'dfadd', 'f5')}
    sub = pd.read_csv(need['subset'], dtype=str)
    dev = pd.read_csv(need['dev_selection'], dtype=str)
    sc = pd.read_csv(need['scores'], dtype={'speaker': str})
    sets = {k: g.reset_index(drop=True) for k, g in sc.groupby('test_set', sort=False)}
    assert feats['train_clean'].shape[0] == len(sub), 'training features and subset csv differ in length'
    assert feats['dev_sample'].shape[0] == len(dev), 'dev features and dev_selection.csv differ in length'
    for k in ('eval_trimmed', 'dfadd', 'f5'):
        assert feats[k].shape[0] == len(sets[k]), f'{k}: features and score rows differ in length'
        print(f'  {k:<13} {len(sets[k]):>6,} files  {sets[k].KEY.value_counts().to_dict()}  '
              f'{sets[k].speaker.nunique()} speakers')
    print(f'  dev sample   {len(dev):>6,} files  {dev.KEY.value_counts().to_dict()}')
    return feats, sub, dev, sets


# ------------------------------------------------------------------ PART 1
class LayerWeightedHead(nn.Module):
    """Zahira's head, as in encoder_compare.py."""

    def __init__(self, num_layers, feature_dim):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.classifier = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 256),
                                        nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2))

    def forward(self, x):
        w = torch.softmax(self.layer_weights, dim=0)
        return self.classifier((x * w[None, :, None]).sum(dim=1))


def head_scores(model, feats, dev, bs=1024):
    model.eval()
    out = []
    with torch.inference_mode():
        for s in range(0, feats.shape[0], bs):
            lg = model(torch.from_numpy(np.asarray(feats[s:s + bs], dtype=np.float32)).to(dev)).cpu().numpy()
            out.append(lg[:, 1] - lg[:, 0])
    return np.concatenate(out)


def train_head(f_clean, y, idx, seed, dev):
    """encoder_compare.py's train_head with p_coded = 0 (the clean-only head)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LayerWeightedHead(f_clean.shape[1], f_clean.shape[2]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xc, Y = torch.from_numpy(np.asarray(f_clean[idx], dtype=np.float32)), torch.from_numpy(y[idx])
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(len(idx))
        rng.random(len(idx))                     # keeps the RNG stream identical to encoder_compare.py
        for s in range(0, len(idx), BATCH):
            b = order[s:s + BATCH]
            loss = nn.functional.cross_entropy(model(Xc[b].to(dev)), Y[b].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model


def part1(feats, sub, dev, sets):
    say('PART 1. THE TWO DETECTORS, THRESHOLDS FROM DEV')
    from sklearn.linear_model import LogisticRegression
    device = 'cuda' if GPU else 'cpu'
    y = (sub.KEY == 'bonafide').to_numpy().astype(np.int64)
    tr = np.where(sub.part == 'train')[0]
    keys = ('dev_sample', 'eval_trimmed', 'dfadd', 'f5')
    systems = {}

    # (1) full head: the ablation recipe's clean-only head, retrained here so it also has dev scores
    out = {k: [] for k in keys}
    for seed in SEEDS:
        m = train_head(feats['train_clean'], y, tr, seed, device)
        for k in keys:
            out[k].append(head_scores(m, feats[k], device))
        print(f'  full head seed {seed} trained')
    systems['full head'] = {k: np.mean(v, axis=0) for k, v in out.items()}

    # (2) layer-12 probe, exactly as encoder_compare.py layer_select (z-scored with dev statistics)
    X = np.asarray(feats['train_clean'][:, LAYER, :], dtype=np.float32)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    clf = LogisticRegression(C=0.1, max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
    raw = {k: clf.decision_function((np.asarray(feats[k][:, LAYER, :], dtype=np.float32) - mu) / sd) for k in keys}
    m0, s0 = raw['dev_sample'].mean(), raw['dev_sample'].std()
    systems[f'layer-{LAYER} probe'] = {k: (v - m0) / s0 for k, v in raw.items()}

    dvb = (dev.KEY == 'bonafide').to_numpy()
    info = {}
    for name, s in systems.items():
        thr, dev_eer = eer_threshold(s['dev_sample'][dvb], s['dev_sample'][~dvb])
        info[name] = {'thr': thr, 'dev_eer': dev_eer, 'dev_genuine_mean': float(s['dev_sample'][dvb].mean())}
        line = f'  {name:<16} dev EER {dev_eer:5.2f}%  threshold {thr:+.3f}  |'
        for label, k, m in views(sets):
            b = (sets[k].KEY == 'bonafide').to_numpy()
            line += f'  {label} EER {eer_threshold(s[k][m & b], s[k][m & ~b])[1]:5.2f}'
        print(line)
    # Row-order check: the probe must reproduce encoder_compare.py's C07 EER for layer 12 (13.08%)
    ev = sets['eval_trimmed']
    c = (ev.condition == 'C07').to_numpy()
    b = (ev.KEY == 'bonafide').to_numpy()
    probe_c07 = eer_threshold(systems[f'layer-{LAYER} probe']['eval_trimmed'][c & b],
                              systems[f'layer-{LAYER} probe']['eval_trimmed'][c & ~b])[1]
    print(f'\n  check: layer-{LAYER} probe C07 EER {probe_c07:.2f}% (encoder_compare.py reported 13.08%)')
    if abs(probe_c07 - 13.08) > 0.3 and DRIVE.startswith('/content'):
        raise SystemExit('  [FAIL] does not match: the feature rows and score rows are not aligned')
    return systems, info


# ------------------------------------------------------------------ PART 2
def views(sets):
    ev = sets['eval_trimmed']
    return [('uncoded', 'eval_trimmed', (ev.condition == 'uncoded').to_numpy()),
            ('C07', 'eval_trimmed', (ev.condition == 'C07').to_numpy()),
            ('DFADD', 'dfadd', np.ones(len(sets['dfadd']), bool)),
            ('F5-TTS', 'f5', np.ones(len(sets['f5']), bool))]


def splits(d, m, rng):
    """Yield (calibration genuine indices, test indices) with calibration speakers removed from test."""
    idx = np.where(m)[0]
    isb = (d.KEY == 'bonafide').to_numpy()
    spk = d.speaker.to_numpy()
    units = np.unique(spk[idx])
    for _ in range(SPLITS):
        if len(units) >= 10:
            cal_units = rng.choice(units, max(1, int(round(CAL_FRAC * len(units)))), replace=False)
            cal_mask = np.isin(spk, cal_units)
            cal = idx[cal_mask[idx] & isb[idx]]
            test = idx[~cal_mask[idx]]
        else:                                         # DFADD: two speakers, split real files instead
            real = idx[isb[idx]]
            cal = rng.choice(real, int(round(CAL_FRAC * len(real))), replace=False)
            test = np.setdiff1d(idx, cal)
        yield cal, test


def rates(s, isb, thr):
    frr = 100 * float((s[isb] < thr).mean())
    far = 100 * float((s[~isb] >= thr).mean())
    return frr, far, (frr + far) / 2


def part2(systems, info, sets):
    say(f'PART 2. RECALIBRATION WITH N GENUINE CLIPS ({SPLITS} speaker-disjoint splits)')
    rows = []
    for label, k, m in views(sets):
        d = sets[k]
        isb = (d.KEY == 'bonafide').to_numpy()
        rng = np.random.default_rng(258)
        plan = list(splits(d, m, rng))                 # the same splits for both detectors
        n_cal = int(np.median([len(c) for c, _ in plan]))
        print(f'  {label:<8} {len(plan)} splits, ~{n_cal} genuine calibration clips available per split')
        for name, s_all in systems.items():
            s = s_all[k]
            thr, ref = info[name]['thr'], info[name]['dev_genuine_mean']
            for split_id, (cal, test) in enumerate(plan):
                frr, far, hter = rates(s[test], isb[test], thr)
                rows.append(dict(test=label, system=name, method='none', N=0, split=split_id,
                                 real_rejected=frr, fakes_accepted=far, HTER=hter))
                for n in N_GRID:
                    if n > len(cal):
                        continue
                    pick = np.random.default_rng(1000 * split_id + n).choice(cal, n, replace=False)
                    shift = ref - s[pick].mean()
                    frr, far, hter = rates(s[test] + shift, isb[test], thr)
                    rows.append(dict(test=label, system=name, method='recalibrated', N=n, split=split_id,
                                     real_rejected=frr, fakes_accepted=far, HTER=hter))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ PART 3
def summarize(r):
    g = r.groupby(['test', 'system', 'method', 'N'], sort=False)
    out = g[['real_rejected', 'fakes_accepted', 'HTER']].mean()
    for col in ('real_rejected', 'fakes_accepted', 'HTER'):
        out[f'{col}_lo'] = g[col].quantile(0.025)
        out[f'{col}_hi'] = g[col].quantile(0.975)
    return out.reset_index()


def part3(r, systems, info, sets):
    say('PART 3. RESULTS')
    s = summarize(r)
    pd.set_option('display.width', 250)
    main = s[(s.N == 0) | (s.N == N_MAIN)].copy()
    main['cell'] = main.apply(lambda x: f'{x.real_rejected:5.1f} / {x.fakes_accepted:5.1f}  (HTER {x.HTER:4.1f})', axis=1)
    main['column'] = main.method.map({'none': 'no recalibration', 'recalibrated': f'recalibrated, N={N_MAIN}'})
    print(f'  Real rejected / fakes accepted, % at the dev threshold (mean over {SPLITS} splits, test speakers only)')
    order = ['uncoded', 'C07', 'DFADD', 'F5-TTS']
    tab = main.pivot_table(index=['test', 'system'], columns='column', values='cell', aggfunc='first')
    tab = tab.reindex([(t, n) for t in order for n in systems])
    print(tab.to_string())

    print(f'\n  HTER % against N (number of genuine calibration clips), mean over splits')
    hs = s[s.method == 'recalibrated'].pivot_table(index=['test', 'system'], columns='N', values='HTER')
    hs.insert(0, 'none', s[s.method == 'none'].set_index(['test', 'system']).HTER)
    print(hs.reindex([(t, n) for t in order for n in systems]).round(2).to_string())

    eer_rows = []
    for label, k, m in views(sets):
        b = (sets[k].KEY == 'bonafide').to_numpy()
        for name, sc in systems.items():
            eer_rows.append({'test': label, 'system': name,
                             'EER': eer_threshold(sc[k][m & b], sc[k][m & ~b])[1]})
    e = pd.DataFrame(eer_rows)
    print('\n  EER % on all files (unchanged by recalibration, which is a global shift)')
    print(e.pivot(index='system', columns='test', values='EER')[order].round(2).to_string())

    s.round(3).to_csv(f'{OUT}/258_two_stage_fix.csv', index=False)
    e.round(3).to_csv(f'{OUT}/258_two_stage_eer.csv', index=False)
    sc_rows = []
    for k, d in sets.items():
        x = d[['filename', 'speaker', 'KEY', 'test_set']].copy()
        if 'condition' in d:
            x['condition'] = d.condition
        for name, sc in systems.items():
            x[name] = sc[k]
        sc_rows.append(x)
    pd.concat(sc_rows, ignore_index=True).to_csv(f'{OUT}/258_two_stage_scores.csv', index=False)
    with open(f'{OUT}/258_two_stage_settings.json', 'w') as fh:
        json.dump({'layer': LAYER, 'seeds': SEEDS, 'epochs': EPOCHS, 'batch': BATCH, 'splits': SPLITS,
                   'calibration_speaker_fraction': CAL_FRAC, 'N_grid': N_GRID, 'N_main': N_MAIN,
                   'recalibration': 'score + (dev genuine mean - mean of N genuine calibration clips)',
                   'detectors': info}, fh, indent=2)
    print(f'\n  saved to {OUT}: 258_two_stage_fix.csv, _eer.csv, _scores.csv, _settings.json')


def main():
    feats, sub, dev, sets = part0()
    systems, info = part1(feats, sub, dev, sets)
    r = part2(systems, info, sets)
    part3(r, systems, info, sets)
    print('\n\nDONE. Paste the output back.')


if __name__ == '__main__':
    main()
