"""
From diagnosis to fix: two score-only ideas, no new audio and no retraining.

Our finding across C07, DFADD and F5-TTS: detectors still rank real above fake, but the
threshold chosen on dev doesn't carry over. Two cheap fixes, both decided on dev only:

  A. Fusion. AASIST and XLS-R fail in opposite ways, so combine them: z-score each detector
     with dev statistics, fit a 2-weight logistic regression on dev, threshold at the dev EER.

  B. Speaker-referenced scoring. In the fraud scenario we usually hold a few genuine
     recordings of the person being impersonated. Score a clip relative to that speaker's
     own enrolment clips:  ref_score = score - mean(score of K enrolment clips).
     Enrolment clips are genuine, uncoded, and removed from the test set together with any
     coded copy of them (same CODEC_SEED) and, on F5-TTS, the fake of the same sentence.
     The threshold is again the dev EER point, computed the same way on dev speakers.

Every method is evaluated on the same test files, so the rows are directly comparable.
Runs on CPU in a few minutes. Needs the score files already on Drive; nothing is trained on
eval, DFADD or F5-TTS (they contribute no labels to any choice).

  PART 0  find and load scores (dev, eval, DFADD, F5-TTS) for both detectors
  PART 1  enrolment split and the six scores (AASIST, XLS-R, fusion; each raw and speaker-referenced)
  PART 2  thresholds on dev, frozen
  PART 3  results: EER per dataset, then errors at the frozen threshold with speaker-bootstrap CIs
  PART 4  how many enrolment clips are needed (K = 1, 3, 5, 10)
"""
import glob
import io
import json
import os
import sys
import tarfile
import urllib.request

import numpy as np
import pandas as pd

if not os.path.ismount('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')

DRIVE = '/content/drive/MyDrive'
SHRIYA = f'{DRIVE}/shriya_aasist'
XLSR_SCORES = f'{DRIVE}/XLS-R/ssl_detector/scores'
OUT = f'{DRIVE}/diagnosis_to_fix'
ZENODO = 'https://zenodo.org/records/14498691/files/{}?download=1'
GITHUB_RAW = ('https://raw.githubusercontent.com/cmpe258-deepfake-detection-sjsu/'
              'deepfake_audio_detection/{}/results/258_xlsr_dfadd.tsv')
PROTO_COLS = ['SPEAKER_ID', 'FLAC_FILE_NAME', 'SPEAKER_GENDER', 'CODEC', 'CODEC_Q',
              'CODEC_SEED', 'ATTACK_TAG', 'ATTACK_LABEL', 'KEY', 'TMP']
K = 5                 # enrolment clips per speaker
K_SWEEP = (1, 3, 5, 10)
SEED = 258
B_BOOT = 1000
DETS = ('AASIST', 'XLS-R')


def say(t):
    print(f'\n\n{t}\n' + '=' * len(t))


def find(root, name):
    for dirpath, dirnames, files in os.walk(root, followlinks=True):
        dirnames[:] = [d for d in dirnames if not d.startswith('.')]
        if name in files:
            return os.path.join(dirpath, name)
    return None


def stem(x):
    return os.path.splitext(os.path.basename(str(x)))[0]


def read_scores(path, name):
    s = pd.read_csv(path, sep='\t', dtype={'filename': str})
    s['filename'] = s.filename.map(stem)
    if s.filename.duplicated().any():
        sys.exit(f'{path}: duplicate filenames')
    return s[['filename', 'cm-score']].rename(columns={'cm-score': name})


def read_proto(path):
    return pd.read_csv(path, sep=r'\s+', header=None, names=PROTO_COLS, dtype=str)


# ------------------------------------------------------------------ PART 0
def dev_protocol():
    p = find(DRIVE, 'ASVspoof5.dev.track_1.tsv')
    if p:
        return p
    os.makedirs(OUT, exist_ok=True)
    print('  dev protocol not on Drive: taking it from the official protocols archive (Zenodo) ...')
    data = urllib.request.urlopen(ZENODO.format('ASVspoof5_protocols.tar.gz')).read()
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        m = next(m for m in t.getmembers() if m.name.endswith('ASVspoof5.dev.track_1.tsv'))
        dst = os.path.join(OUT, 'ASVspoof5.dev.track_1.tsv')
        with open(dst, 'wb') as fh:
            fh.write(t.extractfile(m).read())
    return dst


def xlsr_dfadd():
    for name in ('258_xlsr_dfadd.tsv', 'xlsr_dfadd.tsv'):
        p = find(DRIVE, name)
        if p:
            return pd.read_csv(p, sep='\t', dtype=str), p
    for branch in ('main', 'zahira_xlsr-fin'):
        try:
            txt = urllib.request.urlopen(GITHUB_RAW.format(branch)).read().decode()
            return pd.read_csv(io.StringIO(txt), sep='\t', dtype=str), f'GitHub {branch}'
        except Exception:
            pass
    return None, None


def part0():
    say('PART 0. SCORES')
    paths = {
        'AASIST dev': f'{SHRIYA}/scores/aasist_dev.tsv',
        'AASIST eval': f'{SHRIYA}/scores/aasist_eval.tsv',
        'AASIST DFADD': f'{SHRIYA}/scores/aasist_dfadd.tsv',
        'XLS-R dev': f'{XLSR_SCORES}/xlsr_dev.tsv',
        'XLS-R eval': f'{XLSR_SCORES}/xlsr_eval.tsv',
        'eval protocol': f'{SHRIYA}/keys/ASVspoof5.eval.track_1.tsv',
        'DFADD protocol': f'{SHRIYA}/dfadd/dfadd_test_protocol.tsv',
        'F5-TTS scores': f'{DRIVE}/fresh_tts_results/fresh_tts_scores_both.tsv',
    }
    for k, v in list(paths.items()):
        if not os.path.exists(v):
            alt = find(DRIVE, os.path.basename(v))
            paths[k] = alt
        print(f'    [{"PASS" if paths[k] else "MISSING"}] {k:<15} {paths[k] or ""}')
    need = ['AASIST dev', 'AASIST eval', 'XLS-R dev', 'XLS-R eval', 'eval protocol']
    if not all(paths[k] for k in need):
        sys.exit('Missing required files above.')
    data = {}

    # dev
    dp = read_proto(dev_protocol())
    dev = dp[['FLAC_FILE_NAME', 'SPEAKER_ID', 'KEY', 'CODEC', 'CODEC_SEED']].rename(
        columns={'FLAC_FILE_NAME': 'filename', 'SPEAKER_ID': 'speaker'})
    for d in DETS:
        dev = dev.merge(read_scores(paths[f'{d} dev'], d), on='filename', how='inner')
    data['dev'] = dev

    # eval
    ep = read_proto(paths['eval protocol'])
    ev = ep[['FLAC_FILE_NAME', 'SPEAKER_ID', 'KEY', 'CODEC', 'CODEC_SEED', 'ATTACK_LABEL']].rename(
        columns={'FLAC_FILE_NAME': 'filename', 'SPEAKER_ID': 'speaker'})
    for d in DETS:
        ev = ev.merge(read_scores(paths[f'{d} eval'], d), on='filename', how='inner')
    data['eval'] = ev

    # DFADD (both detectors only if the names join)
    if paths['AASIST DFADD'] and paths['DFADD protocol']:
        pr = pd.read_csv(paths['DFADD protocol'], sep='\t', dtype=str)
        pr['filename'] = pr.filename.map(stem)
        df = pr.rename(columns={'SPEAKER_ID': 'speaker'})[['filename', 'speaker', 'GENERATOR', 'KEY']]
        df = df.merge(read_scores(paths['AASIST DFADD'], 'AASIST'), on='filename', how='inner')
        xd, src = xlsr_dfadd()
        if xd is not None:
            xd['filename'] = xd.filename.map(stem)
            xd = xd[['filename', 'cm-score']].rename(columns={'cm-score': 'XLS-R'})
            xd['XLS-R'] = xd['XLS-R'].astype(float)
            j = df.merge(xd, on='filename', how='inner')
            print(f'    XLS-R DFADD from {src}: {len(j):,} of {len(df):,} files join')
            if len(j) >= 0.95 * len(df):
                data['DFADD'] = j
        if 'DFADD' not in data:
            print('    [NOTE] DFADD skipped: XLS-R scores missing or names did not join')

    # F5-TTS
    if paths['F5-TTS scores']:
        f5 = pd.read_csv(paths['F5-TTS scores'], sep='\t', dtype={'filename': str, 'pair': str, 'speaker': str})
        data['F5-TTS'] = f5[['filename', 'speaker', 'KEY', 'pair', 'AASIST', 'XLS-R']]

    for k, d in data.items():
        if d[list(DETS)].isna().any().any():
            sys.exit(f'{k}: missing scores')
        print(f'  {k:<7} {len(d):>8,} files  {d.KEY.value_counts().to_dict()}  speakers {d.speaker.nunique()}')
    if len(data['eval']) != 680774:
        print(f'  [NOTE] eval has {len(data["eval"]):,} files after the join (expected 680,774)')
    return data


# ------------------------------------------------------------------ PART 1
def enrol(df, k, seed, name):
    """Pick k genuine uncoded clips per speaker. Returns (per-speaker enrolment means, test mask).
    Speakers without k+1 eligible clips are dropped from the test set for every method."""
    rng = np.random.default_rng(seed)
    elig = (df.KEY == 'bonafide').to_numpy().copy()
    if 'CODEC' in df:
        elig &= (df.CODEC == '-').to_numpy()
    chosen = []
    for spk, idx in pd.Series(np.where(elig)[0]).groupby(df.speaker.to_numpy()[elig]):
        idx = idx.to_numpy()
        if len(idx) > k:
            chosen.append(rng.choice(idx, k, replace=False))
    chosen = np.concatenate(chosen) if chosen else np.array([], int)
    e = df.iloc[chosen]
    means = e.groupby('speaker')[[c for c in df.columns if c in DETS or c == 'Fusion']].mean()
    test = (~df.index.isin(chosen)) & df.speaker.isin(means.index).to_numpy()
    enrolled = set(e.filename)
    if 'CODEC_SEED' in df:                                          # coded copies of enrolment clips
        test &= ~df.CODEC_SEED.isin(enrolled).to_numpy()
    if 'pair' in df:                                                # the fake of an enrolment sentence
        test &= ~df.pair.isin(set(e.pair)).to_numpy()
    return means, test


class Fusion:
    """z-score each detector with dev stats, then logistic regression on dev."""

    def fit(self, dev):
        from sklearn.linear_model import LogisticRegression
        self.mu = dev[list(DETS)].mean()
        self.sd = dev[list(DETS)].std()
        y = (dev.KEY == 'bonafide').to_numpy().astype(int)
        self.lr = LogisticRegression(class_weight='balanced', max_iter=1000).fit(self.z(dev), y)
        w = dict(zip(DETS, self.lr.coef_[0]))
        print(f'  fusion weights (fitted on dev, z-scored): AASIST {w["AASIST"]:.2f}, XLS-R {w["XLS-R"]:.2f}')
        return self

    def z(self, df):
        return ((df[list(DETS)] - self.mu) / self.sd).to_numpy()

    def score(self, df):
        return self.lr.decision_function(self.z(df))


def build(data, k, seed, fusion, verbose=True):
    """Adds Fusion and the three *-ref columns; returns {dataset: test-only frame}."""
    out = {}
    for name, df in data.items():
        df = df.reset_index(drop=True).copy()
        df['Fusion'] = fusion.score(df)
        means, test = enrol(df, k, seed, name)
        for c in ('AASIST', 'XLS-R', 'Fusion'):
            df[f'{c} ref'] = df[c] - df.speaker.map(means[c])
        t = df[test].reset_index(drop=True)
        if t.KEY.nunique() < 2 and verbose:
            print(f'  [NOTE] {name}: no speaker has {k + 1} genuine clips; left out')
        if verbose:
            print(f'  {name:<7} enrolled {len(means):,} speakers x {k} clips; test {len(t):,} files '
                  f'({len(df) - len(t):,} removed: enrolment clips, their copies, dropped speakers)')
        out[name] = t
    return out


METHODS = ['AASIST', 'XLS-R', 'Fusion', 'AASIST ref', 'XLS-R ref', 'Fusion ref']


# ------------------------------------------------------------------ PART 2
def pick_threshold(bona, spoof):
    cand = np.unique(np.concatenate((bona, spoof)))
    b, s = np.sort(bona), np.sort(spoof)
    frr = np.searchsorted(b, cand, side='left') / b.size
    far = 1.0 - np.searchsorted(s, cand, side='left') / s.size
    i = int(np.argmin(np.abs(frr - far)))
    return float(cand[i]), 100 * float((frr[i] + far[i]) / 2)


def thresholds(dev):
    isb = (dev.KEY == 'bonafide').to_numpy()
    return {m: pick_threshold(dev[m].to_numpy()[isb], dev[m].to_numpy()[~isb]) for m in METHODS}


# ------------------------------------------------------------------ PART 3
def eer(df, m):
    isb = (df.KEY == 'bonafide').to_numpy()
    return pick_threshold(df[m].to_numpy()[isb], df[m].to_numpy()[~isb])[1]


def rate(df, m, thr, mask, kind, draws, speakers):
    """kind 'frr' on bona fide rows, 'far' on spoof rows. Speaker bootstrap CI."""
    sub = df[mask]
    if len(sub) == 0:
        return np.nan, np.nan, np.nan, 0
    sc = sub[m].to_numpy()
    err = (sc < thr) if kind == 'frr' else (sc >= thr)
    idx = pd.Index(speakers).get_indexer(sub.speaker)
    e = np.bincount(idx, weights=err.astype(float), minlength=len(speakers))
    n = np.bincount(idx, minlength=len(speakers)).astype(float)
    num, den = e[draws].sum(1), n[draws].sum(1)
    v = 100 * num[den > 0] / den[den > 0]
    return 100 * e.sum() / n.sum(), np.percentile(v, 2.5), np.percentile(v, 97.5), int(n.sum())


def slices(name, df):
    b, s = (df.KEY == 'bonafide').to_numpy(), (df.KEY == 'spoof').to_numpy()
    if name == 'eval':
        unc = (df.CODEC == '-').to_numpy()
        return [('eval: real rejected, uncoded', b & unc, 'frr'),
                ('eval: real rejected, C07', b & (df.CODEC == 'C07').to_numpy(), 'frr'),
                ('eval: real rejected, all', b, 'frr'),
                ('eval: fakes accepted, A18 uncoded', s & unc & (df.ATTACK_LABEL == 'A18').to_numpy(), 'far'),
                ('eval: fakes accepted, all', s, 'far')]
    return [(f'{name}: real rejected', b, 'frr'), (f'{name}: fakes accepted', s, 'far')]


def part3(test, thr):
    say(f'PART 3. RESULTS (K = {K} enrolment clips; thresholds frozen on dev)')
    print('  EER % (threshold-free; how well each score ranks real above fake)')
    rows = []
    for name, df in test.items():
        rows.append({'dataset': name, **{m: round(eer(df, m), 2) for m in METHODS}})
    e = pd.DataFrame(rows).set_index('dataset')
    print(e.to_string())

    print('\n  Errors at the frozen dev threshold, % [95% speaker-bootstrap interval]')
    table = []
    rng = np.random.default_rng(SEED)
    for name, df in test.items():
        speakers = np.sort(df.speaker.unique())
        draws = rng.integers(0, len(speakers), (B_BOOT, len(speakers)))
        for label, mask, kind in slices(name, df):
            for m in METHODS:
                v, lo, hi, n = rate(df, m, thr[m][0], mask, kind, draws, speakers)
                table.append({'slice': label, 'method': m, 'rate': v, 'lo': lo, 'hi': hi, 'n': n})
    t = pd.DataFrame(table)
    t['cell'] = t.apply(lambda r: f'{r.rate:5.1f} [{r.lo:4.1f},{r.hi:5.1f}]' if r.n else '', axis=1)
    order = list(dict.fromkeys(t.slice))
    pd.set_option('display.width', 250)
    for group in (METHODS[:3], METHODS[3:]):
        print()
        print(t[t.method.isin(group)].pivot(index='slice', columns='method', values='cell')
              .reindex(order)[group].to_string())
    return e, t


# ------------------------------------------------------------------ PART 4
def part4(data, fusion):
    say('PART 4. HOW MANY ENROLMENT CLIPS? (XLS-R ref and Fusion ref; EER % and errors at the dev threshold)')
    rows = []
    for k in K_SWEEP:
        test = build(data, k, SEED, fusion, verbose=False)
        if test['dev'].KEY.nunique() < 2:
            print(f'  K = {k}: no dev speaker has {k + 1} genuine clips; skipped')
            continue
        thr = thresholds(test['dev'])
        for name, df in test.items():
            if df.KEY.nunique() < 2:
                continue
            b = (df.KEY == 'bonafide').to_numpy()
            for m in ('XLS-R ref', 'Fusion ref'):
                sc, t0 = df[m].to_numpy(), thr[m][0]
                rows.append({'K': k, 'dataset': name, 'method': m, 'EER': round(eer(df, m), 2),
                             'real rejected': round(100 * float((sc[b] < t0).mean()), 2),
                             'fakes accepted': round(100 * float((sc[~b] >= t0).mean()), 2),
                             'test files': len(df)})
    s = pd.DataFrame(rows)
    print(s.pivot_table(index=['dataset', 'method'], columns='K',
                        values=['EER', 'real rejected', 'fakes accepted']).round(2).to_string())
    print('\n  Note: test files differ slightly by K (more enrolment clips are held out as K grows).')
    return s


def main():
    data = part0()
    say(f'PART 1. FUSION AND SPEAKER-REFERENCED SCORES (K = {K})')
    fusion = Fusion().fit(data['dev'])
    test = build(data, K, SEED, fusion)
    say('PART 2. THRESHOLDS (dev EER point, frozen)')
    thr = thresholds(test['dev'])
    for m in METHODS:
        print(f'  {m:<11} threshold {thr[m][0]:9.4f}   dev EER {thr[m][1]:5.2f}%')
    e, t = part3({k: v for k, v in test.items() if k != 'dev' and v.KEY.nunique() == 2}, thr)
    s = part4(data, fusion)
    os.makedirs(OUT, exist_ok=True)
    e.to_csv(f'{OUT}/258_fix_eer.csv')
    t.drop(columns=['cell']).to_csv(f'{OUT}/258_fix_fixed_threshold.csv', index=False)
    s.to_csv(f'{OUT}/258_fix_k_sweep.csv', index=False)
    with open(f'{OUT}/258_fix_settings.json', 'w') as fh:
        json.dump({'K': K, 'K_sweep': K_SWEEP, 'seed': SEED, 'bootstrap': B_BOOT,
                   'thresholds': {m: thr[m][0] for m in METHODS},
                   'dev_eer': {m: thr[m][1] for m in METHODS},
                   'fusion': {'mu': fusion.mu.to_dict(), 'sd': fusion.sd.to_dict(),
                              'coef': dict(zip(DETS, fusion.lr.coef_[0].tolist())),
                              'intercept': float(fusion.lr.intercept_[0])}}, fh, indent=2)
    print(f'\n  saved to {OUT}: 258_fix_eer.csv, 258_fix_fixed_threshold.csv, 258_fix_k_sweep.csv, 258_fix_settings.json')
    print('\n\nDONE. Paste the output back.')


if __name__ == '__main__':
    main()
