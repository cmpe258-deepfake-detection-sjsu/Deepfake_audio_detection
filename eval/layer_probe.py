"""
Layer-wise probes: where in the encoder does compression (C07) damage the real/fake information?

Uses only features already cached on Drive by c07_mitigation.py (and by encoder_compare.py for
WavLM, if that has run). No audio, no GPU needed; about 5 minutes per encoder on CPU.

For each of the 25 layers: a logistic-regression probe on that layer's pooled features
(mean + std), trained on the same 6,836 training clips (train speakers only), then
EER on held-out validation speakers (clean), and on the 5,000 eval originals uncoded vs their
own C07 copies. A layer that keeps its C07 EER low is one that survives compression.
"""
import os

import numpy as np
import pandas as pd

if not os.path.ismount('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')

OUT = '/content/drive/MyDrive/c07_mitigation'
TAG = 'b6000_eall'
FEATS = {'XLS-R': f'{OUT}/features_{TAG}', 'WavLM': f'{OUT}/features_{TAG}_wavlm'}
NAVY, SAGE = '#31497A', '#9BB8A8'


def eer(bona, spoof):
    cand = np.unique(np.concatenate([bona, spoof]))
    b, s = np.sort(bona), np.sort(spoof)
    frr = np.searchsorted(b, cand, side='left') / b.size
    far = 1 - np.searchsorted(s, cand, side='left') / s.size
    i = int(np.argmin(np.abs(frr - far)))
    return 100 * float((frr[i] + far[i]) / 2)


def probe(name, feat_dir, sub, ev):
    from sklearn.linear_model import LogisticRegression
    tr_c = np.load(f'{feat_dir}/train_clean.npy', mmap_mode='r')
    tr_k = np.load(f'{feat_dir}/train_coded.npy', mmap_mode='r')     # our own MP3->Encodec copies
    ev_f = np.load(f'{feat_dir}/eval_trimmed.npy', mmap_mode='r')
    assert tr_c.shape[0] == len(sub) and ev_f.shape[0] == len(ev), (tr_c.shape, ev_f.shape)
    y = (sub.KEY == 'bonafide').to_numpy().astype(int)
    tr, va = (sub.part == 'train').to_numpy(), (sub.part == 'val').to_numpy()
    yb = (ev.KEY == 'bonafide').to_numpy()
    cond = ev.condition.to_numpy()
    rows, keep = [], {}
    print(f'\n  {name}: {tr_c.shape[1]} layers')
    for layer in range(tr_c.shape[1]):
        X = np.asarray(tr_c[:, layer, :], dtype=np.float32)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        clf = LogisticRegression(C=0.1, max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
        sv = clf.decision_function((X[va] - mu) / sd)
        sk = clf.decision_function((np.asarray(tr_k[va, layer, :], dtype=np.float32) - mu) / sd)
        se = clf.decision_function((np.asarray(ev_f[:, layer, :], dtype=np.float32) - mu) / sd)
        keep[layer] = (sv, sk, se)
        r = {'encoder': name, 'layer': layer, 'val_clean': eer(sv[y[va] == 1], sv[y[va] == 0]),
             'val_coded': eer(sk[y[va] == 1], sk[y[va] == 0])}
        for c in ('uncoded', 'C07'):
            m = cond == c
            r[c] = eer(se[m & yb], se[m & ~yb])
        r['C07 - uncoded'] = r['C07'] - r['uncoded']
        rows.append(r)
        print(f'    layer {layer:2d}  val {r["val_clean"]:5.2f}  val coded {r["val_coded"]:5.2f}   '
              f'uncoded {r["uncoded"]:5.2f}   C07 {r["C07"]:5.2f}')
    t = pd.DataFrame(rows)
    return t, fair_pick(name, t, keep, y[va] == 1, ev)


def thr_at_eer(bona, spoof):
    cand = np.unique(np.concatenate([bona, spoof]))
    b, s = np.sort(bona), np.sort(spoof)
    frr = np.searchsorted(b, cand, side='left') / b.size
    far = 1 - np.searchsorted(s, cand, side='left') / s.size
    return float(cand[int(np.argmin(np.abs(frr - far)))])


def fair_pick(name, t, keep, isb_va, ev):
    """Choose layers WITHOUT looking at eval: lowest EER on validation speakers' own coded copies
    (clean validation EER is 0% almost everywhere, so it cannot choose). Then evaluate once."""
    order = t.sort_values(['val_coded', 'layer']).layer.to_list()
    picks = {f'best layer by val coded (layer {order[0]})': order[:1],
             f'top 5 layers by val coded ({sorted(order[:5])})': order[:5]}
    yb = (ev.KEY == 'bonafide').to_numpy()
    cond = ev.condition.to_numpy()
    rows = []
    for label, layers in picks.items():
        z = lambda i: np.mean([(keep[l][i] - keep[l][0].mean()) / keep[l][0].std() for l in layers], axis=0)
        sv, sk, se = z(0), z(1), z(2)
        pool, pb = np.concatenate([sv, sk]), np.concatenate([isb_va, isb_va])
        for tname, thr in (('clean-val', thr_at_eer(sv[isb_va], sv[~isb_va])),
                           ('recalibrated', thr_at_eer(pool[pb], pool[~pb]))):
            r = {'encoder': name, 'probe': label, 'threshold': tname}
            for c in ('uncoded', 'C07'):
                m = cond == c
                r[f'EER {c}'] = eer(se[m & yb], se[m & ~yb])
                r[f'real rejected {c}'] = 100 * float((se[m & yb] < thr).mean())
                r[f'fakes accepted {c}'] = 100 * float((se[m & ~yb] >= thr).mean())
            rows.append(r)
    return pd.DataFrame(rows)


def plot(t):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, t.encoder.nunique(), figsize=(6 * t.encoder.nunique(), 3.6), squeeze=False)
    for ax, (name, d) in zip(axes[0], t.groupby('encoder', sort=False)):
        ax.plot(d.layer, d.uncoded, color=NAVY, lw=2, label='uncoded')
        ax.plot(d.layer, d.C07, color=SAGE, lw=2, label='same clips, C07')
        ax.set_title(f'{name}: EER of a probe on each layer', loc='left', fontsize=11)
        ax.set_xlabel('layer')
        ax.set_ylabel('EER %')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f'{OUT}/258_layer_probe.pdf')
    fig.savefig(f'{OUT}/258_layer_probe.png', dpi=200)
    plt.show()


def main():
    sub = pd.read_csv(f'{OUT}/train_subset_{TAG}.csv', dtype=str)
    ev = pd.read_csv(f'{OUT}/c07_mitigation_scores_{TAG}.csv', dtype=str)   # same order as eval_trimmed features
    tables, picks = [], []
    for name, d in FEATS.items():
        if all(os.path.exists(f'{d}/{n}.npy') for n in ('train_clean', 'train_coded', 'eval_trimmed')):
            t1, t2 = probe(name, d, sub, ev)
            tables.append(t1)
            picks.append(t2)
        else:
            print(f'\n  {name}: no cached features in {d}; skipped')
    t = pd.concat(tables, ignore_index=True)
    t.to_csv(f'{OUT}/258_layer_probe.csv', index=False)
    print('\n  Summary per encoder:')
    for name, d in t.groupby('encoder', sort=False):
        bu, bc = d.loc[d.uncoded.idxmin()], d.loc[d.C07.idxmin()]
        print(f'    {name}: best uncoded layer {int(bu.layer)} ({bu.uncoded:.2f}%); '
              f'best C07 layer {int(bc.layer)} ({bc.C07:.2f}%, uncoded there {bc.uncoded:.2f}%)')
    pk = pd.concat(picks, ignore_index=True)
    pk.to_csv(f'{OUT}/258_layer_probe_pick.csv', index=False)
    pd.set_option('display.width', 250)
    print('\n  Layers chosen on validation only (our own coded copies), then tested once on eval:')
    print(pk.round(2).to_string(index=False))
    print('  Compare: full layer-weighted head (c07 run, baseline) EER uncoded 2.96, C07 18.76;'
          ' recalibrated: C07 real rejected 19.7, uncoded fakes accepted 35.2')
    plot(t)
    print(f'\n  saved {OUT}/258_layer_probe.csv, .pdf, .png')
    print('\n\nDONE. Paste the output back.')


if __name__ == '__main__':
    main()
