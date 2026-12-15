"""Build every figure and the extra bootstrap tables used in the final report.

Reads only files in ../results and writes:
  figures/fig_codec_deltas.pdf      paired per-utterance score change by class
  figures/fig_diagnostic_map.pdf    EER vs worst-class error at the dev threshold
  figures/fig_layers.pdf            per-layer probe EER (dev and C07)
  ../results/258_paper_bootstrap.csv  paired EER differences with speaker bootstraps
  numbers.tex                       LaTeX macros for numbers quoted in the text

Run from the paper/ folder:  python make_assets.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "../results"
os.makedirs("figures", exist_ok=True)

# Palette: reference categorical slots (blue, orange, aqua) plus text inks.
XLSR, AASIST, WAVLM = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def eer(bona, spoof):
    """Same rule as eval/encoder_compare.py: threshold where FRR and FAR are closest."""
    cand = np.unique(np.concatenate([bona, spoof]))
    b, s = np.sort(bona), np.sort(spoof)
    frr = np.searchsorted(b, cand, side="left") / b.size
    far = 1 - np.searchsorted(s, cand, side="left") / s.size
    i = int(np.argmin(np.abs(frr - far)))
    return 100 * float((frr[i] + far[i]) / 2)


def paired_delta(df, col_a, col_b, unit, draws=1000, seed=258):
    """EER(col_a) - EER(col_b) on the same files, bootstrap over `unit` groups."""
    rng = np.random.default_rng(seed)
    isb = (df.KEY == "bonafide").to_numpy()
    a, b = df[col_a].to_numpy(), df[col_b].to_numpy()
    point = eer(a[isb], a[~isb]) - eer(b[isb], b[~isb])
    groups = [np.asarray(ix) for ix in df.reset_index(drop=True).groupby(unit).indices.values()]
    diffs = []
    for _ in range(draws):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        pb, ps = pick[isb[pick]], pick[~isb[pick]]
        diffs.append(eer(a[pb], a[ps]) - eer(b[pb], b[ps]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, lo, hi, len(groups)


# ---------------------------------------------------------------- bootstraps
rows = []
enc = pd.read_csv(f"{R}/258_encoder_compare_scores.csv")
for label, mask, unit in [
    ("eval uncoded", (enc.test_set == "eval_trimmed") & (enc.condition == "uncoded"), "speaker"),
    ("eval C07", (enc.test_set == "eval_trimmed") & (enc.condition == "C07"), "speaker"),
    ("DFADD", enc.test_set == "dfadd", "filename"),       # only 2 speakers: utterance bootstrap
    ("F5-TTS", enc.test_set == "f5", "speaker"),
]:
    d = enc[mask].reset_index(drop=True)
    p, lo, hi, n = paired_delta(d, "WavLM | clean only", "XLS-R | clean only", unit)
    rows.append(dict(comparison="WavLM minus XLS-R (clean-only heads)", test=label,
                     delta_pts=p, lo=lo, hi=hi, unit=unit, n_units=n))

mit = pd.read_csv(f"{R}/258_c07_mitigation_scores.csv")
for cond in ("uncoded", "C07"):
    d = mit[mit.condition == cond].reset_index(drop=True)
    for head in ("aug MP3 only", "aug Encodec only", "aug MP3+Encodec"):
        p, lo, hi, n = paired_delta(d, head, "baseline (clean only)", "SPEAKER_ID")
        rows.append(dict(comparison=f"{head} minus baseline", test=f"eval {cond}",
                         delta_pts=p, lo=lo, hi=hi, unit="speaker", n_units=n))
boot = pd.DataFrame(rows).round(2)
boot.to_csv(f"{R}/258_paper_bootstrap.csv", index=False)
print(boot.to_string(index=False))

# ---------------------------------------------------------------- Fig: codec deltas
cd = pd.read_csv(f"{R}/258_codec_deltas.csv")


def ci(s):
    lo, hi = s.strip("[]").split(",")
    return float(lo), float(hi)


fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharex=True)
for ax, det in zip(axes, ["AASIST", "XLS-R"]):
    g = cd[cd.detector == det].reset_index(drop=True)
    x = np.arange(len(g))
    w = 0.38
    for off, col, cicol, face, lab in [(-w / 2, "bona_delta", "bona_ci", INK, "real speech"),
                                       (w / 2, "spoof_delta", "spoof_ci", "#bdbdbd", "fakes")]:
        lo, hi = zip(*g[cicol].map(ci))
        y = g[col].to_numpy()
        ax.bar(x + off, y, w * 0.92, color=face, edgecolor="white", linewidth=0.6, label=lab, zorder=3)
        ax.errorbar(x + off, y, yerr=[y - np.array(lo), np.array(hi) - y], fmt="none",
                    ecolor=INK2, elinewidth=0.6, capsize=0, zorder=4)
    ax.axhline(0, color=INK2, lw=0.6, zorder=2)
    ax.set_xticks(x, g.codec, rotation=0)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_title(det, loc="left", color=INK, fontweight="bold")
    ax.set_ylabel("mean score change\n(coded $-$ own original)")
    for c in ("C04", "C07"):
        i = int(np.where(g.codec == c)[0][0])
        ax.axvspan(i - 0.5, i + 0.5, color="#f2f2f2", zorder=1)
axes[1].legend(frameon=False, loc="lower left")
fig.tight_layout(w_pad=2)
fig.savefig("figures/fig_codec_deltas.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig: diagnostic map
both = pd.read_csv(f"{R}/258_results_both_detectors.csv")
ft = pd.read_csv(f"{R}/258_fixed_threshold.csv")
fresh = pd.read_csv(f"{R}/258_fresh_tts_results.csv")
dfx = pd.read_csv(f"{R}/258_xlsr_dfadd_metrics.tsv", sep="\t")
dfa = pd.read_csv(f"{R}/258_dfadd_table.csv")
fix = pd.read_csv(f"{R}/258_fix_fixed_threshold.csv")


def eer_of(det, sl):
    return float(both[(both.detector == det) & (both.slice == sl)]["EER_%"].iloc[0])


def rate(det, sl, cls):
    return float(ft[(ft.detector == det) & (ft.slice == sl) & (ft["class"] == cls)]["rate_%"].iloc[0])


pts = []
for det in ("AASIST", "XLS-R"):
    frr_unc = rate(det, "uncoded", "bona fide")
    pts.append((det, "uncoded", eer_of(det, "ALL attacks, uncoded"),
                max(frr_unc, rate(det, "ALL attacks, uncoded", "spoof"))))
    for c in ("C04", "C07", "C08", "C10"):
        pts.append((det, c, eer_of(det, f"codec {c}"),
                    max(rate(det, f"codec {c}", "bona fide"), rate(det, f"codec {c}", "spoof"))))
    for a, sl in (("A18", "Malafide A18 (from A17)"), ("A30", "Malafide A30 (from A17)"),
                  ("A19", "legacy unit selection (A19)")):
        pts.append((det, a, eer_of(det, sl), max(frr_unc, rate(det, f"attack {a}", "spoof"))))
    f = fresh[fresh.detector == det].set_index("metric")["value"]
    pts.append((det, "F5-TTS", f["EER %"], max(f["genuine rejected %"], f["fakes accepted %"])))
pts.append(("AASIST", "DFADD", float(dfa[dfa.slice == "DFADD pooled (5 generators)"]["EER_%"].iloc[0]),
            max(rate("AASIST", "DFADD bona fide (VCTK)", "bona fide"),
                rate("AASIST", "DFADD pooled (5 generators)", "spoof"))))
xd = fix[fix.slice.str.startswith("DFADD") & (fix.method == "XLS-R")].set_index("slice")["rate"]
pts.append(("XLS-R", "DFADD", float(dfx[dfx.slice == "pooled"]["raw_EER_pct"].iloc[0]),
            max(xd["DFADD: real rejected"], xd["DFADD: fakes accepted"])))
pm = pd.DataFrame(pts, columns=["detector", "condition", "eer", "worst"])
pm.round(2).to_csv(f"{R}/258_paper_diagnostic_map.csv", index=False)

fig, ax = plt.subplots(figsize=(3.4, 2.75))
ax.plot([0, 100], [0, 100], color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
ax.text(84, 70, "error = EER", color=INK2, fontsize=6, ha="left")
ax.add_patch(plt.Rectangle((0, 40), 12, 60, color="#eaf2fc", zorder=0, lw=0))
ax.text(1, 101, "threshold problem:\nranking intact, recalibrate", color=INK, fontsize=6, va="bottom")
ax.text(99, 3, "ranking problem $\\rightarrow$\nchange features", color=INK, fontsize=6, ha="right")
lab_off = {("XLS-R", "DFADD"): (2.5, -1.5), ("XLS-R", "F5-TTS"): (2.5, -1.5), ("XLS-R", "C07"): (2.2, -1),
           ("XLS-R", "C04"): (2.2, -3), ("XLS-R", "C10"): (2.5, 0), ("XLS-R", "uncoded"): (3, 0),
           ("AASIST", "A18"): (2.5, -1.5), ("AASIST", "A19"): (2.5, -1.5), ("AASIST", "C10"): (2.5, -1),
           ("AASIST", "F5-TTS"): (2.5, -1), ("AASIST", "uncoded"): (2.5, -1), ("AASIST", "DFADD"): (-1, -7),
           ("AASIST", "C07"): (2.5, -1.5)}
names = {("XLS-R", "uncoded"): "uncoded, A18"}
skip = {("XLS-R", "A19"), ("XLS-R", "A18"), ("XLS-R", "C08"), ("XLS-R", "A30"),
        ("AASIST", "C04"), ("AASIST", "C08"), ("AASIST", "A30")}
for det, col, mk in (("AASIST", AASIST, "s"), ("XLS-R", XLSR, "o")):
    g = pm[pm.detector == det]
    ax.scatter(g.eer, g.worst, s=22, marker=mk, color=col, edgecolor="white", linewidth=0.8,
               zorder=3, label=det)
    for _, r in g.iterrows():
        if (det, r.condition) in skip:
            continue
        dx, dy = lab_off.get((det, r.condition), (2, 2))
        ax.text(r.eer + dx, r.worst + dy, names.get((det, r.condition), r.condition), fontsize=5.8, color=INK, zorder=4)
ax.set_xlim(0, 100)
ax.set_ylim(0, 112)
ax.set_xlabel("EER (%), threshold-free: does the ranking survive?")
ax.set_ylabel("worse class error at dev threshold (%)")
ax.grid(color=GRID, lw=0.5, zorder=0)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.14))
fig.tight_layout()
fig.savefig("figures/fig_diagnostic_map.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig: layers
dev = pd.read_csv(f"{R}/258_layer_dev_curve.csv")
lp = pd.read_csv(f"{R}/258_layer_probe.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for enc_name, col, pick in (("XLS-R", XLSR, 12), ("WavLM", WAVLM, 14)):
    d = dev[dev.encoder == enc_name]
    p = lp[lp.encoder == enc_name]
    ax.plot(d.layer, d["dev EER"], color=col, lw=1.6, label=f"{enc_name}, dev (A09-A16)")
    ax.plot(p.layer, p["C07"], color=col, lw=1.6, ls=(0, (4, 2)), label=f"{enc_name}, eval C07")
    y = float(d[d.layer == pick]["dev EER"].iloc[0])
    yc = float(p[p.layer == pick]["C07"].iloc[0])
    ax.scatter([pick, pick], [y, yc], s=18, color=col, edgecolor="white", zorder=4)
    ax.annotate(f"layer {pick}", (pick, yc), xytext=((pick - 3.5, yc + 13) if enc_name == "XLS-R" else (pick + 1.2, yc + 6)),
                fontsize=6, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
ax.set_xlabel("encoder layer (0 = CNN output)")
ax.set_ylabel("EER (%) of a linear probe")
ax.set_ylim(0, 52)
ax.set_xlim(0, 24)
ax.grid(color=GRID, lw=0.5)
ax.legend(frameon=False, ncol=1, loc="upper right", fontsize=6)
fig.tight_layout()
fig.savefig("figures/fig_layers.pdf")
plt.close(fig)

# ---------------------------------------------------------------- numbers.tex
b = boot.set_index(["comparison", "test"])


def fmt_ci(key):
    r = b.loc[key]
    m = lambda v: f"${v:+.2f}$".replace("+", "{+}").replace("-", "-")
    return f"{m(r.delta_pts)} [{m(r.lo)}, {m(r.hi)}]"


with open("numbers.tex", "w") as fh:
    w = "WavLM minus XLS-R (clean-only heads)"
    for k, t in (("WavUnc", "eval uncoded"), ("WavCsev", "eval C07"), ("WavDfadd", "DFADD"), ("WavFfive", "F5-TTS")):
        fh.write(f"\\newcommand{{\\{k}}}{{{fmt_ci((w, t))}}}\n")
    for k, h, t in (("AugBothC", "aug MP3+Encodec minus baseline", "eval C07"),
                    ("AugBothU", "aug MP3+Encodec minus baseline", "eval uncoded"),
                    ("AugEncC", "aug Encodec only minus baseline", "eval C07"),
                    ("AugEncU", "aug Encodec only minus baseline", "eval uncoded"),
                    ("AugMpC", "aug MP3 only minus baseline", "eval C07"),
                    ("AugMpU", "aug MP3 only minus baseline", "eval uncoded")):
        fh.write(f"\\newcommand{{\\{k}}}{{{fmt_ci((h, t))}}}\n")
print("wrote figures/*.pdf, numbers.tex")
