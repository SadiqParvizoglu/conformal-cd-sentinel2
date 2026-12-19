"""Paper figures (grayscale-safe: every method has its own marker and line style).

Reads the CSVs written by the earlier cells from --root (ccd_runs) and writes
fig1_violation.pdf/png, fig2_price.pdf/png, fig3_budget.pdf/png, fig4_maps.pdf/png
into --out. Fig. 4 recomputes thresholds for one OSCD city (needs run_s3.py).
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STY = {  # method -> (color, marker, linestyle)
    "City-CP": ("#257de0", "o", "-"),
    "CRC": ("#f47230", "s", "--"),
    "LTT": ("#00b894", "^", "-."),
    "pixel quantile": ("#f2a600", "D", ":"),
    "best-F1": ("#ee7fac", "v", ":"),
    "fixed 0.5": (INK2, "x", ":"),
    "Local CRC": ("#6a4ce2", "P", "--"),
    "Local LTT": ("#008a17", "X", "-."),
}
LABEL = {"City-CP": "City-CP (ours)", "pixel quantile": "Pixel quantile", "fixed 0.5": "Fixed 0.5"}
ALPHAS = [0.005, 0.01, 0.02]
ALAB = ["0.5%", "1%", "2%"]

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.8, "legend.frameon": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def viol_table(df, group=None):
    df = df.assign(v=df.risk > df.alpha)
    return df.groupby(["method", "alpha"]).agg(v=("v", "mean"), recall=("recall", "mean"),
                                                trivial=("trivial", "mean")).reset_index()


def line(ax, t, m, y="v"):
    s = t[t.method == m].set_index("alpha").reindex(ALPHAS)
    c, mk, ls = STY[m]
    mk_kw = dict(mec=c, mew=1.5) if mk in ("x", "+") else dict(mec="white", mew=0.8)
    ax.plot(range(3), s[y].values, color=c, marker=mk, ls=ls, lw=1.5, ms=6,
            label=LABEL.get(m, m), clip_on=False, zorder=3, **mk_kw)


def style(ax, ylab=None, ymax=1.0):
    ax.set_xticks(range(3), ALAB)
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Target false-positive rate α")
    if ylab:
        ax.set_ylabel(ylab)


def fig1(root, out):
    s1 = pd.concat([pd.read_csv(p) for p in glob.glob(f"{root}/*_s*/calib64/s1.csv")])
    s1 = s1[s1.risk_type == "fpr"]
    base = pd.concat([pd.read_csv(p) for p in glob.glob(f"{root}/*_s*/calib64/s2.csv")])
    base = base[(base.risk_type == "fpr") & base.method.isin(["fixed 0.5", "best-F1", "pixel quantile"])]
    sh = pd.read_csv(f"{root}/s2_shift.csv")
    s2 = pd.concat([base, sh[sh.method.isin(["CRC", "LTT", "City-CP"])]])
    s3 = pd.read_csv(f"{root}/s3_ravaen.csv")
    s3 = s3[s3.scenario.str.startswith("C")]
    panels = [("(a) OSCD, random tiles (S1)", s1, ["fixed 0.5", "best-F1", "pixel quantile", "CRC", "LTT"]),
              ("(b) OSCD, unseen city (S2)", s2, ["fixed 0.5", "best-F1", "pixel quantile", "CRC", "LTT", "City-CP"]),
              ("(c) RaVÆn, unseen event type (S3)", s3, ["fixed 0.5", "best-F1", "pixel quantile", "CRC", "LTT", "City-CP"])]
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
    for ax, (title, d, ms) in zip(axs, panels):
        t = viol_table(d)
        ax.axhline(0.1, color=INK, lw=0.8, ls=(0, (1, 1)), zorder=2)
        for m in ms:
            line(ax, t, m)
        style(ax, "Violation rate" if ax is axs[0] else None)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
    axs[0].text(-0.2, 0.115, "δ = 0.1", ha="left", va="bottom", color=INK, fontsize=7)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.02),
               handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, out, "fig1_violation")


def fig2(root, out):
    sh = pd.read_csv(f"{root}/s2_shift.csv")
    base = pd.concat([pd.read_csv(p) for p in glob.glob(f"{root}/*_s*/calib64/s2.csv")])
    base = base[(base.risk_type == "fpr") & base.method.isin(["fixed 0.5", "best-F1", "pixel quantile"])]
    s2 = pd.concat([base, sh[sh.method.isin(["CRC", "LTT", "City-CP"])]])
    s3 = pd.read_csv(f"{root}/s3_ravaen.csv")
    s3 = s3[s3.scenario.str.startswith("B")]
    ex = pd.read_csv(f"{root}/extra_objfdp_oracle.csv")
    orc = ex[ex.method == "Oracle"].groupby(["part", "alpha"]).recall.mean()
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for ax, (title, d, part) in zip(axs, [("(a) OSCD, unseen city", s2, "oracle S2 OSCD"),
                                          ("(b) RaVÆn, unseen site", s3, "oracle S3-B RaVÆn")]):
        t = viol_table(d[d.alpha == 0.02])
        ax.axvspan(0, 0.1, color="#f2f2f2", zorder=0)
        ax.text(0.05, 0.97, "valid", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=6.5, color=INK2)
        o = orc.get((part, 0.02), np.nan)
        ax.axhline(o, color=INK, lw=0.8, ls="--")
        ax.text(0.99, o, f"oracle recall {o:.2f}", ha="right", va="bottom", fontsize=7, color=INK)
        for m in ["fixed 0.5", "best-F1", "pixel quantile", "CRC", "LTT", "City-CP"]:
            r = t[t.method == m]
            if r.empty:
                continue
            c, mk, _ = STY[m]
            kw = dict(edgecolor="white", lw=0.8) if mk not in ("x", "+") else dict(lw=1.5)
            ax.scatter(r.v, r.recall, s=46, color=c, marker=mk, zorder=3,
                       label=LABEL.get(m, m), clip_on=False, **kw)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, max(1.0, t.recall.max() + 0.05))
        ax.set_xlabel("Violation rate at α = 2%")
        ax.set_ylabel("Recall")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.02),
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, out, "fig2_price")


def fig3(root, out):
    s4 = pd.read_csv(f"{root}/s4_local.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    for ax, a in zip(axs, [0.01, 0.02]):
        d = s4[s4.alpha == a]
        g = d.assign(v=d.risk > d.alpha).groupby(["method", "m"]).agg(recall=("recall", "mean")).reset_index()
        ms = sorted(g.m.unique())
        for m in ["Local CRC", "Local LTT", "City-CP"]:
            s = g[g.method == m].set_index("m").reindex(ms)
            c, mk, ls = STY[m]
            ax.plot(range(len(ms)), s.recall.values, color=c, marker=mk, ls=ls, lw=1.5, ms=6,
                    mec="white", mew=0.8, label=LABEL.get(m, m), clip_on=False)
        ax.set_xticks(range(len(ms)), [str(m) for m in ms])
        ax.set_xlabel("Labelled tiles from the new city (m)")
        ax.set_title(f"({'ab'[[0.01, 0.02].index(a)]}) α = {a:.0%}", fontsize=8, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.text(0.98, 0.97, f"local CRC needs m ≥ {int(np.ceil(1 / a - 1))}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
    axs[0].set_ylabel("Recall")
    top = s4.groupby(["alpha", "method", "m"]).recall.mean().max()
    axs[0].set_ylim(0, max(top * 1.35, 0.05))
    axs[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig3_budget")


def fig4(root, out, run="fcef_s42", city=None, alpha=0.02):
    import run_s3 as R
    grid = R.make_grid()
    cur = R.load(f"{root}/{run}/preds", 64, grid)
    cities = sorted(set(cur["grp"]))
    city = city or cities[len(cities) // 2]
    cal = R.sub(cur, cur["grp"] != city)
    ks = {"Fixed 0.5": int(np.searchsorted(grid, 0.5)), "CRC": R.crc(cal["fpr"], alpha),
          "City-CP (ours)": R.city_cp(cal["fpr"], cal["grp"], alpha, R.DELTA)}
    d = np.load(f"{root}/{run}/preds/{city}.npz")
    S, Y = d["scores"].astype(np.float32), d["labels"].astype(bool)
    fig, axs = plt.subplots(1, 4, figsize=(6.8, 2.2))
    axs[0].imshow(S, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    axs[0].set_title("(a) Change score", fontsize=8, color=INK, loc="left")
    cols = {"TP": (0.10, 0.10, 0.10), "FP": (0.957, 0.447, 0.188), "FN": (0.62, 0.78, 0.97)}
    for ax, (name, k), lab in zip(axs[1:], ks.items(), "bcd"):
        P = S >= grid[k]
        img = np.ones(S.shape + (3,))
        img[P & Y] = cols["TP"]
        img[P & ~Y] = cols["FP"]
        img[~P & Y] = cols["FN"]
        fpr = (P & ~Y).sum() / max((~Y).sum(), 1)
        rec = (P & Y).sum() / max(Y.sum(), 1)
        ax.imshow(img, interpolation="nearest")
        ax.set_title(f"({lab}) {name}", fontsize=8, color=INK, loc="left")
        ax.set_xlabel(f"FPR {fpr:.3f}  recall {rec:.2f}", fontsize=7, color=INK)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=cols[k]) for k in cols], ["True positive", "False positive", "Missed change"],
               loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.62, -0.02))
    fig.suptitle(f"{city}, {run.split('_')[0].upper()}, target FPR α = {alpha:.0%}", fontsize=8, color=INK2,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    save(fig, out, "fig4_maps")
    return city


def save(fig, out, name):
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("yazıldı:", name, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--city", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in (fig1, fig2, fig3):
        try:
            f(a.root, a.out)
        except Exception as e:  # keep going so one missing CSV does not block the rest
            print(f"XƏTA {f.__name__}: {e}", flush=True)
    try:
        print("fig4 şəhər:", fig4(a.root, a.out, city=a.city))
    except Exception as e:
        print(f"XƏTA fig4: {e}", flush=True)


if __name__ == "__main__":
    main()
