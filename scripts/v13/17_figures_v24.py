"""Figures 2-5 of the manuscript (v24), drawn at print width (7.0 in) from outputs/v13 tables and the cached labels."""
import pickle
from importlib import import_module
from common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
M5 = import_module("05_main_prediction")
F = OUT / "figures_v24"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 8.8, "savefig.bbox": "tight", "savefig.dpi": 600, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.8})
W = 7.0; LINES = ["R0", "R1", "R2", "R3"]; LN = {"R0": "R0 fixed\nspending", "R1": "R1 energy\nburden", "R2": "R2 need\nline", "R3": "R3 need line\n+ climate"}
HL = "#d9480f"; BLUE = "#2a78d6"; GREY = "#9a9890"


def clean(ax, grid="x"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if grid: ax.grid(axis=grid, color="#e4e3df", lw=0.6); ax.set_axisbelow(True)


def save(fig, name): fig.savefig(F / f"{name}.pdf"); fig.savefig(F / f"{name}.png", dpi=170); plt.close(fig); print(name)


def fig_overlap():
    L = pickle.load(open(CACHE / "labels.pkl", "rb"))
    m = M5.target_frame(L, "R0", "A")[["UID", "country"]]
    for r in LINES: m = m.merge(M5.target_frame(L, r, "A")[["UID", "hc"]].rename(columns={"hc": r}), on="UID")
    m["k"] = m[LINES].sum(axis=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1.55, 1]})
    cols = ["#ece9e2", "#c9dbf2", "#8fb6e8", "#4f8fdd", "#1d5fb0"]; order = COUNTRIES + [ALL]
    for i, c in enumerate(order):
        g = m if c == ALL else m[m.country == c]; left = 0
        for k in range(5):
            v = (g.k == k).mean(); a.barh(i, v, left=left, color=cols[k], edgecolor="white", lw=0.6, label=f"{k}" if i == 0 else None)
            if v > 0.06 and k > 0: a.text(left + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=7.8, color="white" if k >= 3 else "#1a1a1a")
            left += v
    a.set_yticks(range(len(order))); a.set_yticklabels(order); a.invert_yaxis(); a.set_xlim(0, 1); a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    a.set_xlabel("Share of low-income households"); a.set_title("(a) Number of thresholds that flag a household", loc="left", fontweight="bold")
    a.legend(title="flagged by", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), handlelength=1.2, columnspacing=0.9); clean(a)
    J = np.array([[((m[p] == 1) & (m[q] == 1)).sum() / max(((m[p] == 1) | (m[q] == 1)).sum(), 1) for q in LINES] for p in LINES])
    im = b.imshow(J, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): b.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center", fontsize=8.6, color="white" if J[i, j] > 0.6 else "#1a1a1a")
    b.set_xticks(range(4)); b.set_xticklabels(LINES); b.set_yticks(range(4)); b.set_yticklabels(LINES); b.tick_params(length=0)
    for s in b.spines.values(): s.set_visible(False)
    b.set_title("(b) Overlap of the high-cost groups\n(Jaccard index)", loc="left", fontweight="bold")
    fig.subplots_adjust(wspace=0.55); save(fig, "fig2_overlap")
    return m


def fig_blocks():
    b = pd.read_csv(OUT / "block_tests.csv"); b = b[(b.target == "A") & (b.family == "added to income") & (b.metric == "auroc") & (b.model == "catboost") & b.line.isin(LINES)]
    mech = pd.read_csv(OUT / "mechanical_checks.csv"); mech = set(zip(mech.threshold, mech.block))
    blocks = ["Household", "Dwelling", "Heating system & fuel", "Region", "Climate"]; lab = ["Household", "Dwelling", "Heating\nsystem & fuel", "Region", "Climate"]
    D = b.pivot(index="block", columns="line", values="diff").reindex(index=blocks, columns=LINES); P = b.pivot(index="block", columns="line", values="p_holm").reindex(index=blocks, columns=LINES)
    lr = pd.read_csv(OUT / "leave_region_out_tests.csv"); lr = lr[(lr.model == "catboost") & lr.line.isin(LINES)]
    fig, (a, c) = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    im = a.imshow(D.to_numpy(), cmap="Blues", vmin=0, vmax=0.2, aspect="auto")
    for i, bl in enumerate(blocks):
        for j, r in enumerate(LINES):
            v, p = D.iloc[i, j], P.iloc[i, j]; built = (r, bl.split(" ")[0]) in mech or (r, bl) in mech
            a.text(j, i, f"{v:+.2f}{'*' if p < .05 else ''}", ha="center", va="center", fontsize=8.6, color="white" if v > 0.12 else "#1a1a1a", fontweight="bold" if p < .05 else "normal")
            if built: a.add_patch(Rectangle((j - .47, i - .45), .94, .9, fill=False, ec=GREY, lw=1.4, ls=(0, (2, 1.5))))
    a.set_xticks(range(4)); a.set_xticklabels(LINES); a.set_yticks(range(len(blocks))); a.set_yticklabels(lab); a.tick_params(length=0)
    for s in a.spines.values(): s.set_visible(False)
    a.set_title("(a) AUROC gain over income alone", loc="left", fontweight="bold")
    comps = {"region dummies + area type - no region, no climate": "Region identity", "real climate - no region, no climate": "Climate"}
    y0 = 0
    for k, (cmp, name) in enumerate(comps.items()):
        for j, sch in enumerate(["random folds", "unseen regions"]):
            g = lr[(lr.comparison == cmp) & (lr.scheme == sch)].set_index("line").reindex(LINES)
            ys = np.arange(4) + (k * 4.6) + (0.18 if j else -0.18)
            c.errorbar(g["diff"], ys, xerr=[g["diff"] - g.lo, g.hi - g["diff"]], fmt="o" if j else "s", color=HL if j else BLUE, ms=4, lw=1, capsize=0,
                       label=("regions seen in training" if not j else "regions not seen in training") if k == 0 else None)
    c.axvline(0, color="#0b0b0b", lw=0.7); c.set_yticks(list(np.arange(4)) + list(np.arange(4) + 4.6)); c.set_yticklabels(LINES + LINES)
    c.text(0.02, -0.75, "Region identity", ha="left", va="center", fontsize=8.6, transform=c.get_yaxis_transform(), fontweight="bold")
    c.text(0.02, 3.85, "Climate", ha="left", va="center", fontsize=8.6, transform=c.get_yaxis_transform(), fontweight="bold")
    c.set_ylim(7.9, -1.3); c.set_xlabel("AUROC gain (95% CI, region-clustered)"); clean(c)
    c.set_title("(b) Does location information travel?", loc="left", fontweight="bold"); c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.subplots_adjust(wspace=0.45); save(fig, "fig3_blocks")


def fig_targeting():
    bm = pd.read_csv(OUT / "benchmarks.csv"); pr = pd.read_csv(OUT / "policy_rules.csv")
    bm = bm[(bm.country == ALL) & (bm.budget.round(2) == 0.2) & bm.line.isin(LINES)]; pr = pr[(pr.country == ALL) & (pr.budget.round(2) == 0.2) & pr.line.isin(LINES)]
    S = [("income", "Income only", bm), ("scheme rule", "Income + household type", bm), ("Current support schemes", "National rules: current schemes", pr),
         ("Statutory definitions and plans", "National rules: statutory definitions and plans", pr), ("income+fuel*", "Income + heating fuel (fitted)", bm),
         ("full model", "All six blocks (CatBoost)", bm)]
    fig, axs = plt.subplots(1, 4, figsize=(W, 3.1), sharey=True)
    for ax, r in zip(axs, LINES):
        for i, (k, name, d) in enumerate(S):
            g = d[(d.line == r) & (d.strategy == k)].iloc[0]
            col = BLUE if k == "full model" else (HL if "National" in name else "#3d3c39")
            ax.errorbar(g.lift, i, xerr=[[g.lift - g.lift_lo], [g.lift_hi - g.lift]], fmt="o", color=col, ms=5, lw=1.2, capsize=0)
        ax.axvline(1, color=GREY, lw=0.9, ls=":"); ax.set_title(LN[r].replace("\n", " "), fontsize=9.2); clean(ax); ax.set_xlim(0.4, 2.9)
    axs[0].set_yticks(range(len(S))); axs[0].set_yticklabels([s[1] for s in S]); axs[0].invert_yaxis()
    fig.text(0.6, -0.04, "Lift over a lottery when helping 20% of low-income households (1 = lottery; 95% CI)", ha="center", fontsize=9)
    fig.subplots_adjust(wspace=0.12); save(fig, "fig4_targeting")


def fig_rdm():
    d = pd.read_csv(OUT / "rdm_scenarios.csv")
    names = {"all blocks (logit, retrained)": "All six blocks (logistic)", "full model CatBoost (fixed)": "All six blocks (CatBoost, fixed)",
             "income + fuel (logit, retrained)": "Income + heating fuel", "random": "Lottery", "income + type (logit, retrained)": "Income + household type (fitted)",
             "scheme rule (income + type)": "Income + household type", "income only": "Income only", "tree, depth 3 (fixed)": "Decision tree (depth 3)",
             "Statutory definitions and plans": "National rules: statutory/plans", "Current support schemes": "National rules: current schemes"}
    order = d.groupby("strategy").regret.median().sort_values().index
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.2), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
    for i, k in enumerate(order):
        x = 100 * d[d.strategy == k].regret; q = np.percentile(x, [10, 25, 50, 75, 90])
        col = HL if "National" in names[k] else (BLUE if "blocks" in names[k] else "#3d3c39")
        a.plot([q[0], q[4]], [i, i], color=col, lw=1); a.add_patch(Rectangle((q[1], i - .3), q[3] - q[1], .6, fc="white", ec=col, lw=1.2)); a.plot([q[2]] * 2, [i - .3, i + .3], color=col, lw=2.2)
        l = d[d.strategy == k].lift; b.plot(np.median(l), i, "o", color=col, ms=5); b.plot([np.percentile(l, 10), np.percentile(l, 90)], [i, i], color=col, lw=1)
        b.text(2.75, i, f"{(l > 1).mean():.0%}", va="center", ha="right", fontsize=8.4, color=col)
    a.set_yticks(range(len(order))); a.set_yticklabels([names[k] for k in order]); a.invert_yaxis(); a.set_xlabel("Regret (percentage points of energy-poor households)"); clean(a)
    a.set_title("(a) Regret across 2,000 futures", loc="left", fontweight="bold"); b.axvline(1, color=GREY, ls=":", lw=0.9); b.set_xlim(0.4, 2.8)
    b.set_xlabel("Lift over a lottery"); b.set_title("(b) Lift; share of futures\nbeating a lottery", loc="left", fontweight="bold"); clean(b)
    fig.subplots_adjust(wspace=0.08); save(fig, "fig5_rdm")


if __name__ == "__main__":
    fig_overlap(); fig_blocks(); fig_targeting(); fig_rdm()
