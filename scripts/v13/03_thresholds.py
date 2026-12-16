"""Task 3: calibration to matched prevalence, the tau curve and the need-line quantile-regression coefficients."""
from common import *
from models import Tuned, metrics
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import RepeatedStratifiedKFold

TAUS = np.round(np.arange(0.50, 0.901, 0.05), 2)


def calibration(dev):
    rows = []
    for r in RSPEC:
        for tau in ([TAU_MATCH] if r in ("R0", "R1") else [TAU_HILLS, TAU_MATCH]):
            e0, e1 = label_frame(dev, r, tau=tau, match=False), label_frame(dev, r, tau=tau)
            for c, g in e0.groupby("country"):
                h = e1[e1.country == c]
                rows.append({"threshold": r, "tau": tau, "country": c, "n": len(g), "hc_share_before": g.hc.mean(), "lihc_before": int((g.y4 == 3).sum()),
                             "factor": (h.thr / g.thr.to_numpy().clip(1)).median(), "hc_share_matched": h.hc.mean(), "lihc_matched": int((h.y4 == 3).sum()),
                             "lihc_share_matched": (h.y4 == 3).mean(), "median_threshold_eur": h.thr.median()})
    show(save(pd.DataFrame(rows), "matched_calibration.csv"), "calibration to 20% high cost")


def gap_ci(lo, crit="hardship", B=2000, seed=SEED):
    x = lo.dropna(subset=[crit]); y, h = x[crit].to_numpy(), x.hc.to_numpy(); rng = np.random.default_rng(seed)
    f = lambda i: y[i][h[i] == 1].mean() - y[i][h[i] == 0].mean()
    bs = [f(rng.integers(0, len(y), len(y))) for _ in range(B)]
    return f(np.arange(len(y))), *np.nanpercentile(bs, [2.5, 97.5])


def _cv(r, tau, e, rep, k, tr, te):
    a = e[e.li == 1].reset_index(drop=True); out = []
    for m in ("logit", "catboost"):
        t = Tuned(m, a.iloc[tr], a.hc.to_numpy()[tr], feats(ORDER), SEED + 10 * rep + k, tune=False)
        out.append({"threshold": r, "tau": tau, "model": m, "rep": rep, "fold": k, **metrics(a.hc.to_numpy()[te], t.raw(a.iloc[te]), t.proba(a.iloc[te]), t.cut)})
    return out


def tau_curve(dev):
    L = {(r, t): label_frame(dev, r, tau=float(t), match=False) for r in ("R2", "R3") for t in TAUS}
    jobs = []
    for (r, t), e in L.items():
        a = e[e.li == 1].reset_index(drop=True)
        for i, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(a, a.country + a.hc.astype(str))):
            jobs.append(delayed(_cv)(r, t, e, i // 5, i % 5, tr, te))
    M = pd.DataFrame([x for o in Parallel(n_jobs=N_JOBS)(jobs) for x in o])
    rows = []
    for (r, t), e in L.items():
        lo = e[e.li == 1]; g, a, b = gap_ci(lo)
        row = {"threshold": r, "tau": t, "hc_share": e.hc.mean(), "lihc_share": (e.y4 == 3).mean(), "lihc_n": int((e.y4 == 3).sum()),
               "hc_share_low_income": lo.hc.mean(), "hardship_gap": g, "gap_lo": a, "gap_hi": b}
        for m in ("logit", "catboost"):
            x = M[(M.threshold == r) & (M.tau == t) & (M.model == m)]
            for v in ("ba", "auroc"):
                ci = nb_ttest(x[v], 0.25); row.update({f"{v}_{m}": ci["diff"], f"{v}_{m}_lo": ci["lo"], f"{v}_{m}_hi": ci["hi"]})
        rows.append(row)
    T = save(pd.DataFrame(rows), "tau_curve.csv"); show(T[["threshold", "tau", "hc_share", "lihc_share", "hardship_gap", "gap_lo", "gap_hi", "ba_catboost", "auroc_catboost"]], "tau curve")
    plt = style(); fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.75))
    for r in ("R2", "R3"):
        x = T[T.threshold == r]
        ax[0].plot(x.tau, 100 * x.hc_share, color=COL[r], lw=1.8); ax[0].plot(x.tau, 100 * x.lihc_share, color=COL[r], lw=1.8, ls="--")
        ax[1].plot(x.tau, x.hardship_gap, color=COL[r], lw=1.8); ax[1].fill_between(x.tau, x.gap_lo, x.gap_hi, color=COL[r], alpha=0.15, lw=0)
        ax[2].plot(x.tau, x.ba_catboost, color=COL[r], lw=1.8, label=RNAME[r]); ax[2].fill_between(x.tau, x.ba_catboost_lo, x.ba_catboost_hi, color=COL[r], alpha=0.15, lw=0)
    ax[0].set_title("Share of households (%)"); ax[0].text(0.63, 43, "high cost", fontsize=9); ax[0].text(0.52, 12, "low income\n& high cost", fontsize=9)
    ax[0].set_ylim(0, 62); ax[1].axhline(0, color="#555", lw=0.8); ax[1].set_title("Hardship gap (S8)")
    ax[2].axhline(0.5, color="#555", lw=0.8); ax[2].set_title("Balanced accuracy"); ax[2].set_ylim(0.45, 0.75)
    for a in ax:
        a.set_xlabel("quantile level τ"); a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
        for t in (TAU_HILLS, TAU_MATCH):
            a.axvline(t, color="#999", lw=0.8, ls=":")
    fig.legend(*ax[2].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); save_fig(fig, "fig_tau_curve"); plt.close(fig)


# ---- quantile-regression coefficients ------------------------------------------------------------------------------------------
def design(g, climate):
    x = pd.DataFrame({"const": 1.0, "floor-area band (per band)": g.H3, "household size (per person)": g.household_size, "construction period (per decade band)": g.H2,
                      "insulation types (per type)": g.insulation_count})
    x = x.fillna(x.median())
    t = g.H1.fillna(g.H1.mode().iloc[0])
    for v, nm in ((2, "attached house"), (3, "flat, 2-5 units"), (4, "flat, 6+ units")):
        if (t == v).sum() > 0:
            x[f"{nm} (ref. detached)"] = (t == v).astype(float)
    if climate:
        x["heating degree days (per 100)"], x["cooling degree days (per 100)"] = g.hdd_hs1617 / 100, g.cdd_s2017 / 100
    return x


def qfit(X, y, tau):
    """Unpenalised quantile regression. Columns that are constant in a bootstrap sample keep a coefficient of 0."""
    sd, mu = X[:, 1:].std(0), X[:, 1:].mean(0); sd = np.where(sd > 0, sd, 1)
    m = QuantileRegressor(quantile=tau, alpha=0, solver="highs").fit((X[:, 1:] - mu) / sd, y)
    b = m.coef_ / sd
    return np.r_[m.intercept_ - (b * mu).sum(), b]


def pinball(u, tau):
    return np.sum(u * (tau - (u < 0)))


def _qr(c, g, tau, climate, B=500):
    X = design(g, climate); A, y = X.to_numpy(float), g.cost.to_numpy(float); b = qfit(A, y, tau); rng = np.random.default_rng(SEED)
    bs = np.array([qfit(A[i], y[i], tau) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))])
    r1 = 1 - pinball(y - A @ b, tau) / pinball(y - np.quantile(y, tau), tau)
    return [{"line": "R3" if climate else "R2", "tau": tau, "country": c, "term": t, "coef_eur": b[j], "se_boot": bs[:, j].std(ddof=1), "ci_lo": np.percentile(bs[:, j], 2.5),
             "ci_hi": np.percentile(bs[:, j], 97.5), "n": len(y), "k": A.shape[1], "pseudo_R1": r1, "bootstrap_B": B} for j, t in enumerate(X.columns)]


def coefficients(dev):
    e = eligible(dev, "burden")
    out = Parallel(n_jobs=N_JOBS)(delayed(_qr)(c, g, t, cl) for c, g in e.groupby("country") for t in (TAU_HILLS, TAU_MATCH) for cl in (False, True))
    q = save(pd.DataFrame([x for o in out for x in o]), "qr_coefficients.csv")
    x = q[(q.tau == 0.5) & (q.line == "R3")]; x = x.assign(v=x.coef_eur.round(0).astype(int).astype(str) + " (" + x.se_boot.round(0).astype(int).astype(str) + ")")
    print(x.pivot(index="term", columns="country", values="v").to_string())
    print(q.groupby(["line", "tau", "country"])[["n", "k", "pseudo_R1"]].first().round(3).to_string())


if __name__ == "__main__":
    dev = load_dev(); calibration(dev); coefficients(dev); tau_curve(dev)
