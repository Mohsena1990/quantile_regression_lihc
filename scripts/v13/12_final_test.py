"""Task 12, step 2: SECOND LOOK (an earlier design was scored on the same households on 2026-09-20) -- one evaluation on the locked 20% partition. Every quantity (thresholds, factors, income conversion, models, Platt
scaling, cut-offs) is estimated on development households. Refuses to run unless config/final_selection_v13.json is frozen, unchanged,
authorised and not yet used.   --dry-run: the same code with train -> validation; the locked partition is not read."""
from common import *
from models import *
import hashlib, json, pickle
from datetime import datetime, timezone
from importlib import import_module
from lib.identification.lines import NEED_CLIM, NEED_NOCLIM, expenditure_threshold, quantile_line
B8 = import_module("08_benchmarks"); LINES = [*RSPEC, "R2_50", "R3_50"]; F = ROOT / "config/final_selection_v13.json"; DRY = "--dry-run" in sys.argv


def load_test():
    import lib.identification.data as D
    from data.enable import HOUSEHOLD_SHEET
    keep = D.DEV_PARTITIONS; D.DEV_PARTITIONS = ("test",)
    try: d = D.load_development_frame()
    finally: D.DEV_PARTITIONS = keep
    ex = pd.read_excel(RAW, sheet_name=HOUSEHOLD_SHEET, usecols=["UID"] + EXTRA_ITEMS); return prepare_frame(fix_composition(d.drop(columns=[c for c in EXTRA_ITEMS if c in d]).merge(ex, on="UID", how="left", validate="one_to_one")))


def label_new(fit, new, r):
    """Thresholds learned on `fit`, applied to `new`. R2_50 / R3_50 = need line at tau 0.50 (Hills), not rescaled."""
    hills, r = r.endswith("_50"), r[:2]; tau = TAU_HILLS if hills else TAU_MATCH
    a, b = eligible(fit, "burden").reset_index(drop=True), eligible(new, "burden").reset_index(drop=True); t = expenditure_threshold(a, RSPEC[r], tau); ta, k = (t, {c: 1.0 for c in COUNTRIES}) if hills else matched(a, t); a["hc"], out = (a.cost > ta).astype(int), np.full(len(b), np.nan)
    inc = a.groupby(["country", "income_bracket"]).income_eur_total.first(); key = pd.MultiIndex.from_frame(b[["country", "income_bracket"]]); tot = pd.Series(inc.reindex(key).to_numpy()).fillna(b.income_eur_total).to_numpy()
    for c, g in a.groupby("country"):
        m = (b.country == c).to_numpy()
        if r == "R0": v = np.full(m.sum(), g.cost.quantile(TAU_MATCH))
        elif r == "R1": v = (g.cost / g.income_eur_total).quantile(TAU_MATCH) * tot[m]
        else: v = quantile_line(g, b[m], NEED_CLIM if r == "R3" else NEED_NOCLIM, tau)
        out[m] = np.maximum(v, 1.0) * k[c]
    b["hc"] = (b.cost > out).astype(int); f = lambda x: x[x.income_bracket <= 3].reset_index(drop=True); return f(a), f(b)


def main():
    z = json.loads(F.read_text())
    if not DRY:
        bad = [p for p, h in z["sha256"].items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h]
        if bad: raise SystemExit(f"files changed since the freeze: {bad}")
        if not z["test_unlock_authorized"] or not z["authorized_by"]: raise SystemExit("not authorised: set test_unlock_authorized and authorized_by in config/final_selection_v13.json")
        if z["test_accessed_at"]: raise SystemExit(f"already scored on {z['test_accessed_at']}; a second run is refused")
        z["test_accessed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds"); F.write_text(json.dumps(z, indent=1) + "\n")
    dev = load_dev(); fit, new = (dev[dev.partition == "train"], dev[dev.partition == "validation"]) if DRY else (dev, load_test()); rows = []; cv = pd.read_csv(OUT / "main_metrics.csv"); bm = pd.read_csv(OUT / "benchmarks.csv")
    for r in LINES:
        a, b = label_new(fit, new, r); y = b.hc.to_numpy(); rng = np.random.default_rng(SEED); pos = [np.where(b.country == c)[0] for c in COUNTRIES]; bi = [np.concatenate([p[rng.integers(0, len(p), len(p))] for p in pos if len(p)]) for _ in range(2000)]; S = {}
        for q in (q for q in z["design"]["models"] if q["threshold"] == r):
            oof = np.zeros(len(a)); s = (a.country + a.hc.astype(str)).to_numpy(); s = np.where(pd.Series(s).map(pd.Series(s).value_counts()) < 3, "rare", s); new_m = lambda: Model(q["model"], q["config"], q["trees"], SEED)
            for u, v in StratifiedKFold(3, shuffle=True, random_state=SEED).split(a, s): oof[v] = new_m().fit(a.iloc[u], a.hc.to_numpy()[u], feats(ORDER)).score(a.iloc[v])
            pl = LogisticRegression(C=1e6).fit(oof.reshape(-1, 1), a.hc); raw = new_m().fit(a, a.hc, feats(ORDER)).score(b); S[q["model"]] = (raw, pl.predict_proba(raw.reshape(-1, 1))[:, 1])
        S["income"] = (-b.income_bracket.to_numpy(), None); S["scheme rule"] = ((100 * (b.pensioner_hh + b.children_hh + b.single_parent) - b.income_bracket).to_numpy(), None); S["tree (depth 3)"] = (B8.tree().fit(B8.simple_x(a), a.hc).predict_proba(B8.simple_x(b))[:, 1], None)
        S["points"] = (B8.simple_x(b).to_numpy() @ B8.points(B8.simple_x(a), a.hc), None); w_ = lambda t: t.assign(fuel_c=t.primary_heating_fuel.map(B8.FUEL).fillna("other") + "_" + t.country, bracket_c=t.income_bracket.astype(int).astype(str)); aa, bb = w_(a), w_(b)
        for n, fs in (("income+type*", ["country", "bracket_c", "pensioner_hh", "children_hh", "single_parent"]), ("income+fuel*", ["country", "bracket_c", "fuel_c"])): S[n] = (Model("logit", dict(C=0.3), 0, SEED).fit(aa, aa.hc.to_numpy(), fs).score(bb), None)
        for m, (raw, pr) in S.items():
            sel = select_by_country(raw, b.country, .2); au = [roc_auc_score(y[i], raw[i]) for i in bi if 0 < y[i].sum() < len(i)]; rc = [(sel[i] * y[i]).sum() / y[i].sum() for i in bi if y[i].sum()]; bud = budget_metrics(y, sel)
            row = {"threshold": r, "model": m, "n_test_low_income": len(b), "positives": int(y.sum()), "auroc": roc_auc_score(y, raw), "auroc_lo": np.percentile(au, 2.5), "auroc_hi": np.percentile(au, 97.5), "recall_20": bud["recall"], "recall_20_lo": np.percentile(rc, 2.5), "recall_20_hi": np.percentile(rc, 97.5), "precision_20": bud["precision"]}
            if pr is not None:
                w = metrics(y, raw, pr, a.hc.mean()); g = cv[(cv.target == "A") & (cv.line == r) & (cv.set == "ALL") & (cv.model == m) & (cv.country == ALL)].iloc[0]; row.update({k: w[k] for k in ("pr_auc", "prevalence", "ba", "brier")}); row.update({f"cv_{k}": g[k] for k in ("auroc", "auroc_lo", "auroc_hi", "pr_auc", "ba", "brier", "recall_20", "precision_20")})
            else:
                g = bm[(bm.line == r) & (bm.strategy == m) & (bm.budget == .2) & (bm.country == ALL)]; row.update({"cv_recall_20": g.recall.iloc[0], "cv_precision_20": g.precision.iloc[0]} if len(g) else {})
            if m != "catboost":                                                                        # paired: full CatBoost model minus this one, same bootstrap draws
                f = S["catboost"][0]; fs_ = select_by_country(f, b.country, .2); da = [roc_auc_score(y[i], f[i]) - roc_auc_score(y[i], raw[i]) for i in bi if 0 < y[i].sum() < len(i)]; dr = [((fs_[i] - sel[i]) * y[i]).sum() / y[i].sum() for i in bi if y[i].sum()]
                row.update({"catboost_minus_this_auroc": roc_auc_score(y, f) - row["auroc"], "d_auroc_lo": np.percentile(da, 2.5), "d_auroc_hi": np.percentile(da, 97.5), "catboost_minus_this_recall": ((fs_ - sel) * y).sum() / y.sum(), "d_recall_lo": np.percentile(dr, 2.5), "d_recall_hi": np.percentile(dr, 97.5)})
            rows.append(row)
    T = pd.DataFrame(rows); T["evaluation"] = "DRY RUN train -> validation" if DRY else "SECOND LOOK: locked 20% partition, first scored 2026-09-20 with an earlier design"; show(T.drop(columns="evaluation"), "final evaluation" + (" (DRY RUN)" if DRY else ""))
    T.to_csv(CACHE / "final_test_dry_run.csv" if DRY else OUT / "final_test.csv", index=False)


if __name__ == "__main__":
    main()
