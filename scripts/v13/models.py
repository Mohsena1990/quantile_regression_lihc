"""Binary classifiers for the v13 targets, with nested tuning, early stopping and Platt recalibration inside the training data.

Grids (inner 3-fold CV on the outer training part; the configuration with the lowest inner log loss is kept):
  logit      C in {0.03, 0.1, 0.3, 1}
  catboost   depth {2, 4} x l2_leaf_reg {10, 40};   learning rate 0.05, at most 500 trees, stopped after 40 rounds without improvement
  xgboost    max_depth {2, 3} x (min_child_weight, reg_lambda) {(10, 10), (30, 30)};   same learning rate and stopping rule,
             row sampling 0.8, column sampling 0.6
Trees after tuning = mean best iteration of the inner folds. No class weights: the models are fitted to the observed prevalence and
their log-odds are recalibrated with Platt's logistic fit on the inner out-of-fold scores. Yes/no decisions (balanced accuracy) use
the prevalence of the training households as the cut-off.
"""
from common import *
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

GRID = {"logit": [dict(C=c) for c in (0.03, 0.1, 0.3, 1.0)],
        "catboost": [dict(depth=a, l2_leaf_reg=b) for a in (2, 4) for b in (10, 40)],
        "xgboost": [dict(max_depth=a, min_child_weight=b, reg_lambda=b) for a in (2, 3) for b in (10, 30)]}
FIXED = {"logit": (dict(C=0.1), 0), "catboost": (dict(depth=4, l2_leaf_reg=40), 120), "xgboost": (dict(max_depth=2, min_child_weight=30, reg_lambda=30), 100)}
MAX_TREES, PATIENCE, LR = 500, 40, 0.05
MODELS = ("logit", "catboost", "xgboost")


def _sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class Model:
    """kind + config; `score` returns log-odds."""
    def __init__(self, kind, cfg, trees, seed):
        self.kind, self.cfg, self.trees, self.seed = kind, cfg, trees, seed

    def _prep(self, x, fit=False):
        x = x[self.fs].copy()
        if fit:
            self.cat = [f for f in self.fs if f in NOMINAL or not pd.api.types.is_numeric_dtype(x[f])]
            self.num = [f for f in self.fs if f not in self.cat]
        for c in self.cat:
            x[c] = x[c].astype(object).where(x[c].notna(), "NA").astype(str)
        for c in self.num:
            x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
        if self.kind == "xgboost":
            if fit:
                self.levels = {c: sorted(x[c].unique()) for c in self.cat}
            for c in self.cat:
                x[c] = pd.Categorical(x[c], categories=self.levels[c])
        return x

    def fit(self, train, y, fs, val=None, yval=None):
        self.fs = list(fs); x = self._prep(train, True); y = np.asarray(y, int)
        n = self.trees if self.trees else MAX_TREES
        if self.kind == "logit":
            tr = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.cat)]
            if self.num:
                tr.append(("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler()), self.num))
            self.m = make_pipeline(ColumnTransformer(tr), LogisticRegression(max_iter=3000, **self.cfg)).fit(x, y)
            self.best = 0
        elif self.kind == "catboost":
            kw = dict(eval_set=(self._prep(val), np.asarray(yval, int)), early_stopping_rounds=PATIENCE) if val is not None else {}
            self.m = CatBoostClassifier(iterations=n, learning_rate=LR, loss_function="Logloss", random_seed=self.seed, thread_count=1, verbose=False,
                                        allow_writing_files=False, **self.cfg).fit(x, y, cat_features=self.cat, **kw)
            self.best = (self.m.get_best_iteration() or 0) + 1 if val is not None else n
        else:
            kw = dict(early_stopping_rounds=PATIENCE) if val is not None else {}
            self.m = xgb.XGBClassifier(n_estimators=n, learning_rate=LR, subsample=0.8, colsample_bytree=0.6, tree_method="hist", enable_categorical=True,
                                       eval_metric="logloss", random_state=self.seed, n_jobs=1, verbosity=0, **self.cfg, **kw)
            self.m.fit(x, y, **(dict(eval_set=[(self._prep(val), np.asarray(yval, int))], verbose=False) if val is not None else {}))
            self.best = self.m.best_iteration + 1 if val is not None else n
        return self

    def score(self, frame):
        x = self._prep(frame)
        if self.kind == "logit":
            return self.m.decision_function(x)
        if self.kind == "catboost":
            return np.asarray(self.m.predict(x, prediction_type="RawFormulaVal"), float)
        return self.m.predict(x, output_margin=True).astype(float)


class Tuned:
    """Inner CV -> configuration, trees and Platt scaling -> refit on all training households."""
    def __init__(self, kind, train, y, fs, seed, strata=None, tune=True):
        y = np.asarray(y, int); strata = y if strata is None else np.asarray(strata)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(train, strata))
        best = None
        for cfg, trees in ([(g, 0) for g in GRID[kind]] if tune else [FIXED[kind]]):
            oof, its = np.zeros(len(y)), []
            for a, b in inner:
                es = kind != "logit" and trees == 0
                m = Model(kind, cfg, trees, seed).fit(train.iloc[a], y[a], fs, *((train.iloc[b], y[b]) if es else ()))
                oof[b] = m.score(train.iloc[b]); its.append(m.best)
            ll = log_loss(y, _sig(oof))
            if best is None or ll < best[0]:
                best = (ll, cfg, int(max(10, round(np.mean(its)))) if kind != "logit" else 0, oof)
        self.inner_logloss, self.cfg, self.trees, oof = best
        self.platt = LogisticRegression(C=1e6).fit(oof.reshape(-1, 1), y)
        self.cut = y.mean()
        self.model = Model(kind, self.cfg, self.trees, seed).fit(train, y, fs)

    def raw(self, frame):
        return self.model.score(frame)

    def proba(self, frame):
        return self.platt.predict_proba(self.raw(frame).reshape(-1, 1))[:, 1]


# ---- metrics ------------------------------------------------------------------------------------------------------------------
BUDGETS = (0.10, 0.20, 0.30)


def budget_select(score, share) -> np.ndarray:
    """Fraction of each household helped when the top `share` is helped; ties at the cut share the remaining places equally (the
    expected result of a random draw among tied households)."""
    s = np.asarray(score, float); k = int(round(share * len(s))); out = np.zeros(len(s))
    if k <= 0:
        return out
    cut = np.sort(s)[::-1][k - 1]
    out[s > cut] = 1.0; tie = s == cut
    out[tie] = (k - out.sum()) / tie.sum()
    return out


def select_by_country(score, country, share) -> np.ndarray:
    """Each country helps the top `share` of its own households (energy-poverty support is run nationally)."""
    out, country = np.zeros(len(score)), np.asarray(country)
    for c in np.unique(country):
        m = country == c; out[m] = budget_select(np.asarray(score)[m], share)
    return out


def budget_metrics(y, sel) -> dict:
    y = np.asarray(y, float); tp, fp = (sel * y).sum(), (sel * (1 - y)).sum()
    return {"recall": tp / y.sum() if y.sum() else np.nan, "precision": tp / sel.sum() if sel.sum() else np.nan, "nonpoor_per_poor_found": fp / tp if tp else np.nan}


def metrics(y, raw, prob, cut, country=None) -> dict:
    y = np.asarray(y, int)
    if y.min() == y.max():
        return {}
    out = {"auroc": roc_auc_score(y, raw), "pr_auc": average_precision_score(y, raw), "prevalence": y.mean(),
           "ba": balanced_accuracy_score(y, np.asarray(prob) >= np.asarray(cut)), "brier": float(np.mean((np.asarray(prob) - y) ** 2))}
    for b in BUDGETS:
        sel = budget_select(raw, b) if country is None else select_by_country(raw, country, b)
        out.update({f"{k}_{int(b * 100)}": v for k, v in budget_metrics(y, sel).items()})
    return out
