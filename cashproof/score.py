"""Probability-of-default model, rule scorecard baseline, explanations and counterfactuals."""
from __future__ import annotations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import compute_metrics
from .schema import NON_BUSINESS_CREDITS

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "pd_model.joblib"
FLAG_COLS = {"circular_flow": "flag_circular", "window_dressing": "flag_window", "cash_structuring": "flag_structuring",
             "declining_inflows": "flag_declining", "high_leverage": "flag_leverage", "low_balance": "flag_low_balance",
             "tamper": "flag_tamper"}


def features(df, m: dict, flags: list) -> dict:
    """Numeric feature vector from metrics and flags."""
    req = m.get("requested_amount") or 0.0
    f = dict(
        log_turnover=float(np.log1p(m["avg_monthly_business_credits"])),
        abb_to_credits=min(m["abb"] / max(m["avg_monthly_business_credits"], 1), 20),
        abb_to_request=min(m["abb"] / req, 20) if req else 5.0,
        request_to_limit=min(req / max(m["indicative_limit"], 1), 20) if req else 1.0,
        credit_trend_pct=m["credit_trend_pct"], seasonality_cv=m["seasonality_cv"], foir=m["foir"], dscr_proxy=m["dscr_proxy"],
        emi_lenders=m["emi_lenders"], bounce_count=m["bounce_count"], bounce_count_last6m=m["bounce_count_last6m"],
        bounce_months=m["bounce_months"], cheque_return_count=m["cheque_return_count"],
        cash_deposit_share=m["cash_deposit_share"], top5_customer_concentration=m["top5_customer_concentration"],
        gst_ratio=m["gst_months_paid"] / max(m["n_months"], 1), low_balance_share=m["low_balance_share"],
        related_party_share=m["related_party_share"])
    byk = {x["kind"]: x for x in flags}
    for k, col in FLAG_COLS.items():
        f[col] = {"low": 1, "medium": 2, "high": 3}[byk[k]["severity"]] if k in byk else 0
    f["flag_bounces"] = max([{"low": 1, "medium": 2, "high": 3}[x["severity"]] for x in flags if "bounces" in x["kind"]] or [0])
    f["flagged_credit_share"] = float(sum(byk[k]["value"] for k in ("circular_flow", "window_dressing") if k in byk))
    f["n_high_flags"] = sum(x["severity"] == "high" for x in flags)
    return f


FEATURES = list(features(None, dict(requested_amount=1.0, avg_monthly_business_credits=1, abb=1, indicative_limit=1, credit_trend_pct=0,
                                    seasonality_cv=0, foir=0, dscr_proxy=0, emi_lenders=0, bounce_count=0, bounce_count_last6m=0,
                                    bounce_months=0, cheque_return_count=0, cash_deposit_share=0, top5_customer_concentration=0,
                                    gst_months_paid=0, n_months=1, low_balance_share=0, related_party_share=0), []).keys())


def scorecard_points(f: dict) -> float:
    """Hand-built bank-style scorecard: higher points = riskier. Uses only the usual underwriting ratios."""
    p = 0
    p += 0 if f["bounce_count"] == 0 else 10 if f["bounce_count"] < 3 else 25
    p += 5 if f["cheque_return_count"] else 0
    p += 0 if f["foir"] < .2 else 8 if f["foir"] < .4 else 18 if f["foir"] < .6 else 28
    p += 0 if f["dscr_proxy"] >= 2 else 5 if f["dscr_proxy"] >= 1.25 else 12 if f["dscr_proxy"] >= 1 else 20
    p += 0 if f["credit_trend_pct"] >= 0 else 5 if f["credit_trend_pct"] > -2 else 15
    r = f["abb_to_request"]
    p += 0 if r >= .4 else 6 if r >= .2 else 12 if r >= .1 else 18
    return float(p)


def _gbm(seed=0):
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=15,
                                          l2_regularization=1.0, random_state=seed)


def _lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def _metrics(y, p) -> dict:
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, np.clip(p, 0, 1)), ks=ks_stat(y, p))


def cross_validate(X: pd.DataFrame, y, seeds=(0, 1, 2), folds=5) -> dict:
    """Stratified k-fold over several seeds. Returns mean/std per model and mean out-of-fold PDs."""
    y = np.asarray(y)
    pts = X.apply(lambda r: scorecard_points(r.to_dict()), axis=1).values.reshape(-1, 1)
    res = {k: [] for k in ("scorecard", "logistic", "gbm")}
    oof = {k: np.zeros(len(y)) for k in res}
    for s in seeds:
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=s).split(X, y):
            sc = LogisticRegression().fit(pts[tr], y[tr]); p_sc = sc.predict_proba(pts[te])[:, 1]
            lr = _lr().fit(X.iloc[tr], y[tr]); p_lr = lr.predict_proba(X.iloc[te])[:, 1]
            gb = _gbm(s).fit(X.iloc[tr], y[tr]); p_gb = gb.predict_proba(X.iloc[te])[:, 1]
            for k, p in (("scorecard", p_sc), ("logistic", p_lr), ("gbm", p_gb)):
                res[k].append(_metrics(y[te], p)); oof[k][te] += p / len(seeds)
    summary = {k: {m: dict(mean=round(float(np.mean([r[m] for r in v])), 4), std=round(float(np.std([r[m] for r in v])), 4))
                   for m in v[0]} for k, v in res.items()}
    gap = np.array([g["roc_auc"] - s_["roc_auc"] for g, s_ in zip(res["gbm"], res["scorecard"])])
    summary["gbm_minus_scorecard_roc_auc"] = dict(mean=round(float(gap.mean()), 4), std=round(float(gap.std()), 4),
                                                  folds_won=int((gap > 0).sum()), folds=len(gap))
    return dict(summary=summary, oof={k: v.tolist() for k, v in oof.items()})


def cutoff_table(y, pd_oof, cutoffs=(0.10, 0.15, 0.25, 0.35, 0.50)) -> list:
    """Approval rate and bad rate among approved if everyone with PD below the cut-off is approved."""
    y, p = np.asarray(y), np.asarray(pd_oof)
    out = []
    for c in cutoffs:
        ok = p < c
        out.append(dict(cutoff=c, approval_rate=round(float(ok.mean()), 3),
                        bad_rate_approved=round(float(y[ok].mean()), 4) if ok.any() else None,
                        bad_rate_rejected=round(float(y[~ok].mean()), 4) if (~ok).any() else None))
    return out


def train_final(X: pd.DataFrame, y, seed=0) -> dict:
    model = _gbm(seed).fit(X[FEATURES], y)
    return dict(model=model, features=FEATURES, medians=X[FEATURES].median().to_dict(), n_train=int(len(X)))


def save_model(bundle: dict, path=MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_model(path=MODEL_PATH):
    try:
        return joblib.load(path)
    except Exception:
        return None


def predict_pd(bundle, f: dict) -> float:
    """PD from the trained model; falls back to the scorecard (mapped to a rough PD) if no model is available."""
    if bundle is None:
        return float(1 / (1 + np.exp(-(scorecard_points(f) - 45) / 12)))
    return float(bundle["model"].predict_proba(pd.DataFrame([f])[bundle["features"]])[0, 1])


def explain(bundle, f: dict, top=5) -> list:
    """Per-feature effect on this applicant's PD: PD(x) minus PD with that feature set to the training median."""
    base = predict_pd(bundle, f)
    if bundle is None:
        return []
    rows = []
    for k in bundle["features"]:
        g = dict(f); g[k] = bundle["medians"][k]
        rows.append(dict(feature=k, value=float(f[k]), median=float(bundle["medians"][k]), effect=round(base - predict_pd(bundle, g), 4)))
    return sorted(rows, key=lambda r: -abs(r["effect"]))[:top]


def counterfactuals(df: pd.DataFrame, m: dict, flags: list) -> list:
    """Recompute gross average monthly credits with the flagged round-trip / window-dressing credits removed."""
    ids, credit_ids = [], set()
    for f in flags:
        if f["kind"] in ("circular_flow", "window_dressing"):
            ids += f["evidence"]
    cr = df[df.txn_id.isin(ids) & (df.credit > 0)]
    if cr.empty:
        return []
    removed = cr.txn_id.tolist()
    before = m["avg_monthly_total_credits"]
    after = round(float(df[~df.txn_id.isin(removed)].credit.sum() / m["n_months"]), 2)
    return [dict(metric="avg_monthly_total_credits", before=before, after=after, removed=removed,
                 note=f"excluding {len(removed)} flagged round-trip credits")]


def analyse_business(g: pd.DataFrame, row) -> dict:
    """Deterministic pipeline (no LLM) for one synthetic business: features and flags for the model tables."""
    from .categorise import categorise
    from .integrity import check_integrity
    from .redflags import detect_flags
    c = categorise(g.reset_index(drop=True), row["name"])
    m = compute_metrics(c, row["opening_balance"], row["requested_amount"])
    fl = detect_flags(c, m, check_integrity(c, row["opening_balance"]))
    return dict(business_id=row["business_id"], features=features(c, m, fl),
                flags=[dict(kind=f["kind"], severity=f["severity"], value=f["value"]) for f in fl],
                metrics={k: m[k] for k in ("abb", "avg_monthly_business_credits", "foir", "bounce_count", "indicative_limit")},
                categorised=c[["txn_id", "category", "counterparty", "cat_source"]])


def build_table(txns: pd.DataFrame, businesses: pd.DataFrame, n_jobs=4) -> list:
    """analyse_business for every business, in parallel."""
    from joblib import Parallel, delayed
    groups = dict(tuple(txns.groupby("business_id")))
    rows = [r for _, r in businesses.iterrows()]
    return Parallel(n_jobs=n_jobs, batch_size=8)(delayed(analyse_business)(groups[r["business_id"]], r) for r in rows)
