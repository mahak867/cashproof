"""Error injection for the claim checker: each perturbation changes one verifiable fact in a clean claim."""
from __future__ import annotations
import copy

import pandas as pd


def _shift_month(m: str, k=1) -> str:
    return str(pd.Period(m, "M") + k)


def perturbations(claim: dict, case: dict, ctx) -> list:
    """List of (label, perturbed_claim). Every one must be rejected by check_claim."""
    a, out = claim["asserts"], []
    k = a["kind"]

    def mod(label, fn):
        c = copy.deepcopy(claim); fn(c); out.append((label, c))

    def scale(key):
        mod(f"{key}_x1.1", lambda c: c["asserts"].__setitem__(key, float(a[key]) * 1.1 + 5))
    if k == "txn":
        scale("amount")
        mod("date", lambda c: c["asserts"].__setitem__("date", f"{(pd.Timestamp(a['date']) + pd.Timedelta(days=3)):%Y-%m-%d}"))
        mod("side", lambda c: c["asserts"].__setitem__("side", "debit" if a["side"] == "credit" else "credit"))
        mod("wrong_id", lambda c: (c["asserts"].__setitem__("txn_id", ctx.df.txn_id.iloc[0] if ctx.df.txn_id.iloc[0] != a["txn_id"] else ctx.df.txn_id.iloc[1])))
    if k == "aggregate":
        scale("total")
        mod("count+1", lambda c: c["asserts"].__setitem__("count", a["count"] + 1))
        other = "other_credit" if a["side"] == "credit" else "other_debit"
        mod("category", lambda c: c["asserts"].__setitem__("category", other if a.get("category") != other else "salary"))
        mod("drop_evidence", lambda c: c.__setitem__("evidence", c["evidence"][1:]))
    if k == "monthly_total":
        scale("total")
        mod("month", lambda c: c["asserts"].__setitem__("month", _shift_month(a["month"], -1)))
        mod("drop_evidence", lambda c: c.__setitem__("evidence", c["evidence"][1:]))
    if k == "metric":
        scale("value")
        if a["name"] in ("bounce_count", "bounce_count_last6m", "cheque_return_count"):
            mod("count+1", lambda c: c["asserts"].__setitem__("value", a["value"] + 1))
    if k in ("txn", "aggregate", "monthly_total", "redflag", "counterfactual") or claim.get("evidence"):
        mod("fake_id", lambda c: c.__setitem__("evidence", c["evidence"][:-1] + ["B9999-T999999"] if c["evidence"] else ["B9999-T999999"]))
    if k == "redflag":
        absent = next(x for x in ("circular_flow", "window_dressing", "cash_structuring", "tamper", "declining_inflows",
                                  "high_leverage", "low_balance", "cheque_bounces", "emi_bounces") if x not in ctx.flags)
        mod("invented_flag", lambda c: c["asserts"].__setitem__("flag", absent))
        mod("foreign_evidence", lambda c: c.__setitem__("evidence", [ctx.df.txn_id[~ctx.df.txn_id.isin(ctx.flags[a["flag"]]["evidence"])].iloc[0]]))
    if k == "counterfactual":
        scale("after")
        scale("before")
    if k == "decision":
        mod("decision", lambda c: c["asserts"].__setitem__("decision", "APPROVE" if a["decision"] != "APPROVE" else "DECLINE"))
        mod("rule", lambda c: c["asserts"].__setitem__("rule_id", "P9"))
    return out
