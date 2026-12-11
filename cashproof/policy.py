"""Deterministic lending policy. AI proposes, these rules decide; first match wins."""
from __future__ import annotations

POLICY = dict(
    pd_decline=0.50, pd_refer=0.25, bounces_decline=3, dscr_min=1.25, foir_max=0.60,
    min_limit=50000.0,  # below this the indicative limit is not worth a ticket
)

RULES_TEXT = {
    "P1": "Statement tamper detected", "P2": "PD at or above decline threshold", "P3": "Repeated bounces in the last 6 months",
    "P4": "Weak debt service (DSCR or FOIR)", "P5": "Circular flow or window dressing: verify turnover",
    "P6": "PD in refer band", "P7": "Request above indicative limit: counter-offer", "P8": "Within policy",
}


def decide(metrics: dict, flags: list, pd_: float, requested_amount: float | None, policy: dict = POLICY) -> dict:
    """Return dict(decision, rule_id, reason, limit)."""
    lim = float(metrics["indicative_limit"])
    req = requested_amount if requested_amount else lim
    kinds = {f["kind"]: f for f in flags}

    def out(decision, rule, reason, limit):
        return dict(decision=decision, rule_id=rule, reason=reason, limit=float(limit))

    if "tamper" in kinds:
        return out("DECLINE", "P1", "Statement balances do not reconcile; the statement may have been altered.", 0)
    if pd_ >= policy["pd_decline"]:
        return out("DECLINE", "P2", f"Model PD {pd_:.0%} is at or above {policy['pd_decline']:.0%}.", 0)
    if metrics["bounce_count_last6m"] >= policy["bounces_decline"]:
        return out("DECLINE", "P3", f"{metrics['bounce_count_last6m']} cheque/EMI bounces in the last 6 months.", 0)
    if metrics["emi_monthly"] > 0 and (metrics["dscr_proxy"] < policy["dscr_min"] or metrics["foir"] > policy["foir_max"]):
        return out("REFER", "P4", f"DSCR proxy {metrics['dscr_proxy']:.2f} (min {policy['dscr_min']}) and FOIR {metrics['foir']:.0%} (max {policy['foir_max']:.0%}).", min(req, lim))
    hi = [f["kind"] for f in flags if f["kind"] in ("circular_flow", "window_dressing") and f["severity"] == "high"]
    if hi:
        return out("REFER", "P5", f"High-severity flag ({', '.join(hi)}): underwriter must verify turnover.", min(req, lim))
    if pd_ >= policy["pd_refer"]:
        return out("REFER", "P6", f"Model PD {pd_:.0%} is in the refer band.", min(req, lim))
    if lim < policy["min_limit"]:
        return out("REFER", "P7", f"Indicative limit Rs {lim:,.0f} is below the minimum ticket.", lim)
    if requested_amount and requested_amount > lim:
        return out("APPROVE", "P7", f"Requested Rs {requested_amount:,.0f} exceeds the indicative limit; counter-offer Rs {lim:,.0f}.", lim)
    return out("APPROVE", "P8", "Within policy.", req)
