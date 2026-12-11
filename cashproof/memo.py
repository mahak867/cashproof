"""Credit memo: evidence pack, template drafter, deterministic claim checker, verified-text assembly.

A claim is {"text", "evidence": [txn_ids], "asserts": {"kind": ...}}. The checker re-derives every asserted value
from the statement rows and rejects what it cannot prove. The memo text shown to the underwriter is rendered from
the asserts of verified claims, never from model-written sentences.
"""
from __future__ import annotations
import pandas as pd

from .categorise import normalise_name
from .metrics import COUNT_METRICS, NUMERIC_METRICS, compute_metrics
from .policy import RULES_TEXT, decide
from .schema import NON_BUSINESS_CREDITS, NON_OPERATING_DEBITS
from .statement_pdf import inr

SECTIONS = ["Business overview", "Cash-flow summary", "Banking conduct", "Red flags", "Risk score & explanation",
            "Policy decision", "Conditions and questions for the underwriter"]
KINDS = ("txn", "aggregate", "monthly_total", "metric", "redflag", "counterfactual", "decision")
BANKING = {"bounce_count", "bounce_count_last6m", "cheque_return_count", "emi_monthly", "emi_lenders", "foir", "dscr_proxy", "gst_months_paid"}
LABELS = {  # metric -> (label, format)
    "n_months": ("Months covered", "n"), "txn_count": ("Transactions", "n"), "abb": ("Average bank balance (ABB)", "inr"),
    "avg_monthly_business_credits": ("Average monthly business credits", "inr"), "avg_monthly_total_credits": ("Average monthly total credits", "inr"),
    "credit_trend_pct": ("Trend in business credits (% of mean per month)", "pct"), "seasonality_cv": ("Seasonality (coefficient of variation)", "f"),
    "emi_monthly": ("Average monthly EMI", "inr"), "emi_lenders": ("Distinct lenders paid by EMI", "n"), "foir": ("EMI as a share of business credits (FOIR)", "ratio"),
    "dscr_proxy": ("DSCR proxy", "f"), "bounce_count": ("Bounce charges in the period", "n"), "bounce_months": ("Months with a bounce", "n"),
    "bounce_count_last6m": ("Bounce charges in the last 6 months", "n"), "cheque_return_count": ("Inward cheque returns", "n"),
    "cash_deposit_share": ("Cash deposits as a share of business credits", "ratio"), "top5_customer_concentration": ("Top-5 customer share of business credits", "ratio"),
    "gst_months_paid": ("Months with a GST/tax payment", "n"), "low_balance_days": ("Days with a very low or negative balance", "n"),
    "low_balance_share": ("Share of days with a very low balance", "ratio"), "related_party_share": ("Related-party credits as a share of credits", "ratio"),
    "indicative_limit": ("Indicative limit", "inr")}


def case_df(case: dict) -> pd.DataFrame:
    df = pd.DataFrame(case["transactions"])
    df["date"] = pd.to_datetime(df["date"])
    for c in ("debit", "credit", "balance"):
        df[c] = df[c].astype(float)
    return df


class Ctx:
    """Everything the checker recomputes from the transaction rows."""

    def __init__(self, case):
        self.case, self.df = case, case_df(case)
        self.df["month"] = self.df.date.dt.strftime("%Y-%m")
        self.idx = self.df.set_index("txn_id")
        b = case.get("business", {})
        self.metrics = compute_metrics(self.df, case["meta"]["opening_balance"], b.get("requested_amount"))
        self.flags = {f["kind"]: f for f in case.get("flags", [])}
        self.cfs = case.get("score", {}).get("counterfactuals", [])


def fmt(v, kind):
    return {"inr": lambda: inr_rs(v), "pct": lambda: f"{v:+.2f}%", "ratio": lambda: f"{v:.1%}", "n": lambda: f"{v:,.0f}", "f": lambda: f"{v:.2f}"}[kind]()


def inr_rs(x):
    return "Rs " + inr(float(x))


def render(a: dict, ctx: Ctx) -> str:
    """One sentence from verified asserts."""
    k = a["kind"]
    if k == "txn":
        who = f" {'from' if a['side'] == 'credit' else 'to'} {a['counterparty']}" if a.get("counterparty") else ""
        return f"On {a['date']} a {a['side']} of {inr_rs(a['amount'])}{who} was recorded ({a['txn_id']})."
    if k == "aggregate":
        cats = a.get("categories") or [a["category"]]
        when = f" in {a['month']}" if a.get("month") else ""
        return f"There were {a['count']} {' / '.join(c.replace('_', ' ') for c in cats)} {a['side']} transactions{when} totalling {inr_rs(a['total'])}."
    if k == "monthly_total":
        return f"In {a['month']}, {'business ' if a.get('business_only') else ''}{a['side']}s totalled {inr_rs(a['total'])}."
    if k == "metric":
        lab, f = LABELS[a["name"]]
        return f"{lab}: {fmt(float(a['value']), f)}."
    if k == "redflag":
        f = ctx.flags[a["flag"]]
        return f"Red flag ({f['severity']}): {f['title']}. {f['detail']}"
    if k == "counterfactual":
        return f"Excluding the flagged round-trip credits, average monthly credits fall from {inr_rs(a['before'])} to {inr_rs(a['after'])}."
    if k == "decision":
        return f"Policy outcome: {a['decision']} under rule {a['rule_id']} ({RULES_TEXT.get(a['rule_id'], '')})."
    raise ValueError(k)


def section_for(claim: dict) -> str:
    a = claim["asserts"]; k = a.get("kind")
    if k == "metric":
        return "Banking conduct" if a.get("name") in BANKING else "Cash-flow summary"
    if k == "aggregate":
        cats = a.get("categories") or [a.get("category")]
        return "Banking conduct" if set(cats) <= {"bounce_charge", "cheque_return", "emi_loan_repayment", "gst_tax"} else "Cash-flow summary"
    return {"redflag": "Red flags", "counterfactual": "Risk score & explanation", "decision": "Policy decision"}.get(k, "Cash-flow summary")


# ---------------------------------------------------------------- drafting
def evidence_pack(case: dict, ctx: Ctx | None = None) -> dict:
    ctx = ctx or Ctx(case)
    df = ctx.df
    cr, dr = df[df.credit > 0].nlargest(8, "credit"), df[df.debit > 0].nlargest(8, "debit")
    return dict(top_credits=cr.txn_id.tolist(), top_debits=dr.txn_id.tolist(), months=ctx.metrics["months"],
                flags={k: f["evidence"] for k, f in ctx.flags.items()})


def _claim(a: dict, ctx: Ctx, evidence=()) -> dict:
    c = dict(text=render(a, ctx), evidence=list(evidence), asserts=a, source="template")
    c["section"] = section_for(c)
    return c


def draft_memo_template(case: dict, ctx: Ctx | None = None) -> list:
    """Deterministic memo claims; every claim passes the checker by construction."""
    ctx = ctx or Ctx(case)
    df, m, out = ctx.df, ctx.metrics, []
    for name in ("n_months", "txn_count"):
        c = _claim(dict(kind="metric", name=name, value=m[name]), ctx); c["section"] = "Business overview"; out.append(c)
    for name in ("avg_monthly_business_credits", "abb", "credit_trend_pct", "seasonality_cv", "cash_deposit_share",
                 "top5_customer_concentration", "related_party_share", "low_balance_days", "indicative_limit"):
        out.append(_claim(dict(kind="metric", name=name, value=m[name]), ctx))
    for mo in m["months"][-3:]:
        rows = df[(df.month == mo) & (df.credit > 0) & ~df.category.isin(NON_BUSINESS_CREDITS)]
        if len(rows):
            out.append(_claim(dict(kind="monthly_total", month=mo, side="credit", business_only=True, total=round(rows.credit.sum(), 2)), ctx, rows.txn_id))
    for side, col in (("credit", "credit"), ("debit", "debit")):
        r = df.loc[df[col].idxmax()]
        out.append(_claim(dict(kind="txn", txn_id=r.txn_id, date=f"{r.date:%Y-%m-%d}", amount=float(r[col]), side=side,
                               **({"counterparty": r.counterparty} if r.counterparty else {})), ctx, [r.txn_id]))
    for cat, side in (("cash_deposit", "credit"), ("related_party_in", "credit"), ("emi_loan_repayment", "debit")):
        rows = df[df.category == cat]
        if len(rows):
            out.append(_claim(dict(kind="aggregate", category=cat, side=side, count=len(rows), total=round(float(rows[side].sum()), 2)), ctx, rows.txn_id))
    for name in ("bounce_count", "bounce_count_last6m", "cheque_return_count"):
        out.append(_claim(dict(kind="metric", name=name, value=m[name]), ctx, m["evidence"][name]))
    for name in ("emi_monthly", "emi_lenders", "foir", "dscr_proxy", "gst_months_paid"):
        out.append(_claim(dict(kind="metric", name=name, value=m[name]), ctx))
    for k, f in ctx.flags.items():
        out.append(_claim(dict(kind="redflag", flag=k, severity=f["severity"]), ctx, f["evidence"][:10]))
    for cf in ctx.cfs:
        out.append(_claim(dict(kind="counterfactual", metric=cf["metric"], before=cf["before"], after=cf["after"]), ctx, cf["removed"]))
    p = case["policy"]
    out.append(_claim(dict(kind="decision", decision=p["decision"], rule_id=p["rule_id"]), ctx))
    return out


# ---------------------------------------------------------------- checking
def _close(x, y, rel=0.005, absol=0.01) -> bool:
    return abs(float(x) - float(y)) <= max(rel * abs(float(y)), absol)


def _side_rows(rows, side):
    return rows[rows[side] > 0]


def _check(c: dict, ctx: Ctx):
    a = c.get("asserts")
    if not isinstance(a, dict) or a.get("kind") not in KINDS:
        return False, "unknown claim type"
    k, ev = a["kind"], [str(e) for e in (c.get("evidence") or [])]
    if len(set(ev)) != len(ev):
        return False, "duplicate evidence id"
    miss = [e for e in ev if e not in ctx.idx.index]
    if miss:
        return False, f"unknown evidence id {miss[0]}"
    if not ev and k not in ("metric", "decision"):
        return False, "no evidence cited"
    df, rows = ctx.df, ctx.idx.loc[ev]
    if k == "txn":
        r = rows.iloc[0]
        if ev != [a["txn_id"]]:
            return False, "evidence is not the cited transaction"
        if f"{r.date:%Y-%m-%d}" != a["date"]:
            return False, "date mismatch"
        if a["side"] not in ("credit", "debit") or r[a["side"]] <= 0:
            return False, "side mismatch"
        if abs(r[a["side"]] - float(a["amount"])) > 0.01:
            return False, "amount mismatch"
        if a.get("counterparty") and normalise_name(a["counterparty"]) != r.counterparty:
            return False, "counterparty mismatch"
    elif k == "aggregate":
        cats = a.get("categories") or [a["category"]]
        cats = [cats] if isinstance(cats, str) else list(cats)
        if a["side"] not in ("credit", "debit"):
            return False, "bad side"
        sel = df.category.isin(cats) & (df[a["side"]] > 0) & ((df.month == a["month"]) if a.get("month") else True)
        if not rows.category.isin(cats).all() or not (rows[a["side"]] > 0).all():
            return False, "evidence rows do not match category/side"
        if a.get("month") and not (rows.month == a["month"]).all():
            return False, "evidence rows are not all in that month"
        if int(a["count"]) != len(ev):
            return False, "count mismatch"
        if abs(rows[a["side"]].sum() - float(a["total"])) > 1:
            return False, "total mismatch"
        if set(ev) != set(df[sel].txn_id):
            return False, "evidence incomplete: other rows of that category exist"
    elif k == "monthly_total":
        s = a["side"]
        if s not in ("credit", "debit"):
            return False, "bad side"
        sel = (df.month == a["month"]) & (df[s] > 0)
        if a.get("business_only"):
            sel &= ~df.category.isin(NON_BUSINESS_CREDITS if s == "credit" else NON_OPERATING_DEBITS)
        if set(ev) != set(df[sel].txn_id):
            return False, "evidence is not exactly the qualifying rows of that month"
        if abs(rows[s].sum() - float(a["total"])) > 1:
            return False, "total mismatch"
    elif k == "metric":
        n = a["name"]
        if n not in NUMERIC_METRICS or n not in ctx.metrics:
            return False, "unknown metric"
        if not _close(a["value"], ctx.metrics[n]):
            return False, f"value mismatch (recomputed {ctx.metrics[n]})"
        if n in COUNT_METRICS and set(ev) != set(ctx.metrics["evidence"][n]):
            return False, "evidence is not exactly the counted rows"
    elif k == "redflag":
        f = ctx.flags.get(a.get("flag"))
        if not f:
            return False, "flag not detected"
        if not set(ev) <= set(f["evidence"]):
            return False, "evidence not part of that flag"
        if a.get("severity") and a["severity"] != f["severity"]:
            return False, "severity mismatch"
    elif k == "counterfactual":
        cf = next((x for x in ctx.cfs if x["metric"] == a.get("metric")), None)
        if not cf or set(ev) != set(cf["removed"]):
            return False, "counterfactual not computed for these transactions"
        if not (rows.credit > 0).all():
            return False, "removed rows are not credits"
        before = ctx.metrics[a["metric"]]
        after = (df.credit.sum() - rows.credit.sum()) / ctx.metrics["n_months"]
        if not _close(a["before"], before) or not _close(a["after"], after):
            return False, "counterfactual values mismatch"
    elif k == "decision":
        case = ctx.case
        d = decide(ctx.metrics, case["flags"], case["score"]["pd"], case["business"].get("requested_amount"))
        if (a["decision"], a["rule_id"]) != (d["decision"], d["rule_id"]):
            return False, "decision does not match policy engine"
    return True, "verified"


def check_claim(claim: dict, case: dict, ctx: Ctx | None = None):
    """(ok, reason). Any malformed claim fails rather than raising."""
    try:
        return _check(claim, ctx or Ctx(case))
    except Exception as e:
        return False, f"malformed claim ({type(e).__name__})"


def check_memo(claims: list, case: dict, ctx: Ctx | None = None):
    """Check every claim. Returns (claims with a 'verdict', summary counts)."""
    ctx = ctx or Ctx(case)
    res, by_src = [], {}
    for c in claims:
        ok, why = check_claim(c, case, ctx)
        res.append(dict(c, verdict=dict(ok=ok, reason=why)))
        s = by_src.setdefault(c.get("source", "template"), dict(total=0, verified=0)); s["total"] += 1; s["verified"] += int(ok)
    n_ok = sum(c["verdict"]["ok"] for c in res)
    return res, dict(total=len(res), verified=n_ok, rejected=len(res) - n_ok, by_source=by_src)


def assemble_memo(checked: list, case: dict, ctx: Ctx, summary: dict, questions=None) -> dict:
    """Verified text built from asserts of verified claims only, grouped by section."""
    ok = [c for c in checked if c["verdict"]["ok"]]
    b, meta, sc, p = case["business"], case["meta"], case["score"], case["policy"]
    lines = {s: [] for s in SECTIONS}
    lines["Business overview"] += [f"Applicant: {b.get('name') or 'not given'}. Requested amount: "
                                  + (inr_rs(b["requested_amount"]) if b.get("requested_amount") else "not given") + ".",
                                  f"Statement period {meta['period_start']} to {meta['period_end']}; opening balance {inr_rs(meta['opening_balance'])}."]
    seen = set()
    for c in ok:
        sec = c.get("section") or section_for(c)
        txt = render(c["asserts"], ctx)
        if txt not in seen:
            seen.add(txt); lines.setdefault(sec, []).append(txt)
    if not ctx.flags:
        lines["Red flags"].append("The rule checks raised no red flags.")
    lines["Risk score & explanation"].append(f"Model probability of default: {sc['pd']:.1%} ({sc['model']}).")
    for e in sc.get("explanation", [])[:4]:
        lines["Risk score & explanation"].append(f"Driver: {e['feature']} = {e['value']:.3g} (moves PD by {e['effect'] * 100:+.1f} points versus a typical applicant).")
    lines["Policy decision"].append(f"{p['decision']} (rule {p['rule_id']}): {p['reason']}" + (f" Limit Rs {p['limit']:,.0f}." if p["limit"] else ""))
    for f in ctx.flags.values():
        lines["Conditions and questions for the underwriter"].append(f"Verify: {f['title'].lower()} ({f['kind']}).")
    for q in questions or []:
        lines["Conditions and questions for the underwriter"].append(f"AI suggestion (not a checked fact): {q}")
    text = "\n\n".join(f"{s}\n" + "\n".join("- " + x for x in v) for s, v in lines.items() if v)
    return dict(claims=checked, verified_text=text, rejected=[c for c in checked if not c["verdict"]["ok"]], summary=summary,
                source_counts={s: v for s, v in summary["by_source"].items()})
