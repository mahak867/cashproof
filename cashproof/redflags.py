"""Rule-based red flags. Each flag carries the txn_ids it is based on."""
from __future__ import annotations
import networkx as nx
import pandas as pd

from .categorise import match_pairs

from .schema import NON_BUSINESS_CREDITS

_IN = {"sales_upi", "sales_neft_rtgs", "related_party_in", "other_credit"}
_OUT = {"supplier_payment", "related_party_out", "other_debit"}


def _flag(kind, severity, title, detail, evidence, value):
    return dict(kind=kind, severity=severity, title=title, detail=detail, evidence=list(evidence)[:60], value=float(value))


def round_trips(df: pd.DataFrame, days=7, tol=0.05, min_amount=10000.0):
    """Pairs (credit_id, debit_id, counterparty, amount) where the same party sends and takes back a similar amount within a week."""
    g = df[(df.counterparty != "") & ((df.credit >= min_amount) & df.category.isin(_IN) | (df.debit >= min_amount) & df.category.isin(_OUT))]
    pairs = []
    for cp, x in g.groupby("counterparty"):
        for i, j in match_pairs(x, days, tol):
            pairs.append((df.at[i, "txn_id"], df.at[j, "txn_id"], cp, float(df.at[i, "credit"])))
    return pairs


def circular_flow(df):
    pairs = round_trips(df)
    by_cp = {}
    for c, d, cp, a in pairs:
        by_cp.setdefault(cp, []).append((c, d, a))
    hits = {cp: v for cp, v in by_cp.items() if len(v) >= 2}
    if not hits:
        return None
    ids = [x for v in hits.values() for c, d, _ in v for x in (c, d)]
    amt = sum(a for v in hits.values() for _, _, a in v)
    share = amt / max(df.credit.sum(), 1)
    n = sum(len(v) for v in hits.values())
    sev = "high" if n >= 3 or share >= .1 else "medium"
    return _flag("circular_flow", sev, "Round-tripping with the same counterparty",
                 f"{n} credit/debit pairs with {len(hits)} counterparties ({', '.join(sorted(hits)[:3])}): similar amounts back within 7 days, "
                 f"worth {share:.0%} of all credits.", ids, share)


def window_dressing(df):
    cr = df[df.credit > 0]
    if len(cr) < 10:
        return None
    med = cr.credit.median()
    eom = cr.date.dt.is_month_end | (cr.date.dt.days_in_month - cr.date.dt.day <= 2)
    ids, tot = [], 0.0
    for _, c in cr[eom & (cr.credit >= 5 * med)].iterrows():
        d = df[(df.debit >= 0.85 * c.credit) & (df.debit <= 1.1 * c.credit) & (df.date > c.date) & (df.date <= c.date + pd.Timedelta(days=7))]
        if len(d):
            ids += [c.txn_id, d.txn_id.iloc[0]]; tot += c.credit
    if not ids:
        return None
    n = len(ids) // 2
    return _flag("window_dressing", "high" if n >= 2 else "medium", "Large month-end credit reversed within a week",
                 f"{n} credits of at least 5x the median credit near month end were matched by a similar debit within 7 days "
                 f"(total Rs {tot:,.0f}); balances at month end may be inflated.", ids, tot / max(df.credit.sum(), 1))


def bounce_flags(df):
    out = []
    b = df[df.category == "bounce_charge"]
    for kind, key, title in (("cheque_bounces", r"CHQ", "Cheque bounces"), ("emi_bounces", r"ACH|NACH|ECS|EMI", "EMI / mandate bounces")):
        x = b[b.narration.str.upper().str.contains(key)]
        if x.empty:
            continue
        d = x.date.sort_values().tolist()
        in_window = max(sum(1 for t in d if 0 <= (t - s).days <= 92) for s in d)
        sev = "high" if in_window >= 2 else ("medium" if len(x) >= 2 else "low")
        out.append(_flag(kind, sev, title, f"{len(x)} bounce charges in the period, up to {in_window} within any 3 months.", x.txn_id, len(x)))
    return out


def cash_structuring(df):
    c = df[df.category == "cash_deposit"]
    x = c[((c.credit >= 45000) & (c.credit <= 49999.99)) | ((c.credit >= 190000) & (c.credit <= 199999.99))]
    if len(x) < 3 or len(x) < 0.4 * len(c):  # a few band deposits among many ordinary ones is normal
        return None
    return _flag("cash_structuring", "high" if len(x) >= 6 else "medium", "Cash deposits just below reporting thresholds",
                 f"{len(x)} cash deposits between Rs 45,000-49,999 or Rs 1,90,000-1,99,999.", x.txn_id, len(x))


def declining_inflows(df, metrics):
    m = [r["business_credits"] for r in metrics["monthly"]]
    if len(m) < 6 or sum(m[:3]) <= 0:
        return None
    ratio = sum(m[-3:]) / sum(m[:3])
    if ratio >= 0.7:
        return None
    last = df[df.date >= pd.Timestamp(metrics["months"][-3] + "-01")]
    ids = last[(last.credit > 0) & ~last.category.isin(NON_BUSINESS_CREDITS)].nlargest(10, "credit").txn_id
    return _flag("declining_inflows", "high" if ratio < .5 else "medium", "Business credits falling",
                 f"Last three months' business credits are {ratio:.0%} of the first three months'.", ids, ratio)


def high_leverage(df, metrics):
    if metrics["foir"] <= 0.5 and metrics["emi_lenders"] < 3:
        return None
    e = df[df.category == "emi_loan_repayment"]
    return _flag("high_leverage", "high" if metrics["foir"] > 0.5 else "medium", "Heavy existing EMI burden",
                 f"EMI is {metrics['foir']:.0%} of business credits across {metrics['emi_lenders']} lenders.", e.txn_id.head(12), metrics["foir"])


def low_balance(df, metrics):
    s = metrics["low_balance_share"]
    if s <= 0.15:
        return None
    return _flag("low_balance", "high" if s > .4 else "medium", "Balance often close to zero",
                 f"{metrics['low_balance_days']} days ({s:.0%}) with balance below 5% of the average or negative.", df.nsmallest(5, "balance").txn_id, s)


def tamper(integrity):
    if integrity["ok"]:
        return None
    ids = [b["txn_id"] for b in integrity["breaks"]]
    return _flag("tamper", "high", "Statement does not add up",
                 f"{len(ids)} running-balance breaks, {len(integrity['duplicate_refs'])} duplicate references"
                 + ("" if integrity["date_order_ok"] else ", dates out of order") + ".", ids, max(len(ids), 1))


def detect_flags(df: pd.DataFrame, metrics: dict, integrity: dict) -> list:
    fl = [tamper(integrity), circular_flow(df), window_dressing(df), *bounce_flags(df), cash_structuring(df),
          declining_inflows(df, metrics), high_leverage(df, metrics), low_balance(df, metrics)]
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted([f for f in fl if f], key=lambda f: order[f["severity"]])


def detect_cycles(statements: dict, max_len=4) -> list:
    """Cross-business round trips: statements = {business_name: categorised df}. Builds a money-flow graph over
    counterparty names and returns cycles whose members are all businesses in the dataset."""
    names = {n.upper() for n in statements}
    g = nx.DiGraph()
    for n, df in statements.items():
        me = n.upper()
        x = df[df.counterparty.isin(names) & df.category.isin(_IN | _OUT)]
        for cp, is_credit in zip(x.counterparty, x.credit > 0):
            g.add_edge(*((cp, me) if is_credit else (me, cp)))
    return list(nx.simple_cycles(g, length_bound=max_len)) if g.number_of_edges() else []
