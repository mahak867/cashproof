"""Cash-flow analytics from a categorised statement."""
from __future__ import annotations
import math

import numpy as np
import pandas as pd

from .schema import NON_BUSINESS_CREDITS, NON_OPERATING_DEBITS

COUNT_METRICS = ("bounce_count", "cheque_return_count", "bounce_count_last6m")
NUMERIC_METRICS = ["n_months", "txn_count", "abb", "avg_monthly_business_credits", "avg_monthly_total_credits",
                   "credit_trend_pct", "seasonality_cv", "emi_monthly", "emi_lenders", "foir", "dscr_proxy",
                   "bounce_count", "bounce_months", "bounce_count_last6m", "cheque_return_count",
                   "cash_deposit_share", "top5_customer_concentration", "gst_months_paid",
                   "low_balance_days", "low_balance_share", "related_party_share", "indicative_limit"]


def business_credit_mask(df: pd.DataFrame) -> pd.Series:
    return (df.credit > 0) & ~df.category.isin(NON_BUSINESS_CREDITS)


def daily_balance(df: pd.DataFrame, opening: float) -> pd.Series:
    """End-of-day balance for every calendar day in the period (days without transactions carry forward)."""
    eod = df.groupby("date").balance.last()
    days = pd.date_range(df.date.min().replace(day=1), df.date.max() + pd.offsets.MonthEnd(0))
    return eod.reindex(days).ffill().fillna(opening)


def compute_metrics(df: pd.DataFrame, opening_balance: float, requested_amount: float | None = None) -> dict:
    """All metrics plus `evidence` (txn_ids behind the count-type metrics) and a monthly table.

    ABB (average bank balance): for every month in the period, the end-of-day balance on days 5, 10, 15,
    20, 25 and the last day of the month, averaged over all months. Days without transactions carry the
    previous balance forward.
    indicative_limit = min(0.2 x annualised business credits, 4 x ABB), rounded down to Rs 10,000.
    dscr_proxy = (avg monthly business credits - avg monthly operating debits excl. EMI, related-party
    transfers and cash withdrawals) / avg monthly EMI; 99 if there is no EMI (capped to [-99, 99]).
    """
    d = df.reset_index(drop=True)
    d["month"] = d.date.dt.strftime("%Y-%m")
    months = [str(p) for p in pd.period_range(d.date.min(), d.date.max(), freq="M")]
    n = len(months)
    bc = business_credit_mask(d)
    rows = []
    d["_bc"] = business_credit_mask(d)
    for m, g in d.groupby("month"):
        rows.append(dict(month=m, credits_total=round(float(g.credit.sum()), 2), credits_count=int((g.credit > 0).sum()),
                         debits_total=round(float(g.debit.sum()), 2), debits_count=int((g.debit > 0).sum()),
                         business_credits=round(float(g[g._bc].credit.sum()), 2),
                         closing_balance=float(g.balance.iloc[-1]) if len(g) else None,
                         min_balance=float(g.balance.min()) if len(g) else None,
                         emi_total=round(float(g[g.category == "emi_loan_repayment"].debit.sum()), 2),
                         bounces=int((g.category == "bounce_charge").sum())))
    present = {r['month'] for r in rows}
    rows += [dict(month=m, credits_total=0.0, credits_count=0, debits_total=0.0, debits_count=0, business_credits=0.0,
                  closing_balance=None, min_balance=None, emi_total=0.0, bounces=0) for m in months if m not in present]
    rows.sort(key=lambda r: r['month'])
    prev = float(opening_balance)
    for r in rows:
        if r['closing_balance'] is None:
            r['closing_balance'] = r['min_balance'] = prev
        prev = r['closing_balance']
    mt = pd.DataFrame(rows)
    eod = daily_balance(d, opening_balance)
    pick = [x for x in eod.index if x.day in (5, 10, 15, 20, 25) or x == x + pd.offsets.MonthEnd(0)]
    abb = float(eod.loc[pick].mean())
    bus = mt.business_credits.values.astype(float)
    avg_bus = float(bus.mean()) if n else 0.0
    trend = float(np.polyfit(np.arange(n), bus, 1)[0] / avg_bus * 100) if n >= 2 and avg_bus > 0 else 0.0
    cv = float(bus.std() / avg_bus) if avg_bus > 0 else 0.0
    emi_rows = d[d.category == "emi_loan_repayment"]
    emi_monthly = float(emi_rows.debit.sum() / n)
    lenders = int(emi_rows[emi_rows.counterparty != ""].counterparty.nunique())
    foir = emi_monthly / avg_bus if avg_bus > 0 else 0.0
    op = d[(d.debit > 0) & ~d.category.isin(NON_OPERATING_DEBITS)].debit.sum() / n
    dscr = 99.0 if emi_monthly <= 0 else float(np.clip((avg_bus - op) / emi_monthly, -99, 99))
    bnc = d[d.category == "bounce_charge"]
    chq = d[d.category == "cheque_return"]
    last6 = set(months[-6:])
    bnc6 = bnc[bnc.month.isin(last6)]
    cash = d[d.category == "cash_deposit"].credit.sum()
    bus_total = d[bc].credit.sum()
    cust = d[bc & (d.counterparty != "")].groupby("counterparty").credit.sum().sort_values(ascending=False)
    low_thr = 0.05 * abb
    low = (eod < low_thr) | (eod < 0)
    gst_months = d[d.category == "gst_tax"].month.nunique()
    annual = bus_total * 12 / n
    limit = max(0.0, math.floor(min(0.2 * annual, 4 * abb) / 10000) * 10000)
    m = dict(
        n_months=n, txn_count=len(d), months=months, opening_balance=float(opening_balance), closing_balance=float(d.balance.iloc[-1]),
        abb=round(abb, 2), avg_monthly_business_credits=round(avg_bus, 2),
        avg_monthly_total_credits=round(float(d.credit.sum() / n), 2), credit_trend_pct=round(trend, 3), seasonality_cv=round(cv, 3),
        emi_monthly=round(emi_monthly, 2), emi_lenders=lenders, foir=round(foir, 4), dscr_proxy=round(dscr, 3),
        bounce_count=len(bnc), bounce_months=int(bnc.month.nunique()), bounce_count_last6m=len(bnc6),
        cheque_return_count=len(chq), cash_deposit_share=round(float(cash / bus_total) if bus_total > 0 else 0, 4),
        top5_customer_concentration=round(float(cust.head(5).sum() / bus_total) if bus_total > 0 else 0, 4),
        gst_months_paid=int(gst_months), low_balance_days=int(low.sum()), low_balance_share=round(float(low.mean()), 4),
        related_party_share=round(float(d[d.category == "related_party_in"].credit.sum() / max(d.credit.sum(), 1)), 4),
        indicative_limit=float(limit), requested_amount=None if requested_amount is None else float(requested_amount),
        monthly=rows,
        evidence=dict(bounce_count=bnc.txn_id.tolist(), cheque_return_count=chq.txn_id.tolist(),
                      bounce_count_last6m=bnc6.txn_id.tolist(), emi=emi_rows.txn_id.tolist()))
    return m
