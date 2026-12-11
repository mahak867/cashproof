"""Statement integrity checks: does the running balance add up, are dates in order, any duplicate refs."""
from __future__ import annotations
import numpy as np
import pandas as pd

TOL = 1.0  # rupees


def check_integrity(df: pd.DataFrame, opening_balance: float | None = None, closing_balance: float | None = None) -> dict:
    """Deterministic checks on a normalised statement.

    A row breaks when balance_prev + credit - debit differs from the stated balance by more than Rs 1.
    The first row is checked only if an opening balance is known; the last row against a stated closing
    balance if given. Round-number credits are reported as a warning only and never fail the statement.
    """
    d = df.reset_index(drop=True)
    prev = d.balance.shift(1)
    if opening_balance is not None:
        prev.iloc[0] = opening_balance
    expected = prev + d.credit - d.debit
    brk = (expected - d.balance).abs() > TOL
    brk.iloc[0] = bool(brk.iloc[0]) if opening_balance is not None else False
    breaks = [dict(txn_id=d.txn_id[i], expected_balance=round(float(expected[i]), 2), stated_balance=float(d.balance[i]))
              for i in np.flatnonzero(brk.values)]
    has_ref = d.ref.astype(str).str.strip().replace("nan", "") != ""
    key = d[has_ref][["ref", "debit", "credit"]]  # same reference with a different amount is normal (cheque and its charge)
    duplicate_refs = sorted(set(key[key.duplicated(keep=False)].ref.astype(str)))
    date_order_ok = bool(d.date.is_monotonic_increasing)
    closing_ok = True
    if closing_balance is not None and len(d):
        closing_ok = abs(float(d.balance.iloc[-1]) - closing_balance) <= TOL
    cr = d.credit[d.credit >= 10000]
    round_share = float((cr % 1000 == 0).mean()) if len(cr) >= 5 else 0.0
    warnings = []
    if round_share > .5:
        warnings.append(f"{round_share:.0%} of credits of Rs 10,000 or more are exact multiples of Rs 1,000")
    ok = not breaks and not duplicate_refs and date_order_ok and closing_ok
    n_issue = len(breaks) + len(duplicate_refs) + (not date_order_ok) + (not closing_ok)
    return dict(ok=bool(ok), breaks=breaks, duplicate_refs=duplicate_refs, date_order_ok=date_order_ok,
                closing_ok=bool(closing_ok), round_credit_share=round(round_share, 3), warnings=warnings,
                score=round(max(0.0, 1.0 - 0.25 * n_issue), 2), rows_checked=len(d))
