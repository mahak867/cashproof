import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import pytest


def stmt(rows, opening=100000.0):
    """Build a categorised statement. rows: (date, narration, debit, credit, category, counterparty)."""
    recs, bal = [], opening
    for i, (d, narr, dr, cr, cat, cp) in enumerate(rows):
        bal = round(bal + cr - dr, 2)
        recs.append(dict(txn_id=f"B0000-T{i + 1:06d}", date=pd.Timestamp(d), narration=narr, ref="", debit=float(dr), credit=float(cr),
                         balance=bal, category=cat, counterparty=cp, cat_source="rule"))
    return pd.DataFrame(recs)


@pytest.fixture(scope="session")
def synth_small():
    from cashproof.synth import generate
    return generate(40, seed=1)


@pytest.fixture(scope="session")
def cases(synth_small):
    """Rules-only pipeline cases for a few businesses of different profiles."""
    from cashproof.agents import run_pipeline
    tx, biz = synth_small
    out = []
    for prof in ("healthy", "circular_trader", "stressed", "window_dresser", "over_leveraged"):
        sub = biz[biz.profile == prof]
        if len(sub):
            b = sub.iloc[0]
            out.append(run_pipeline(tx[tx.business_id == b.business_id].drop(columns=["business_id"]), b["name"], b.requested_amount, b.opening_balance))
    return out
