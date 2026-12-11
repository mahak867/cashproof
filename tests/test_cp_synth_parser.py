import io

import numpy as np
import pandas as pd
import pytest

from cashproof.parser import _merge_continuations, parse_num, parse_statement
from cashproof.schema import BASE_COLS, CATEGORIES
from cashproof.statement_pdf import inr, render_pdf
from cashproof.synth import generate, inject_tamper


def test_synth_columns_and_balance_continuity(synth_small):
    tx, biz = synth_small
    assert set(BASE_COLS) <= set(tx.columns) and {"true_category", "true_counterparty", "business_id"} <= set(tx.columns)
    assert set(tx.true_category) <= set(CATEGORIES)
    assert (tx.debit >= 0).all() and (tx.credit >= 0).all() and not ((tx.debit > 0) & (tx.credit > 0)).any()
    op = biz.set_index("business_id").opening_balance
    for bid, g in tx.groupby("business_id"):
        exp = g.balance.shift(1).fillna(op[bid]) + g.credit - g.debit
        assert (exp - g.balance).abs().max() < 0.011
        assert g.date.is_monotonic_increasing
        assert g.txn_id.iloc[0] == f"{bid}-T000001"


def test_synth_profiles_and_labels(synth_small):
    tx, biz = synth_small
    assert {"healthy", "stressed", "circular_trader", "window_dresser", "over_leveraged", "cash_heavy", "seasonal"} == set(biz.profile)
    assert set(biz.defaulted) <= {0, 1} and biz.latent_risk.between(-12, 8).all()
    assert biz.name.is_unique
    assert tx.is_ambiguous.mean() > 0.03


def test_synth_is_deterministic():
    a, _ = generate(5, seed=7); b, _ = generate(5, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_inject_tamper_changes_statement(synth_small):
    tx, _ = synth_small
    g = tx[tx.business_id == "B0000"].reset_index(drop=True)
    assert len(inject_tamper(g, "delete_row")) == len(g) - 1
    assert not inject_tamper(g, "edit_amount")[["debit", "credit"]].equals(g[["debit", "credit"]])
    assert not inject_tamper(g, "edit_balance").balance.equals(g.balance)
    with pytest.raises(ValueError):
        inject_tamper(g, "nope")


def test_indian_number_format():
    assert inr(123456.0) == "1,23,456.00" and inr(999.5) == "999.50" and inr(12345678.9) == "1,23,45,678.90" and inr(-1500) == "-1,500.00"
    assert parse_num("1,23,456.00") == 123456.0 and parse_num("(500.00)") == -500.0 and parse_num("Rs. 1,000 Dr") == 1000.0
    assert np.isnan(parse_num("")) and np.isnan(parse_num(None))


@pytest.mark.parametrize("idx", [0, 5])
def test_pdf_round_trip(tmp_path, synth_small, idx):
    tx, biz = synth_small
    b = biz.iloc[idx]; g = tx[tx.business_id == b.business_id].reset_index(drop=True)
    render_pdf(g, b, tmp_path / "s.pdf")
    df, meta = parse_statement(tmp_path / "s.pdf")
    assert len(df) == len(g) and meta["pages"] >= 2
    assert (df.date.values == g.date.values).all()
    for c in ("debit", "credit", "balance"):
        assert np.allclose(df[c], g[c], atol=0.005)
    norm = lambda s: s.str.replace(r"\s+", " ", regex=True).str.strip()
    assert (norm(df.narration) == norm(g.narration)).all()
    assert meta["opening_balance"] == pytest.approx(b.opening_balance) and meta["closing_balance"] == pytest.approx(g.balance.iloc[-1])


def test_pdf_with_negative_balance_and_bytes_input(tmp_path):
    g = pd.DataFrame(dict(txn_id=["B0000-T000001", "B0000-T000002"], date=pd.to_datetime(["2026-01-02", "2026-01-03"]),
                          narration=["ATM WDL 1", "CASH DEPOSIT BY SELF - BRANCH"], ref=["", ""], debit=[5000.0, 0.0], credit=[0.0, 2000.5],
                          balance=[-4000.0, -1999.5]))
    render_pdf(g, dict(name="Test Traders", opening_balance=1000.0), tmp_path / "n.pdf")
    df, meta = parse_statement((tmp_path / "n.pdf").read_bytes())
    assert df.balance.tolist() == [-4000.0, -1999.5] and meta["opening_balance"] == 1000.0


def test_wrapped_rows_are_merged():
    rows = [["01-01-2026", "UPI/CR/1/A", "", "", "100.00", "100.00"], ["", "SHREE TRADERS", "", "", "", ""],
            ["02-01-2026", "NEFT", "", "10.00", "", "90.00"]]
    out = _merge_continuations(rows)
    assert len(out) == 2 and out[0][1] == "UPI/CR/1/A SHREE TRADERS"


CSV_DR_CR = """Txn Date,Description,Chq/Ref No.,Withdrawals,Deposits,Closing Balance
01/04/2025,UPI/CR/412378965412/RAMESH KIRANA/YESB/ramesh@ybl/Payment,412378965412,,"1,500.00","11,500.00"
02/04/2025,SMS CHGS,,17.70,,"11,482.30"
"""
CSV_AMOUNT_INDICATOR = """Date,Particulars,Amount,Dr/Cr,Balance
2025-04-01,UPI/CR/1/A B/YESB/a@ybl/x,1500.00,CR,11500.00
2025-04-02,SMS CHGS,17.70,DR,11482.30
"""
CSV_PREAMBLE = """Account Statement,,,,
Customer: X,,,,
,,,,
Value Date,Narration,Debit,Credit,Balance
01-Apr-2025,CASH DEPOSIT BY SELF - BRANCH,,1500,11500
02-Apr-2025,ATM WDL 1,18.5,,11481.5
"""


@pytest.mark.parametrize("text,narr1", [(CSV_DR_CR, "RAMESH KIRANA"), (CSV_AMOUNT_INDICATOR, "UPI/CR/1/A B"), (CSV_PREAMBLE, "CASH DEPOSIT")])
def test_csv_header_variants(text, narr1):
    df, meta = parse_statement(io.BytesIO(text.encode()), "x.csv")
    assert len(df) == 2 and df.credit.iloc[0] == 1500.0 and df.debit.iloc[0] == 0 and df.debit.iloc[1] in (17.7, 18.5)
    assert narr1 in df.narration.iloc[0] and df.date.iloc[0] == pd.Timestamp("2025-04-01")
    assert meta["opening_balance"] == 10000.0 and list(df.columns) == BASE_COLS


def test_xlsx_input(tmp_path):
    pd.read_csv(io.StringIO(CSV_PREAMBLE), header=None, dtype=str).to_excel(tmp_path / "s.xlsx", header=False, index=False)
    df, meta = parse_statement(tmp_path / "s.xlsx")
    assert len(df) == 2 and df.balance.iloc[-1] == 11481.5


def test_bad_input_raises():
    with pytest.raises(ValueError):
        parse_statement(io.BytesIO(b"hello,world\n1,2\n"), "x.csv")
