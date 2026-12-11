import pandas as pd
import pytest

from cashproof.audit import AuditLog, verify
from cashproof.categorise import categorise, extract_counterparty, find_related, match_pairs
from cashproof.integrity import check_integrity
from cashproof.llm import redact
from cashproof.metrics import compute_metrics
from cashproof.policy import POLICY, decide
from cashproof.redflags import (bounce_flags, cash_structuring, circular_flow, declining_inflows, detect_cycles, detect_flags,
                                high_leverage, low_balance, tamper, window_dressing)
from cashproof.synth import inject_tamper
from conftest import stmt


# ---------------------------------------------------------------- integrity
def test_integrity_clean_and_each_tamper(synth_small):
    tx, biz = synth_small
    b = biz.iloc[3]; g = tx[tx.business_id == b.business_id].reset_index(drop=True)
    ok = check_integrity(g, b.opening_balance, g.balance.iloc[-1])
    assert ok["ok"] and ok["score"] == 1.0 and ok["breaks"] == []
    for kind in ("edit_amount", "delete_row", "edit_balance"):
        r = check_integrity(inject_tamper(g, kind, seed=1), b.opening_balance, g.balance.iloc[-1])
        assert not r["ok"] and r["breaks"], kind


def test_integrity_first_row_dates_dupes_and_closing():
    g = stmt([("2026-01-02", "A", 0, 500, "sales_upi", ""), ("2026-01-03", "B", 100, 0, "supplier_payment", "")], 1000)
    assert check_integrity(g, 1000)["ok"]
    assert not check_integrity(g, 900)["ok"]  # opening balance does not match first row
    assert not check_integrity(g, 1000, closing_balance=5000)["ok"]
    g2 = g.copy(); g2.loc[1, "date"] = pd.Timestamp("2025-12-01")
    assert not check_integrity(g2, 1000)["date_order_ok"]
    g3 = g.copy(); g3[["ref"]] = "123"; g3.loc[:, ["debit", "credit"]] = g3[["debit", "credit"]].values
    g3.loc[1, ["debit", "credit"]] = [0.0, 500.0]  # same ref and amount twice
    assert check_integrity(g3)["duplicate_refs"] == ["123"]
    g4 = g.copy(); g4[["ref"]] = "123"  # same ref, different amounts: normal for a cheque and its charge
    assert check_integrity(g4)["duplicate_refs"] == []


# ---------------------------------------------------------------- categoriser
@pytest.mark.parametrize("narr,side,cat", [
    ("UPI/CR/412378965412/RAMESH KIRANA/YESB/ramesh@ybl/Payment", "c", "sales_upi"),
    ("NEFT CR-HDFC0001234-SHARMA DISTRIBUTORS-INV 2231", "c", "sales_neft_rtgs"),
    ("RTGS CR-SBIN0004567-ABC TRADERS-REF 12", "c", "sales_neft_rtgs"),
    ("IMPS/P2A/123456789012/SOMEONE/UBIN/x", "c", "sales_upi"),
    ("CASH DEPOSIT BY SELF - BRANCH", "c", "cash_deposit"),
    ("LOAN DISB LENDINGKART", "c", "loan_disbursal"),
    ("INT.PD:01-01 TO QTR END", "c", "interest_received"),
    ("NEFT CR-ICIC0000001-SUPPLIER-REFUND CN 12", "c", "refund_reversal"),
    ("ACH D- BAJAJ FINANCE LTD-EMI-123456", "d", "emi_loan_repayment"),
    ("NACH DR TATA CAPITAL 123456", "d", "emi_loan_repayment"),
    ("GST PAYMENT CBDT/CPIN 25100012345678", "d", "gst_tax"),
    ("GIB/GSTN/12345678901234", "d", "gst_tax"),
    ("SALARY JUL STAFF", "d", "salary"),
    ("BY TRANSFER RENT SHOP KUMAR PROPERTIES", "d", "rent"),
    ("BESCOM ELECTRICITY BILL", "d", "utilities"),
    ("CHQ RTN CHGS 000123", "d", "bounce_charge"),
    ("ACH D- RETURN CHGS-BAJAJ FINANCE LTD", "d", "bounce_charge"),
    ("I/W CHQ RETURN - FUNDS INSUFFICIENT 000123", "d", "cheque_return"),
    ("ATM WDL 123456", "d", "cash_withdrawal"),
    ("CASH WDL SELF CHQ 000555", "d", "cash_withdrawal"),
    ("SMS CHGS", "d", "bank_charges"),
    ("NEFT DR-HDFC0001234-STEEL CORP-INV 5", "d", "supplier_payment"),
    ("CHQ PAID-000321-RAJA PLASTICS", "d", "supplier_payment"),
    ("TRF FROM 4411 KRISHNA", "c", "other_credit"),
    ("MISC PMT 8821", "d", "other_debit"),
])
def test_narration_rules(narr, side, cat):
    amt = dict(debit=0, credit=100) if side == "c" else dict(debit=100, credit=0)
    g = pd.DataFrame([dict(txn_id="T1", date=pd.Timestamp("2026-01-05"), narration=narr, ref="", balance=0.0, **amt)])
    assert categorise(g, "Some Business").category.iloc[0] == cat


def test_rule_side_must_match():
    g = pd.DataFrame([dict(txn_id="T1", date=pd.Timestamp("2026-01-05"), narration="SALARY JUL STAFF", ref="", debit=0.0, credit=100.0, balance=0.0)])
    assert categorise(g, "X").category.iloc[0] == "other_credit"


def test_counterparty_extraction():
    assert extract_counterparty("UPI/CR/412378965412/RAMESH KIRANA/YESB/ramesh@ybl/Payment") == "RAMESH KIRANA"
    assert extract_counterparty("NEFT CR-HDFC0001234-M/S SHARMA DISTRIBUTORS-INV 2231") == "SHARMA DISTRIBUTORS"
    assert extract_counterparty("ACH D- BAJAJ FINANCE LTD-EMI-123456") == "BAJAJ FINANCE LTD"
    assert extract_counterparty("NACH DR TATA CAPITAL 123456") == "TATA CAPITAL"
    assert extract_counterparty("BY CLG 004512") == ""


def _pairs():
    return [("2026-01-01", "NEFT CR-HDFC0000001-RING CO-REF 1", 0, 50000, "sales_neft_rtgs", "RING CO"),
            ("2026-01-03", "NEFT DR-HDFC0000001-RING CO-REF 2", 49000, 0, "supplier_payment", "RING CO"),
            ("2026-02-10", "NEFT CR-HDFC0000001-RING CO-REF 3", 0, 60000, "sales_neft_rtgs", "RING CO"),
            ("2026-02-12", "NEFT DR-HDFC0000001-RING CO-REF 4", 59000, 0, "supplier_payment", "RING CO")]


def test_related_party_by_round_trips_and_name_token():
    g = stmt(_pairs()); g["narration"] = g.narration
    out = categorise(g[["txn_id", "date", "narration", "ref", "debit", "credit", "balance"]], "Shree Sai Traders")
    assert out.category.tolist() == ["related_party_in", "related_party_out"] * 2
    one = categorise(g.iloc[:2][["txn_id", "date", "narration", "ref", "debit", "credit", "balance"]], "Shree Sai Traders")
    assert one.category.tolist() == ["sales_neft_rtgs", "supplier_payment"]  # a single pair is not enough
    fam = pd.DataFrame([dict(txn_id="T1", date=pd.Timestamp("2026-01-05"), narration="NEFT CR-HDFC0000001-GANESH BROTHERS-REF 1",
                             ref="", debit=0.0, credit=900.0, balance=0.0)])
    assert categorise(fam, "Shree Ganesh Traders").category.iloc[0] == "related_party_in"
    assert categorise(fam, "Shree Lakshmi Traders").category.iloc[0] == "sales_neft_rtgs"


def test_match_pairs_one_debit_per_credit():
    g = stmt([("2026-01-01", "a", 0, 1000, "x", "P"), ("2026-01-01", "b", 0, 1000, "x", "P"), ("2026-01-02", "c", 1000, 0, "x", "P")])
    assert len(match_pairs(g)) == 1


class FakeLLM:
    name = "fake"

    def __init__(self, answers): self.answers, self.seen = answers, []

    def classify_batch(self, narrations, allowed):
        self.seen += list(narrations)
        return [self.answers.get(i) for i, _ in enumerate(narrations)]


def test_llm_fills_only_unknowns_and_validates():
    g = pd.DataFrame([dict(txn_id=f"T{i}", date=pd.Timestamp("2026-01-05"), narration=n, ref="", debit=0.0, credit=100.0, balance=0.0)
                      for i, n in enumerate(["TRF FROM 9876543210 KRISHNA", "CASH DEPOSIT BY SELF - BRANCH", "BY CLG 22"])])
    llm = FakeLLM({0: "sales_neft_rtgs", 1: "salary"})  # second is not an unknown; an LLM never overrides a rule
    out = categorise(g, "X", llm)
    assert out.category.tolist() == ["sales_neft_rtgs", "cash_deposit", "other_credit"]
    assert out.cat_source.tolist() == ["llm", "rule", "default"]
    assert all("9876543210" not in s for s in llm.seen) and "[PHONE]" in llm.seen[0]
    bad = categorise(g, "X", FakeLLM({0: "supplier_payment"}))  # a debit category for a credit row is rejected
    assert bad.category.iloc[0] == "other_credit"


def test_redact():
    t = redact("UPI/CR/412378965412/RAMESH/YESB/ramesh@ybl ABCDE1234F 9876543210 a@b.com HDFC0001234")
    assert "412378965412" not in t and "ramesh@" not in t and "[UPI]@ybl" in t and "[PAN]" in t and "[PHONE]" in t and "[EMAIL]" in t
    assert "HDFC0001234" in t


# ---------------------------------------------------------------- metrics on a hand-made statement
def mini():
    rows = []
    for m in (1, 2, 3):
        rows.append((f"2026-{m:02d}-02", "UPI/CR/1/A/Y/a@y/P", 0, 100000, "sales_upi", "CUST A"))
        if m == 2:
            rows.append((f"2026-{m:02d}-07", "ACH D- RETURN CHGS-BAJAJ", 590, 0, "bounce_charge", "BAJAJ"))
        else:
            rows.append((f"2026-{m:02d}-07", "ACH D- BAJAJ-EMI-1", 20000, 0, "emi_loan_repayment", "BAJAJ"))
        rows.append((f"2026-{m:02d}-12", "SALARY STAFF", 30000, 0, "salary", ""))
        rows.append((f"2026-{m:02d}-20", "NEFT DR-X-SUPPLIER-INV 1", 10000, 0, "supplier_payment", "SUPPLIER"))
    return stmt(rows, 50000)


def test_metrics_known_answers():
    g = mini()
    assert check_integrity(g, 50000)["ok"]
    m = compute_metrics(g, 50000, 500000)
    assert m["n_months"] == 3 and m["avg_monthly_business_credits"] == 100000
    assert m["abb"] == pytest.approx(160195.0)  # hand-computed: (650000 + 987050 + 1246460) / 18
    assert m["emi_monthly"] == pytest.approx(40000 / 3) and m["foir"] == pytest.approx(0.13333, abs=1e-4) and m["emi_lenders"] == 1
    assert m["dscr_proxy"] == pytest.approx((100000 - 120590 / 3) / (40000 / 3), abs=1e-2)
    assert m["bounce_count"] == 1 and m["bounce_months"] == 1 and m["bounce_count_last6m"] == 1
    assert m["evidence"]["bounce_count"] == [g.txn_id[g.category == "bounce_charge"].iloc[0]]
    assert m["credit_trend_pct"] == 0 and m["cash_deposit_share"] == 0 and m["gst_months_paid"] == 0
    assert m["indicative_limit"] == 240000.0  # min(0.2 x 1,200,000, 4 x 160,195) rounded down to 10,000
    assert m["top5_customer_concentration"] == 1.0 and m["low_balance_days"] == 0
    assert [r["business_credits"] for r in m["monthly"]] == [100000.0] * 3


def test_metrics_no_emi_gives_capped_dscr():
    g = stmt([("2026-01-02", "x", 0, 1000, "sales_upi", "A"), ("2026-02-02", "x", 0, 1000, "sales_upi", "A")])
    m = compute_metrics(g, 100000)
    assert m["dscr_proxy"] == 99.0 and m["foir"] == 0 and m["emi_lenders"] == 0


# ---------------------------------------------------------------- red flags on crafted statements
def _base_credits(n=12, day="2026-01-%02d"):
    return [(day % (2 + i), "UPI/CR/1/A/Y/a@y/P", 0, 10000, "sales_upi", f"CUST {i}") for i in range(n)]


def test_flag_circular_flow():
    g = stmt(_pairs(), 200000)
    assert circular_flow(g)["severity"] == "high" and len(circular_flow(g)["evidence"]) == 4  # every credit is a round trip
    diluted = stmt(_pairs() + [("2026-03-%02d" % (i + 1), "UPI/CR/1/A/Y/a@y/P", 0, 100000, "sales_upi", f"C{i}") for i in range(10)], 200000)
    assert circular_flow(diluted)["severity"] == "medium"
    assert circular_flow(g.iloc[:2]) is None
    assert circular_flow(stmt(_base_credits())) is None


def test_flag_window_dressing():
    rows = _base_credits() + [("2026-01-30", "RTGS CR-X-ENT-REF 1", 0, 80000, "sales_neft_rtgs", "ENT"),
                              ("2026-02-03", "RTGS DR-X-ENT-REF 2", 79000, 0, "supplier_payment", "ENT")]
    f = window_dressing(stmt(rows, 100000))
    assert f and len(f["evidence"]) == 2
    assert window_dressing(stmt(rows[:-1], 100000)) is None  # never reversed
    late = rows[:-1] + [("2026-02-20", "RTGS DR-X-ENT-REF 2", 79000, 0, "supplier_payment", "ENT")]
    assert window_dressing(stmt(late, 100000)) is None  # reversed too late


def test_flag_bounces():
    rows = [("2026-01-05", "CHQ RTN CHGS 1", 354, 0, "bounce_charge", ""), ("2026-02-05", "CHQ RTN CHGS 2", 354, 0, "bounce_charge", ""),
            ("2026-06-05", "ACH D- RETURN CHGS-BAJAJ", 590, 0, "bounce_charge", "BAJAJ")]
    fl = {f["kind"]: f for f in bounce_flags(stmt(rows))}
    assert fl["cheque_bounces"]["severity"] == "high" and fl["emi_bounces"]["severity"] == "low"
    assert bounce_flags(stmt(_base_credits())) == []


def test_flag_cash_structuring():
    dep = lambda d, a: (d, "CASH DEPOSIT BY SELF - BRANCH", 0, a, "cash_deposit", "")
    assert cash_structuring(stmt([dep("2026-01-05", 47000), dep("2026-01-10", 48500), dep("2026-01-15", 46000), dep("2026-01-20", 9000)]))
    assert cash_structuring(stmt([dep("2026-01-05", 47000), dep("2026-01-10", 48500)])) is None  # only two
    many = [dep(f"2026-01-{i + 1:02d}", 5000 + i) for i in range(12)] + [dep("2026-02-05", 47000), dep("2026-02-10", 48500), dep("2026-02-15", 46000)]
    assert cash_structuring(stmt(many)) is None  # a few band deposits among many ordinary ones


def test_flag_declining_leverage_low_balance_tamper():
    rows = [(f"2026-{m:02d}-05", "UPI/CR/1/A/Y/a@y/P", 0, v, "sales_upi", "A") for m, v in zip(range(1, 7), [100000] * 3 + [40000] * 3)]
    g = stmt(rows); m = compute_metrics(g, 100000)
    assert declining_inflows(g, m)["severity"] == "high"
    assert declining_inflows(mini(), compute_metrics(mini(), 50000)) is None
    g2 = stmt([("2026-01-05", "ACH D- BAJAJ-EMI-1", 60000, 0, "emi_loan_repayment", "BAJAJ")] + _base_credits(1)[:0] + [("2026-01-06", "x", 0, 100000, "sales_upi", "A")])
    assert high_leverage(g2, dict(foir=0.6, emi_lenders=1))["severity"] == "high"
    assert high_leverage(g2, dict(foir=0.1, emi_lenders=3))["severity"] == "medium"
    assert high_leverage(g2, dict(foir=0.1, emi_lenders=1)) is None
    assert low_balance(g, dict(low_balance_share=0.5, low_balance_days=100))["severity"] == "high"
    assert low_balance(g, dict(low_balance_share=0.05, low_balance_days=10)) is None
    assert tamper(dict(ok=True)) is None
    t = tamper(dict(ok=False, breaks=[dict(txn_id="T1")], duplicate_refs=[], date_order_ok=True))
    assert t["severity"] == "high" and t["evidence"] == ["T1"]


def test_detect_flags_sorted_by_severity():
    g = stmt(_pairs(), 200000)
    flags = detect_flags(g, compute_metrics(g, 200000), dict(ok=False, breaks=[dict(txn_id="T1")], duplicate_refs=[], date_order_ok=True))
    assert flags[0]["kind"] == "tamper" and [f["severity"] for f in flags] == sorted((f["severity"] for f in flags), key=["high", "medium", "low"].index)


def test_cross_business_cycle():
    def s(name, cp_in, cp_out):
        return stmt([("2026-01-02", "x", 0, 1000, "related_party_in", cp_in), ("2026-01-03", "x", 1000, 0, "related_party_out", cp_out)])
    cyc = detect_cycles({"Alpha Co": s("a", "GAMMA CO", "BETA CO"), "Beta Co": s("b", "ALPHA CO", "GAMMA CO"), "Gamma Co": s("c", "BETA CO", "ALPHA CO")})
    assert len(cyc) == 1 and set(cyc[0]) == {"ALPHA CO", "BETA CO", "GAMMA CO"}
    assert detect_cycles({"Alpha Co": s("a", "ZED", "YAK")}) == []


# ---------------------------------------------------------------- policy
def _m(**kw):
    m = dict(indicative_limit=1000000.0, bounce_count_last6m=0, emi_monthly=0.0, dscr_proxy=99.0, foir=0.0)
    m.update(kw); return m


def _f(kind, sev="high"):
    return dict(kind=kind, severity=sev)


def test_policy_rule_order():
    assert decide(_m(), [_f("tamper")], 0.9, 500000)["rule_id"] == "P1"  # tamper beats a high PD
    assert decide(_m(bounce_count_last6m=5), [], 0.5, 500000)["rule_id"] == "P2"
    assert decide(_m(bounce_count_last6m=3, emi_monthly=1, dscr_proxy=0.5), [_f("circular_flow")], 0.1, 500000)["rule_id"] == "P3"
    assert decide(_m(emi_monthly=1000, dscr_proxy=1.0), [_f("circular_flow")], 0.3, 500000)["rule_id"] == "P4"
    assert decide(_m(emi_monthly=1000, foir=0.7), [], 0.1, 500000)["rule_id"] == "P4"
    assert decide(_m(), [_f("window_dressing")], 0.3, 500000)["rule_id"] == "P5"
    assert decide(_m(), [_f("window_dressing", "medium")], 0.1, 500000)["rule_id"] == "P8"  # only high severity refers
    assert decide(_m(), [], 0.3, 500000)["rule_id"] == "P6"
    d = decide(_m(), [], 0.1, 2000000)
    assert (d["decision"], d["rule_id"], d["limit"]) == ("APPROVE", "P7", 1000000.0)
    d = decide(_m(), [], 0.1, 400000)
    assert (d["decision"], d["rule_id"], d["limit"]) == ("APPROVE", "P8", 400000)
    assert decide(_m(), [], POLICY["pd_decline"] - 1e-9, 1)["decision"] != "DECLINE" and decide(_m(), [], POLICY["pd_decline"], 1)["decision"] == "DECLINE"


def test_policy_no_dscr_rule_without_emi():
    assert decide(_m(emi_monthly=0.0, dscr_proxy=0.0), [], 0.05, 100000)["rule_id"] == "P8"


# ---------------------------------------------------------------- audit
def test_audit_chain(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    log.append("statement_ingested", case="C1", rows=3); log.append("policy_decided", case="C1", decision="APPROVE"); log.append("underwriter_approved", actor="u1", case="C1")
    assert log.verify()["valid"] and AuditLog(tmp_path / "a.jsonl").verify()["valid"] and len(log.for_case("C1")) == 3
    bad = [dict(e) for e in log.entries]; bad[1]["data"] = dict(decision="DECLINE")
    r = verify(bad)
    assert not r["valid"] and r["bad_index"] == 1
    assert not verify([log.entries[0], log.entries[2]])["valid"]
    with pytest.raises(ValueError):
        log.append("alert_opened")
