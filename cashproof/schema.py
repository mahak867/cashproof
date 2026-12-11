"""Shared column names, categories and small type definitions."""
from __future__ import annotations
from typing import TypedDict

BASE_COLS = ["txn_id", "date", "narration", "ref", "debit", "credit", "balance"]
CAT_COLS = ["category", "counterparty", "cat_source"]

CREDIT_CATS = ["sales_upi", "sales_neft_rtgs", "cash_deposit", "loan_disbursal", "interest_received",
               "refund_reversal", "related_party_in", "other_credit"]
DEBIT_CATS = ["supplier_payment", "salary", "rent", "utilities", "gst_tax", "emi_loan_repayment",
              "bounce_charge", "cheque_return", "bank_charges", "cash_withdrawal", "related_party_out",
              "other_debit"]
CATEGORIES = CREDIT_CATS + DEBIT_CATS

# Credits that do not count as turnover from the business's own customers.
NON_BUSINESS_CREDITS = {"loan_disbursal", "related_party_in", "refund_reversal", "interest_received"}
# Debits that are not day-to-day operating cost (used for the DSCR proxy).
NON_OPERATING_DEBITS = {"emi_loan_repayment", "related_party_out", "cash_withdrawal"}


class Claim(TypedDict, total=False):
    text: str
    evidence: list
    asserts: dict
    section: str
    source: str
    verdict: dict


class Flag(TypedDict):
    kind: str
    severity: str  # low | medium | high
    title: str
    detail: str
    evidence: list
    value: float


def side_of(row_debit: float, row_credit: float) -> str:
    return "credit" if row_credit > 0 else "debit"
