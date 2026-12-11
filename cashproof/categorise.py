"""Transaction categoriser: narration rules first, optional LLM for unknowns, then related-party detection."""
from __future__ import annotations
import re

import numpy as np
import pandas as pd

from .schema import CREDIT_CATS, DEBIT_CATS

# (regex on UPPERCASED narration, category, side). First match wins within a side.
RULES = [
    (r"LOAN DISB|DISBURSEMENT", "loan_disbursal", "credit"),
    (r"\bINT\.?\s?PD\b|INTEREST (PAID|CREDIT)", "interest_received", "credit"),
    (r"REFUND|REVERSAL|^REV[-/ ]|CHARGEBACK", "refund_reversal", "credit"),
    (r"CASH DEP|\bCDM\b|BY CASH", "cash_deposit", "credit"),
    (r"^UPI/|^IMPS/|UPI CR|IMPS CR|\bBHIM\b", "sales_upi", "credit"),
    (r"^NEFT|^RTGS|NEFT CR|RTGS CR|INWARD REMITTANCE", "sales_neft_rtgs", "credit"),
    (r"CHQ RTN CHGS|RETURN CHGS|RTN CHG|CHEQUE RETURN CHARGES", "bounce_charge", "debit"),
    (r"I/W CHQ RETURN|CHQ RETURN|INWARD RETURN|FUNDS INSUFFICIENT", "cheque_return", "debit"),
    (r"^ACH D-|\bNACH\b|\bECS DR|\bEMI\b|LOAN (REPAY|INSTAL)|BAJAJ FIN|TATA CAPITAL|LENDINGKART|HDFC BANK LOAN|"
     r"FULLERTON|CLIX CAPITAL|MUTHOOT|ADITYA BIRLA FIN", "emi_loan_repayment", "debit"),
    (r"\bGST\b|GSTN|CBDT|CPIN|CBIC|\bTDS\b|INCOME TAX", "gst_tax", "debit"),
    (r"\bSALARY\b|\bSAL\b|PAYROLL|\bWAGES\b", "salary", "debit"),
    (r"\bRENT\b|\bLEASE\b", "rent", "debit"),
    (r"ELECTRICITY|BESCOM|MSEDCL|TATA POWER|BROADBAND|BSNL|TELEPHONE|WATER BILL|GAS BILL", "utilities", "debit"),
    (r"\bSMS CHGS|\bAMC CHGS|\bATM CHGS|MIN BAL|\bCHARGES\b|\bCHGS\b", "bank_charges", "debit"),
    (r"\bATM WDL|CASH WDL|CASH WITHDRAWAL|SELF CHQ|SELF WDL", "cash_withdrawal", "debit"),
    (r"^UPI/|^IMPS/|^NEFT|^RTGS|^CHQ PAID|^CHQ DR|\bINV\b", "supplier_payment", "debit"),
]
_COMPILED = [(re.compile(p), c, s) for p, c, s in RULES]
# words that appear in many business names and say nothing about who the party is
GENERIC = set("""SHREE SRI SAI MAA JAI NEW ROYAL ANAND OM NATIONAL TRADERS ENTERPRISES DISTRIBUTORS AGENCIES INDUSTRIES
ENGINEERING WORKS FABRICATORS POLYMERS LOGISTICS SOLUTIONS SERVICES CONSULTANTS STORES MART FASHIONS EMPORIUM FOODS AGRO
PRODUCTS MASALA DAIRY KIRANA MEDICALS HARDWARE ELECTRICALS TEXTILES PROVISIONS WHOLESALE RETAIL TRADING GENERAL MOBILES
FURNITURE STATIONERS AUTO PARTS BAKERS SUPPLIERS PACKAGING STEEL CORP CHEMICALS PLASTICS RAW MATERIALS PAPER MILLS METALS
CEMENT DEPOT GRAIN MERCHANTS OIL WIRE PVT LTD LIMITED PRIVATE AND CO COMPANY BROTHERS FAMILY TRUST PROPERTIES ESTATES""".split())
_FLOW_CATS = {"sales_upi", "sales_neft_rtgs", "supplier_payment", "other_credit", "other_debit"}

_CP = [re.compile(p) for p in (
    r"^UPI/(?:CR|DR)/\d+/([^/]+)/",
    r"^IMPS/P2[AM]/\d+/([^/]+)/",
    r"^(?:NEFT|RTGS)[A-Z ]*-[A-Z]{4}0[A-Z0-9]{6}-([^-]+)-",
    r"^CHQ PAID-\d+-(.+)$",
    r"^ACH D- RETURN CHGS-(.+)$",
    r"^ACH D- (.+?)-(?:EMI|\d)",
    r"^NACH DR (.+?) \d+$",
    r"^LOAN DISB (.+)$",
)]


def normalise_name(n: str) -> str:
    n = re.sub(r"\s+", " ", n.upper().strip())
    n = re.sub(r"^M/S\.?\s*|^MS\s+", "", n)
    return n.strip(" .-")


def extract_counterparty(narration: str) -> str:
    """Name of the other party from UPI / NEFT / RTGS / IMPS / ACH narrations, or ''."""
    u = str(narration).upper().strip()
    for rx in _CP:
        m = rx.search(u)
        if m:
            return normalise_name(m.group(1))
    return ""


def _distinctive(name: str) -> set:
    return {t for t in re.findall(r"[A-Z]+", name.upper()) if len(t) >= 3 and t not in GENERIC}


def match_pairs(g: pd.DataFrame, days=7, tol=0.05) -> list:
    """Greedy (credit_index, debit_index) pairs of similar amount within `days` days, one debit per credit."""
    cr, dr = g[g.credit > 0], g[g.debit > 0]
    if cr.empty or dr.empty:
        return []
    dd, da, di = dr.date.values.astype("datetime64[D]").astype(int), dr.debit.values, dr.index.values
    used = np.zeros(len(dr), bool)
    out = []
    for i, cdt, ca in zip(cr.index, cr.date.values.astype("datetime64[D]").astype(int), cr.credit.values):
        ok = ~used & (np.abs(dd - cdt) <= days) & (np.abs(da - ca) <= tol * np.maximum(da, ca))
        if ok.any():
            k = int(np.argmax(ok)); used[k] = True; out.append((i, di[k]))
    return out


def find_related(df: pd.DataFrame, business_name: str, window_days=7, tol=0.05) -> pd.Series:
    """Boolean mask of rows that look like related-party flows: the same party sends and takes back
    similar amounts within a week at least twice, or the party's name shares a distinctive word with the business."""
    mask = pd.Series(False, index=df.index)
    ok = df[(df.counterparty != "") & df.category.isin(_FLOW_CATS)]
    mine = _distinctive(business_name)
    for cp, g in ok.groupby("counterparty"):
        if mine & _distinctive(cp):
            mask[g.index] = True
            continue
        pairs = match_pairs(g, window_days, tol)
        if len(pairs) >= 2:
            mask[[x for p in pairs for x in p]] = True
    return mask


def categorise(df: pd.DataFrame, business_name: str = "", llm=None) -> pd.DataFrame:
    """Add category, counterparty, cat_source. Unknown rows go to the LLM (redacted) if one is given."""
    out = df.copy().reset_index(drop=True)
    nu = out.narration.astype(str).str.upper()
    credit = (out.credit > 0).values
    cat = np.where(credit, "other_credit", "other_debit").astype(object)
    src = np.array(["default"] * len(out), dtype=object)
    done = np.zeros(len(out), bool)
    for rx, c, side in _COMPILED:
        hit = np.fromiter((bool(rx.search(x)) for x in nu), bool, len(nu)) & ~done & (credit if side == "credit" else ~credit)
        cat[hit], src[hit], done[hit] = c, "rule", True
    out["category"], out["cat_source"] = cat, src
    out["counterparty"] = [extract_counterparty(x) for x in out.narration]
    if llm is not None:
        _llm_fill(out, llm)
    rel = find_related(out, business_name)
    out.loc[rel & (out.credit > 0), "category"] = "related_party_in"
    out.loc[rel & (out.debit > 0), "category"] = "related_party_out"
    return out


def _llm_fill(out: pd.DataFrame, llm, batch=40):
    from .llm import redact
    for side, allowed, col in (("credit", CREDIT_CATS, "credit"), ("debit", DEBIT_CATS, "debit")):
        idx = out.index[(out.cat_source == "default") & (out[col] > 0)].tolist()
        for k in range(0, len(idx), batch):
            part = idx[k:k + batch]
            try:
                res = llm.classify_batch([redact(out.narration[i]) for i in part], allowed)
            except Exception:
                res = None
            for i, c in zip(part, res or []):
                if c in allowed and not c.startswith("other_"):  # validated; anything else stays default
                    out.at[i, "category"], out.at[i, "cat_source"] = c, "llm"
