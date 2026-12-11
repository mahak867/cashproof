"""Statement parser: PDF (pdfplumber), CSV and XLSX to the normalised transaction table."""
from __future__ import annotations
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import BASE_COLS

# header words (lowercase, punctuation stripped) -> canonical column
ALIASES = {
    "date": ["date", "txn date", "transaction date", "value date", "tran date", "posting date", "trans date"],
    "narration": ["narration", "description", "particulars", "remarks", "transaction remarks", "details",
                  "transaction details", "txn description"],
    "ref": ["chq ref no", "chq no", "cheque no", "ref no", "reference", "ref", "utr", "chq ref", "cheque ref no",
            "reference no", "chequeref no", "chq no ref no"],
    "debit": ["withdrawal dr", "withdrawal", "debit", "dr", "withdrawals", "debit amount", "withdrawal amt", "dr amount"],
    "credit": ["deposit cr", "deposit", "credit", "cr", "deposits", "credit amount", "deposit amt", "cr amount"],
    "balance": ["balance", "closing balance", "running balance", "bal", "available balance"],
    "amount": ["amount", "txn amount", "transaction amount", "amt"],
    "indicator": ["dr cr", "cr dr", "type", "indicator", "txn type", "transaction type", "drcr", "crdr", "debit credit"],
}


def _norm(h) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(h).lower())).strip()


def _map_headers(cols) -> dict:
    """Map each source column to a canonical name (exact alias first, then substring)."""
    out, used = {}, set()
    for stage in ("exact", "partial"):
        for c in cols:
            if c in out:
                continue
            n = _norm(c)
            for canon, al in ALIASES.items():
                if canon in used:
                    continue
                if (n in al) if stage == "exact" else any(a in n for a in al if len(a) > 3):
                    out[c] = canon; used.add(canon); break
    return out


def parse_num(x) -> float:
    """'1,23,456.00' / '(500.00)' / '-12.5' / '1,000 Dr' -> float; blank -> nan."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).strip()
    if s == "" or s.lower() in ("nan", "none", "-"):
        return np.nan
    neg = s.startswith("(") and s.endswith(")")
    s2 = re.sub(r"(?i)(rs\.?|inr|₹)", "", s)
    tail = re.search(r"(?i)\b(dr|cr)\.?$", s2.strip())
    s2 = re.sub(r"(?i)\b(dr|cr)\.?$", "", s2.strip())
    s2 = re.sub(r"[,\s()]", "", s2)
    try:
        v = float(s2)
    except ValueError:
        return np.nan
    if neg:
        v = -abs(v)
    return v


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if iso.any():
        out[iso] = pd.to_datetime(s[iso].str[:10], format="%Y-%m-%d", errors="coerce")
    if (~iso).any():
        r = s[~iso].str.replace("/", "-", regex=False)
        d = pd.to_datetime(r, format="%d-%m-%Y", errors="coerce")
        if d.isna().any():
            d2 = pd.to_datetime(r[d.isna()], format="%d-%b-%Y", errors="coerce")
            d2 = d2.fillna(pd.to_datetime(r[d.isna()], format="%d-%m-%y", errors="coerce"))
            d = d.fillna(d2)
        out[~iso] = d
    return out.dt.normalize()


def _finish(df: pd.DataFrame, prefix: str, warnings: list) -> pd.DataFrame:
    df = df.copy()
    df["date"] = _parse_dates(df["date"])
    bad = df.date.isna()
    if bad.any():
        warnings.append(f"dropped {int(bad.sum())} rows without a parsable date")
        df = df[~bad]
    for c in ("debit", "credit"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).abs().round(2)
    df["balance"] = pd.to_numeric(df["balance"], errors="coerce").round(2)
    df["narration"] = df["narration"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["ref"] = df["ref"].fillna("").astype(str).str.strip().replace({"nan": "", "None": ""})
    df = df.reset_index(drop=True)
    df["txn_id"] = [f"{prefix}-T{i + 1:06d}" for i in range(len(df))]
    return df[BASE_COLS]


def _from_table(raw: pd.DataFrame, prefix, warnings):
    """Find the header row in a raw grid, map columns, derive debit/credit from amount+indicator if needed."""
    hdr = None
    for i in range(min(len(raw), 40)):
        m = _map_headers(list(raw.iloc[i].astype(str)))
        if {"date", "narration"} <= set(m.values()) and len(set(m.values())) >= 4:
            hdr = i; break
    if hdr is None:
        raise ValueError("could not find a header row (need date, narration and amount/balance columns)")
    cols = list(raw.iloc[hdr].astype(str))
    m = _map_headers(cols)
    body = raw.iloc[hdr + 1:].copy(); body.columns = cols
    body = body[[c for c in cols if c in m]].rename(columns=m)
    body = body.loc[:, ~body.columns.duplicated()]
    for c in ("ref", "narration"):
        if c not in body:
            body[c] = ""
    if "amount" in body and "debit" not in body and "credit" not in body:
        amt = body["amount"].map(parse_num)
        if "indicator" in body:
            ind = body["indicator"].astype(str).str.upper().str.strip()
            isdr = ind.str.startswith(("D", "W"))
        else:
            isdr = amt < 0
        body["debit"] = np.where(isdr, amt.abs(), 0.0); body["credit"] = np.where(~isdr, amt.abs(), 0.0)
        body["amount"] = amt
    else:
        for c in ("debit", "credit"):
            body[c] = body[c].map(parse_num) if c in body else 0.0
    if "balance" not in body:
        raise ValueError("no balance column")
    body["balance"] = body["balance"].map(parse_num)
    body = body[body["date"].astype(str).str.strip().ne("") & body["date"].notna()]
    return body


def _merge_continuations(rows: list) -> list:
    """Rows without a date continue the previous row's narration (wrapped text)."""
    out = []
    for r in rows:
        if str(r[0] or "").strip() == "" and out:
            out[-1][1] = (str(out[-1][1] or "") + " " + str(r[1] or "")).strip()
            if str(r[2] or "").strip() and not str(out[-1][2] or "").strip():
                out[-1][2] = r[2]
        else:
            out.append(list(r))
    return out


def _parse_pdf(src, prefix, meta, warnings):
    import pdfplumber
    rows, text0 = [], ""
    with pdfplumber.open(src) as pdf:
        meta["pages"] = len(pdf.pages)
        for pi, page in enumerate(pdf.pages):
            if pi == 0:
                text0 = page.extract_text() or ""
            for tb in page.extract_tables():
                for r in tb:
                    if not r or len(r) < 6:
                        continue
                    r = [("" if c is None else str(c).replace("\n", " ")) for c in r]
                    if _norm(r[0]) == "date":
                        continue
                    rows.append(r[:6])
    rows = _merge_continuations(rows)
    if not rows:
        raise ValueError("no transaction table found in PDF")
    df = pd.DataFrame(rows, columns=["date", "narration", "ref", "debit", "credit", "balance"])
    for c in ("debit", "credit", "balance"):
        df[c] = df[c].map(parse_num)
    m = re.search(r"Opening Balance:?\s*(-?[\d,]+\.\d{2})", text0)
    if m:
        meta["opening_balance"] = parse_num(m.group(1))
    m = re.search(r"Closing Balance:?\s*(-?[\d,]+\.\d{2})", text0)
    if m:
        meta["closing_stated"] = parse_num(m.group(1))
    return df


def parse_statement(src, filename: str | None = None, id_prefix: str = "B0000"):
    """Parse a statement file path, bytes or buffer. Returns (DataFrame, meta)."""
    warnings: list = []
    meta: dict = {"warnings": warnings}
    if isinstance(src, (str, Path)):
        ext = Path(src).suffix.lower(); buf = src
    else:
        data = src if isinstance(src, (bytes, bytearray)) else src.read()
        buf = io.BytesIO(data)
        ext = Path(filename).suffix.lower() if filename else (".pdf" if data[:4] == b"%PDF" else ".xlsx" if data[:2] == b"PK" else ".csv")
    meta["format"] = ext.lstrip(".")
    if ext == ".pdf":
        raw = _parse_pdf(buf, id_prefix, meta, warnings)
        df = _finish(raw, id_prefix, warnings)
    elif ext in (".xlsx", ".xls"):
        df = _finish(_from_table(pd.read_excel(buf, header=None, dtype=str), id_prefix, warnings), id_prefix, warnings)
    elif ext in (".csv", ".txt", ""):
        df = _finish(_from_table(pd.read_csv(buf, header=None, dtype=str, skip_blank_lines=True, on_bad_lines="skip",
                                             engine="python", sep=None), id_prefix, warnings), id_prefix, warnings)
    else:
        raise ValueError(f"unsupported file type {ext}")
    if df.empty:
        raise ValueError("no transactions found")
    if "opening_balance" not in meta:
        r = df.iloc[0]
        meta["opening_balance"] = round(float(r.balance - r.credit + r.debit), 2)
    meta.update(rows=len(df), period_start=str(df.date.min().date()), period_end=str(df.date.max().date()),
                closing_balance=float(df.balance.iloc[-1]))
    return df, meta
