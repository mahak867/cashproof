"""Render a normalised statement to a bank-style PDF (fictional bank)."""
from __future__ import annotations
import pandas as pd
from fpdf import FPDF

COLS = [("Date", 22), ("Narration", 92), ("Chq/Ref No", 34), ("Withdrawal (Dr)", 36), ("Deposit (Cr)", 36), ("Balance", 40)]
LINE = 3.3


def inr(x: float, blank_zero=False) -> str:
    """Indian digit grouping: 1,23,456.00"""
    if blank_zero and abs(x) < 0.005:
        return ""
    s = f"{abs(x):.2f}"
    whole, frac = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:]); head = head[:-2]
        whole = ",".join(([head] if head else []) + parts + [tail])
    return ("-" if x < 0 else "") + whole + "." + frac


def render_pdf(txns: pd.DataFrame, business_row, path, opening_balance=None) -> str:
    name = business_row["name"] if hasattr(business_row, "__getitem__") else str(business_row)
    opening = float(business_row["opening_balance"] if opening_balance is None else opening_balance)
    t = txns.reset_index(drop=True)
    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(False)
    pdf.alias_nb_pages()

    def header(first):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 6, "Demo Bank of India - Statement of Account", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8)
        if first:
            pdf.cell(0, 4.5, f"Account Name: {name.upper()}   Account No: XXXXXXXX1234   IFSC: DEMO0000001", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 4.5, f"Statement Period: {t.date.min():%d-%m-%Y} to {t.date.max():%d-%m-%Y}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 4.5, f"Opening Balance: {inr(opening)}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 4.5, f"Closing Balance: {inr(float(t.balance.iloc[-1]))}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)
        pdf.set_font("Helvetica", "B", 7.5)
        x0, y = pdf.l_margin, pdf.get_y()
        x = x0
        for h, w in COLS:
            pdf.rect(x, y, w, 6); pdf.set_xy(x, y + 1); pdf.cell(w, 4, h, align="C"); x += w
        pdf.set_xy(x0, y + 6)
        pdf.set_font("Helvetica", "", 7)

    header(True)
    for _, r in t.iterrows():
        cells = [f"{r.date:%d-%m-%Y}", str(r.narration), str(r.ref or ""), inr(r.debit, True), inr(r.credit, True), inr(r.balance)]
        lines = max(len(pdf.multi_cell(COLS[1][1] - 2, LINE, cells[1], dry_run=True, output="LINES")), 1)
        h = lines * LINE + 1.2
        if pdf.get_y() + h > 200:
            header(False)
        x, y = pdf.l_margin, pdf.get_y()
        for (_, w), txt, al in zip(COLS, cells, "LLLRRR"):
            pdf.rect(x, y, w, h)
            pdf.set_xy(x + 1, y + 0.6)
            pdf.multi_cell(w - 2, LINE, txt, align=al, new_x="LEFT", new_y="TOP")
            x += w
        pdf.set_xy(pdf.l_margin, y + h)
    pdf.set_y(-10); pdf.set_font("Helvetica", "I", 7)
    pdf.cell(0, 4, "Page {nb} - computer generated statement for demonstration only", align="C")
    pdf.output(str(path))
    return str(path)
