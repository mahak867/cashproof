"""Generate the synthetic MSME dataset: python scripts/make_dataset.py [n_businesses] [seed]
Writes data/synth/{transactions,businesses}.csv, per-business CSVs, 12 PDFs, and 6 committed demo samples in data/samples/."""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cashproof.statement_pdf import render_pdf
from cashproof.synth import generate

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
OUT, SAMPLES = ROOT / "data" / "synth", ROOT / "data" / "samples"
BANK_COLS = ["txn_id", "date", "narration", "ref", "debit", "credit", "balance"]


def main():
    txns, biz = generate(N, seed=SEED)
    (OUT / "statements").mkdir(parents=True, exist_ok=True); (OUT / "pdf").mkdir(exist_ok=True); SAMPLES.mkdir(parents=True, exist_ok=True)
    txns.to_csv(OUT / "transactions.csv", index=False); biz.to_csv(OUT / "businesses.csv", index=False)
    groups = dict(tuple(txns.groupby("business_id")))
    for bid, g in groups.items():  # what a bank export would look like: no ground truth columns
        g[BANK_COLS].assign(date=g.date.dt.strftime("%d-%m-%Y")).to_csv(OUT / "statements" / f"{bid}.csv", index=False)
    pick = biz.groupby("profile").head(2).head(12)
    for _, b in pick.iterrows():
        render_pdf(groups[b.business_id], b, OUT / "pdf" / f"{b.business_id}_{b.profile}.pdf")
    for prof in ("healthy", "circular_trader", "stressed"):  # committed demo files
        b = biz[(biz.profile == prof) & (biz.defaulted == (1 if prof == "stressed" else 0))].iloc[0]
        g = groups[b.business_id]
        render_pdf(g, b, SAMPLES / f"{prof}.pdf")
        g[BANK_COLS].assign(date=g.date.dt.strftime("%d-%m-%Y")).to_csv(SAMPLES / f"{prof}.csv", index=False)
        print(f"sample {prof}: {b.business_id} {b['name']} requested {b.requested_amount:,.0f} opening {b.opening_balance:,.2f}")
    print(f"{len(txns)} transactions, {len(biz)} businesses, default rate {biz.defaulted.mean():.3f}")
    print(biz.groupby("profile").defaulted.agg(["count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
