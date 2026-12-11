"""Optional: measure what an LLM adds on top of the deterministic pipeline.
  python scripts/llm_eval.py [n_businesses] [--backend local|groq] [--model ID]
1. Categoriser: accuracy on the ambiguous narrations, rules only vs rules + LLM (redacted narrations, validated labels).
2. Memo drafter: share of the model's claims that the checker verifies, and what it rejects.
Needs requirements-llm.txt for the local backend, or GROQ_API_KEY for groq. Writes results/cp_llm_eval.json.
`--dry-run` uses a trivial stand-in model to test the plumbing and writes nothing."""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import pandas as pd

from cashproof.agents import _llm_context, run_pipeline
from cashproof.categorise import categorise
from cashproof.llm import LLM, GroqLLM, LocalLLM
from cashproof.memo import Ctx, check_memo
from cashproof.synth import generate


class Stub(LLM):
    """Plumbing test only: calls everything 'sales_upi' / 'supplier_payment'; drafts no claims."""
    name = "stub"

    def chat_json(self, system, user, max_tokens=800, raw=False):
        return "[]" if raw else None

    def classify_batch(self, narrations, allowed):
        return ["sales_upi" if "sales_upi" in allowed else "supplier_payment"] * len(narrations)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=12)
    ap.add_argument("--backend", default=os.environ.get("CASHPROOF_LLM", "local"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        llm = Stub()
    elif a.backend == "groq":
        llm = GroqLLM(os.environ["GROQ_API_KEY"], a.model)
    else:
        llm = LocalLLM(a.model)
    tx, biz = generate(max(a.n * 3, 30), seed=5)
    pick = biz.groupby("profile").head(max(1, a.n // 7 + 1)).head(a.n)
    rows, t0 = [], time.time()
    for _, b in pick.iterrows():
        g = tx[tx.business_id == b.business_id].reset_index(drop=True)
        amb = g.is_ambiguous.values
        base = categorise(g, b["name"]); full = categorise(g, b["name"], llm)
        rows.append(dict(n=int(amb.sum()), rules=int((base.category.values == g.true_category.values)[amb].sum()),
                         llm=int((full.category.values == g.true_category.values)[amb].sum()),
                         clear_rules=int((base.category.values == g.true_category.values)[~amb].sum()),
                         clear_llm=int((full.category.values == g.true_category.values)[~amb].sum()), clear_n=int((~amb).sum())))
    r = pd.DataFrame(rows).sum()
    cat = dict(model=llm.name, businesses=len(pick), ambiguous_rows=int(r.n), accuracy_ambiguous_rules_only=round(r.rules / r.n, 4),
               accuracy_ambiguous_rules_plus_llm=round(r.llm / r.n, 4), accuracy_clear_rows_rules_only=round(r.clear_rules / r.clear_n, 4),
               accuracy_clear_rows_rules_plus_llm=round(r.clear_llm / r.clear_n, 4), seconds=round(time.time() - t0, 1))
    memo_rows, reasons, tot, ok = [], Counter(), 0, 0
    for _, b in pick.head(min(a.n, 8)).iterrows():
        g = tx[tx.business_id == b.business_id].drop(columns=["business_id"])
        case = run_pipeline(g, b["name"], b.requested_amount, b.opening_balance)  # rules-only case supplies the facts
        claims, bad, _ = llm.draft_memo_claims(_llm_context(case, Ctx(case)))
        res, summ = check_memo(claims, case)
        tot += summ["total"] + bad; ok += summ["verified"]
        reasons.update(c["verdict"]["reason"].split(" (")[0] for c in res if not c["verdict"]["ok"])
        memo_rows.append(dict(drafted=len(claims), malformed=bad, verified=summ["verified"]))
    memo = dict(model=llm.name, cases=len(memo_rows), claims_attempted=tot, verified=ok, verified_rate=round(ok / tot, 4) if tot else None,
                rejection_reasons=dict(reasons.most_common(8)))
    out = dict(categoriser=cat, memo=memo)
    print(json.dumps(out, indent=2))
    if not a.dry_run:
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "cp_llm_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
