"""Measure the unsupported-claim rate of a local open-weights LLM drafter, before and after
the deterministic checker. Usage: python scripts/llm_eval.py [n_alerts] [model_id]"""
import json, os, random, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import numpy as np
from sklearn.model_selection import train_test_split

from traceproof.synth import Gen
from traceproof.features import account_features, OWN
from traceproof import detect, explain, report
from traceproof.llm_draft import LLMDrafter, safe_check, unsupported_mentions

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
MODEL = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 1
SUFFIX = sys.argv[3] if len(sys.argv) > 3 else ""
OUT = Path("results"); OUT.mkdir(exist_ok=True)
random.seed(SEED); np.random.seed(SEED)

tx, labels, cases = Gen(seed=SEED, hard=True).build()
F = account_features(tx, labels.account)
y = labels.set_index("account").loc[F.index, "mule"]
NB = [c for c in F.columns if c.startswith("nb_")]
tr, te = train_test_split(F.index, test_size=0.4, stratify=y, random_state=SEED)
m_all = detect.train(F.loc[tr], y[tr], OWN + NB, SEED)
s_all = m_all.predict_proba(F.loc[te, OWN + NB])[:, 1]
alerts = [te[i] for i in np.argsort(-s_all)[:N]]
L = tx.set_index("txn_id")

drafter = LLMDrafter(MODEL, seed=SEED)
tot = Counter(); reasons = Counter(); kinds = Counter(); kinds_ok = Counter()
narr_m = narr_bad = vtext_m = vtext_bad = 0
examples, times = [], []
t_start = time.time()
for n, acc in enumerate(alerts):
    sub = explain.flow_subgraph(tx, acc)
    tags = explain.tag_typologies(sub, acc)
    cf = explain.counterfactual(m_all, OWN + NB, tx, acc)
    pack = report.evidence_pack(sub, acc, tags, cf, cf["base"], explain.forward_exits(sub, acc))
    t0 = time.time(); d = drafter.draft(pack, L); times.append(time.time() - t0)
    verdicts = []
    tot["malformed"] += d["malformed"]
    for c in d["claims"]:
        ok, why = safe_check(c, L, pack, report.check_claim)
        k = str(c["asserts"].get("kind")); kinds[k] += 1; kinds_ok[k] += ok
        tot["parsed"] += 1; tot["verified"] += ok
        if not ok:
            reasons[why.split(" TXN")[0].split(" ACC")[0]] += 1
        else:  # a verified claim's free text can still state numbers the asserts do not
            m, bad = unsupported_mentions(c.get("text", ""), pack, d["rows"]); vtext_m += m; vtext_bad += len(bad)
        verdicts.append(dict(claim=c, verdict=why))
    m, bad = unsupported_mentions(d["narrative"], pack, d["rows"]); narr_m += m; narr_bad += len(bad)
    if n < 6:
        examples.append(dict(account=acc, typologies=tags, raw_output=d["raw"], claims=verdicts,
                             narrative=d["narrative"], narrative_unsupported=bad))
    print(f"[{n+1}/{N}] {acc} {time.time()-t0:.0f}s parsed={len(d['claims'])} malformed={d['malformed']} "
          f"ok={sum(v['verdict']=='verified' for v in verdicts)} narr_bad={bad}", flush=True)

gen = tot["parsed"] + tot["malformed"]
pct = lambda a, b: round(100 * a / b, 1) if b else None
res = {
    "model": MODEL, "device": "cpu", "decoding": "greedy", "seed": SEED, "mode": "hard", "alerts": N,
    "structured_claims": {
        "generated_incl_malformed": gen, "malformed_json": tot["malformed"], "parsed": tot["parsed"],
        "verified": tot["verified"], "pct_verified_of_generated": pct(tot["verified"], gen),
        "unsupported_rate_before_checker_pct": pct(gen - tot["verified"], gen),
        "unsupported_rate_after_checker_pct": 0.0 if tot["verified"] else None,
        "rejection_reasons": dict(reasons.most_common()),
        "by_kind": {k: f"{kinds_ok[k]}/{v}" for k, v in kinds.most_common()},
        "verified_claim_text_mentions": vtext_m, "verified_claim_text_unsupported_mentions": vtext_bad,
        "verified_claim_text_unsupported_pct": pct(vtext_bad, vtext_m)},
    "free_text_narrative": {
        "id_amount_date_mentions": narr_m, "unsupported_mentions": narr_bad,
        "unsupported_rate_pct": pct(narr_bad, narr_m),
        "note": "raw narrative is not checkable by the checker; after-checker the report keeps only verified claims, "
                "whose free text is scored above (verified_claim_text_*)"},
    "seconds_per_alert_median": round(float(np.median(times)), 1),
    "runtime_s": round(time.time() - t_start, 1)}
(OUT / f"llm_eval{SUFFIX}.json").write_text(json.dumps(res, indent=2))
(OUT / f"llm_examples{SUFFIX}.json").write_text(json.dumps(examples, indent=2, default=str))
print(json.dumps(res, indent=2))
