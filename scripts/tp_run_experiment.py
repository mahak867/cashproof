"""End-to-end TraceProof prototype experiment. Writes results/ (metrics + example case)."""
import copy, json, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.model_selection import train_test_split

from traceproof.synth import Gen
from traceproof.features import account_features, OWN
from traceproof import detect, explain, report

OUT = Path("results"); OUT.mkdir(exist_ok=True)
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
HARD = len(sys.argv) > 2 and sys.argv[2] == "hard"
TAG = f"{'hard' if HARD else 'easy'}_seed{SEED}"
rng = random.Random(SEED)

t = time.time()
tx, labels, cases = Gen(seed=SEED, hard=HARD).build()
F = account_features(tx, labels.account)
y = labels.set_index("account").loc[F.index, "mule"]
NB = [c for c in F.columns if c.startswith("nb_")]
tr, te = train_test_split(F.index, test_size=0.4, stratify=y, random_state=SEED)
K = int(0.02 * len(te))  # alert budget: analysts review top 2% of accounts

m_own = detect.train(F.loc[tr], y[tr], OWN, SEED)
m_all = detect.train(F.loc[tr], y[tr], OWN + NB, SEED)
s_rule = detect.rule_score(F.loc[te])
s_own = m_own.predict_proba(F.loc[te, OWN])[:, 1]
s_all = m_all.predict_proba(F.loc[te, OWN + NB])[:, 1]
det = {"dataset": dict(accounts=len(F), transactions=len(tx), mule_accounts=int(y.sum()),
                       laundering_txns=int(tx.laundering.sum()), test_accounts=len(te), alert_budget_k=K),
       "rules_baseline": detect.evaluate(y[te], s_rule, K),
       "gbm_own_features": detect.evaluate(y[te], s_own, K),
       "gbm_graph_features": detect.evaluate(y[te], s_all, K)}

# ---- investigation + STR for the top-K alerts ----
order = np.argsort(-s_all)[:K]
alerts = [te[i] for i in order]
packs, drafts, timings = [], [], []
for acc in alerts:
    t0 = time.time()
    sub = explain.flow_subgraph(tx, acc)
    tags = explain.tag_typologies(sub, acc)
    cf = explain.counterfactual(m_all, OWN + NB, tx, acc)
    pack = report.evidence_pack(sub, acc, tags, cf, cf["base"], explain.forward_exits(sub, acc))
    d = report.draft_str(pack, tx)
    timings.append(time.time() - t0)
    packs.append(pack); drafts.append(d)

L = tx.set_index("txn_id")
# tagger agreement with ground-truth typology (true-positive alerts only)
case_of = {}
for _, c in cases.iterrows():
    for a in c.members:
        case_of[a] = c.typology
tp = [p for p in packs if p["account"] in case_of]
expect = {"fan_in": "fan_in", "fan_out": "fan_out", "cycle": "cycle",
          "scatter_gather": None, "exit_chain": "cross_border_exit"}
hit = [expect[case_of[p["account"]]] in p["typologies"] for p in tp if expect[case_of[p["account"]]]]
cf_flip = np.mean([p["counterfactual"]["after"] < 0.5 for p in packs])

# ---- claim-checker evaluation with injected errors (simulated hallucinations) ----
def corrupt(c, kind):
    c = copy.deepcopy(c); a = c["asserts"]
    if kind == "fabricated_id":
        c["evidence"] = c["evidence"][:-1] + ["TXN9999999"]
    elif kind == "no_evidence":
        c["evidence"] = []
    elif kind == "wrong_amount":
        if "amount" in a: a["amount"] = round(a["amount"] * rng.choice([1.1, 0.9, 10]), 2)
        elif "total" in a: a["total"] = round(a["total"] * rng.choice([1.1, 0.9]), 2)
        else: return None
    elif kind == "wrong_count":
        if "count" not in a: return None
        a["count"] += rng.choice([1, 2, -1]) if a["count"] > 1 else 1
    elif kind == "wrong_party":
        if "dst" in a: a["dst"] = "ACC" + f"{rng.randint(0, 4999):05d}"
        elif "account" in a: a["account"] = "ACC" + f"{rng.randint(0, 4999):05d}"
        else: return None
    elif kind == "wrong_time":
        if "ts" not in a: return None
        a["ts"] = a["ts"].replace(a["ts"][11:13], f"{(int(a['ts'][11:13]) + 3) % 24:02d}")
    elif kind == "invented_pattern":
        if a.get("kind") != "typology": return None
        a["tags"] = a["tags"] + [rng.choice([x for x in ["cycle", "fan_in", "fan_out", "cross_border_exit"] if x not in a["tags"]] or ["structuring"])]
    return c

KINDS = ["fabricated_id", "no_evidence", "wrong_amount", "wrong_count", "wrong_party", "wrong_time", "invented_pattern"]
clean_ok, clean_n, caught = 0, 0, {k: [0, 0] for k in KINDS}
for p, d in zip(packs, drafts):
    for c in d:
        ok, _ = report.check_claim(c, L, p); clean_ok += ok; clean_n += 1
        for k in KINDS:
            bad = corrupt(c, k)
            if bad is None: continue
            ok, _ = report.check_claim(bad, L, p)
            caught[k][0] += (not ok); caught[k][1] += 1
chk = {"clean_claims": clean_n, "clean_claims_verified": round(clean_ok / clean_n, 4),
       "false_rejections": clean_n - clean_ok,
       "injected_errors_caught": {k: f"{v[0]}/{v[1]}" for k, v in caught.items()},
       "overall_catch_rate": round(sum(v[0] for v in caught.values()) / sum(v[1] for v in caught.values()), 4)}

inv = {"alerts_investigated": len(packs), "true_positive_alerts": len(tp),
       "typology_tag_accuracy_on_tp": round(float(np.mean(hit)), 3) if hit else None,
       "counterfactual_flips_below_0.5": round(float(cf_flip), 3),
       "median_seconds_per_case_cpu": round(float(np.median(timings)), 3),
       "claims_per_str_median": int(np.median([len(d) for d in drafts]))}

res = {"seed": SEED, "mode": "hard" if HARD else "easy", "detection": det, "investigation": inv, "claim_checker": chk,
       "runtime_s": round(time.time() - t, 1)}
(OUT / f"metrics_{TAG}.json").write_text(json.dumps(res, indent=2))
# example case: first true-positive with an exit
ex = next((p for p, d in zip(packs, drafts) if "cross_border_exit" in p["typologies"]), packs[0])
exd = drafts[packs.index(ex)]
(OUT / f"example_case_{TAG}.json").write_text(json.dumps(
    {"pack": ex, "str_claims": [dict(text=c["text"], evidence=c["evidence"][:6],
                                     verdict=report.check_claim(c, L, ex)[1]) for c in exd]}, indent=2, default=str))
print(json.dumps(res, indent=2))
