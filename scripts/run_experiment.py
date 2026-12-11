"""CashProof experiments -> results/cp_*.json and a printed summary. Runs on CPU in about a minute.
Usage: python scripts/run_experiment.py [n_businesses]   (uses data/synth if present, else generates)"""
import json
import statistics
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cashproof import score
from cashproof.agents import run_pipeline
from cashproof.integrity import check_integrity
from cashproof.memo import Ctx, check_claim, draft_memo_template
from cashproof.parser import parse_statement
from cashproof.perturb import perturbations
from cashproof.redflags import detect_cycles
from cashproof.statement_pdf import render_pdf
from cashproof.synth import generate, inject_tamper

RES = ROOT / "results"; RES.mkdir(exist_ok=True)
T0 = time.time()


def load(n):
    p = ROOT / "data" / "synth"
    if (p / "transactions.csv").exists() and (p / "businesses.csv").exists():
        tx = pd.read_csv(p / "transactions.csv", dtype={"ref": str, "narration": str, "true_counterparty": str, "business_id": str, "txn_id": str},
                         keep_default_na=False, parse_dates=["date"])
        biz = pd.read_csv(p / "businesses.csv")
        tx["is_ambiguous"] = tx.is_ambiguous.astype(str) == "True"
        return tx, biz
    return generate(n, seed=0)


def dump(name, obj):
    (RES / f"cp_{name}.json").write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _parse_one(g, b, tmp):
    path = Path(tmp) / f"{b.business_id}.pdf"
    render_pdf(g, b, path)
    t = time.perf_counter()
    df, meta = parse_statement(path)
    ms = (time.perf_counter() - t) * 1000
    g = g.reset_index(drop=True)
    if len(df) != len(g):
        return dict(fields=len(g) * 5, ok=0, rows=len(g), parsed=len(df), ms=ms)
    norm = lambda s: s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    ok = dict(date=int((df.date.values == g.date.values).sum()), debit=int((abs(df.debit.values - g.debit.values) < .005).sum()),
              credit=int((abs(df.credit.values - g.credit.values) < .005).sum()), balance=int((abs(df.balance.values - g.balance.values) < .005).sum()),
              narration=int((norm(df.narration).values == norm(g.narration).values).sum()))
    return dict(fields=len(g) * 5, ok=sum(ok.values()), rows=len(g), parsed=len(df), per_field=ok, ms=ms, pages=meta["pages"],
                opening_ok=abs(meta["opening_balance"] - b.opening_balance) < .005)


def exp_parser(groups, biz):
    pick = biz.groupby("profile").head(3).head(20)
    with tempfile.TemporaryDirectory() as tmp:
        res = Parallel(n_jobs=4)(delayed(_parse_one)(groups[b.business_id], b, tmp) for _, b in pick.iterrows())
    f, o = sum(r["fields"] for r in res), sum(r["ok"] for r in res)
    per = {k: round(sum(r["per_field"][k] for r in res if "per_field" in r) / sum(r["rows"] for r in res), 5) for k in ("date", "debit", "credit", "balance", "narration")}
    out = dict(n_pdfs=len(res), rows=sum(r["rows"] for r in res), field_accuracy=round(o / f, 5), per_field_accuracy=per,
               row_count_mismatches=sum(r["rows"] != r["parsed"] for r in res), opening_balance_correct=sum(bool(r.get("opening_ok")) for r in res),
               median_parse_ms=round(statistics.median(r["ms"] for r in res), 1), pages_median=statistics.median(r.get("pages", 0) for r in res))
    dump("parser", out); return out


def exp_integrity(groups, biz):
    kinds = ["edit_amount", "delete_row", "edit_balance"]
    clean_fp = sum(not check_integrity(g.reset_index(drop=True), b.opening_balance, g.balance.iloc[-1])["ok"]
                   for (_, b), g in ((r, groups[r[1].business_id]) for r in biz.iterrows()))
    det = {k: [0, 0] for k in kinds}
    for i in range(50):
        b = biz.iloc[i * 7 % len(biz)]; g = groups[b.business_id].reset_index(drop=True)
        k = kinds[i % 3]
        det[k][1] += 1
        det[k][0] += not check_integrity(inject_tamper(g, k, seed=i), b.opening_balance, g.balance.iloc[-1])["ok"]
    out = dict(clean_statements_checked=len(biz), false_alarms=int(clean_fp), false_alarm_rate=round(clean_fp / len(biz), 4),
               tampered=sum(v[1] for v in det.values()), detected=sum(v[0] for v in det.values()),
               detection_rate=round(sum(v[0] for v in det.values()) / sum(v[1] for v in det.values()), 4),
               by_kind={k: dict(n=v[1], detected=v[0]) for k, v in det.items()},
               note="closing balance from the statement header is used; the deleted row is never the last row")
    dump("integrity", out); return out


def exp_categoriser(tx, results):
    c = pd.concat([r["categorised"] for r in results], ignore_index=True)
    m = tx[["txn_id", "true_category", "is_ambiguous"]].merge(c, on="txn_id")
    hit = m.category == m.true_category
    llm_path = RES / "cp_llm_eval.json"
    out = dict(rows=len(m), rules_only=dict(overall=round(hit.mean(), 4), clear_narrations=round(hit[~m.is_ambiguous].mean(), 4),
                                         ambiguous_subset=round(hit[m.is_ambiguous].mean(), 4)),
               ambiguous_rows=int(m.is_ambiguous.sum()), share_default_source=round(float((m.cat_source == "default").mean()), 4),
               errors_on_clear_rows=m[~hit & ~m.is_ambiguous].groupby(["true_category", "category"]).size().sort_values(ascending=False).head(5).reset_index().astype(str).values.tolist(),
               rules_plus_llm=json.loads(llm_path.read_text()).get("categoriser") if llm_path.exists() else "run scripts/llm_eval.py")
    dump("categoriser", out); return out


def exp_redflags(tx, biz, results):
    fl = {r["business_id"]: {f["kind"]: f for f in r["flags"]} for r in results}
    biz = biz.assign(fl=biz.business_id.map(fl))
    target = {"circular_trader": "circular_flow", "window_dresser": "window_dressing", "cash_heavy": "cash_structuring",
              "over_leveraged": "high_leverage", "stressed": ["declining_inflows", "cheque_bounces", "emi_bounces", "low_balance"]}
    rec = {}
    for prof, kinds in target.items():
        sub = biz[biz.profile == prof]; kinds = [kinds] if isinstance(kinds, str) else kinds
        rec[prof] = dict(n=len(sub), **{k: round(float(sub.fl.map(lambda f: k in f).mean()), 3) for k in kinds},
                         any_target=round(float(sub.fl.map(lambda f: any(k in f for k in kinds)).mean()), 3))
    h = biz[biz.profile.isin(["healthy", "seasonal"])]
    fp = {k: round(float(h.fl.map(lambda f: k in f).mean()), 4) for k in sorted({k for f in h.fl for k in f})}
    # dataset-level cycles over counterparty names
    c = pd.concat([r["categorised"] for r in results], ignore_index=True)
    m = tx[["txn_id", "business_id", "debit", "credit"]].merge(c, on="txn_id")
    names = dict(zip(biz.business_id, biz.name))
    stm = {names[b]: g for b, g in m.groupby("business_id")}
    cycles = detect_cycles(stm)
    in_cycle = {n for cy in cycles for n in cy}
    circ = biz[biz.profile == "circular_trader"]
    out = dict(recall_by_profile=rec, false_positive_rate_healthy_and_seasonal=fp,
               any_high_flag_rate_healthy_and_seasonal=round(float(h.fl.map(lambda f: any(x["severity"] == "high" for x in f.values())).mean()), 4),
               cross_business_cycles=dict(cycles=len(cycles), circular_traders_in_a_cycle=round(float(circ.name.str.upper().isin(in_cycle).mean()), 3),
                                          non_circular_businesses_in_a_cycle=int(biz[biz.profile != "circular_trader"].name.str.upper().isin(in_cycle).sum())))
    dump("redflags", out); return out


def exp_scoring(biz, results):
    X = pd.DataFrame([r["features"] for r in results])[score.FEATURES]; y = biz.defaulted.values
    cv = score.cross_validate(X, y)
    oof = np.array(cv["oof"]["gbm"])
    out = dict(n=len(y), default_rate=round(float(y.mean()), 4), folds="5-fold stratified x 3 seeds", models=cv["summary"],
               cutoff_table_gbm=score.cutoff_table(y, oof), cutoff_table_scorecard_equal_approval=[])
    pts = X.apply(lambda r: score.scorecard_points(r.to_dict()), axis=1).values
    for row in out["cutoff_table_gbm"]:  # scorecard approving the same share of applicants
        ok = pts <= np.quantile(pts, row["approval_rate"]) if row["approval_rate"] < 1 else np.ones(len(y), bool)
        out["cutoff_table_scorecard_equal_approval"].append(dict(approval_rate=round(float(ok.mean()), 3), bad_rate_approved=round(float(y[ok].mean()), 4)))
    bundle = score.train_final(X, y); score.save_model(bundle)
    out["model_file"] = dict(path="models/pd_model.joblib", kb=round(score.MODEL_PATH.stat().st_size / 1024, 1))
    out["gbm_beats_scorecard_auc"] = bool(cv["summary"]["gbm"]["roc_auc"]["mean"] > cv["summary"]["scorecard"]["roc_auc"]["mean"])
    out["paired_gap"] = out["models"].pop("gbm_minus_scorecard_roc_auc")
    dump("scoring", out); return out, bundle


def exp_checker(tx, biz, groups, bundle):
    pick = biz.groupby("profile").head(6).head(40)
    clean_n = clean_bad = 0; inj = {}; lat = []; per_kind = {}; examples = []
    for _, b in pick.iterrows():
        t = time.perf_counter()
        case = run_pipeline(groups[b.business_id].drop(columns=["business_id"]), b["name"], b.requested_amount, b.opening_balance, model=bundle)
        lat.append((time.perf_counter() - t) * 1000)
        ctx = Ctx(case)
        claims = draft_memo_template(case, ctx)
        for c in claims:
            ok, why = check_claim(c, case, ctx)
            clean_n += 1; clean_bad += not ok
            if not ok and len(examples) < 5:
                examples.append(dict(business=b.business_id, claim=c["text"], reason=why))
            for label, p in perturbations(c, case, ctx):
                ok2, _ = check_claim(p, case, ctx)
                s = per_kind.setdefault(label, [0, 0]); s[0] += 1; s[1] += int(not ok2)
    tot = sum(v[0] for v in per_kind.values()); caught = sum(v[1] for v in per_kind.values())
    out = dict(businesses=len(pick), clean_claims=clean_n, false_rejections=clean_bad, false_rejection_rate=round(clean_bad / clean_n, 5),
               injected_errors=tot, caught=caught, catch_rate=round(caught / tot, 5),
               by_perturbation={k: dict(n=v[0], caught=v[1]) for k, v in sorted(per_kind.items())}, false_rejection_examples=examples)
    dump("checker", out)
    lt = dict(pipeline_median_ms=round(statistics.median(lat), 1), pipeline_p90_ms=round(float(np.percentile(lat, 90)), 1), n=len(lat),
              note="DataFrame in, rules-only, includes claim checking; PDF parsing is reported in cp_parser.json")
    dump("latency", lt); return out, lt


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    tx, biz = load(n); print(f"data: {len(tx)} rows, {len(biz)} businesses ({time.time() - T0:.0f}s)")
    groups = {k: g.reset_index(drop=True) for k, g in tx.groupby("business_id")}
    summary = {}
    summary["parser"] = exp_parser(groups, biz); print("parser", summary["parser"]["field_accuracy"], f"{time.time() - T0:.0f}s")
    summary["integrity"] = exp_integrity(groups, biz); print("integrity", summary["integrity"]["detection_rate"], summary["integrity"]["false_alarms"], f"{time.time() - T0:.0f}s")
    results = score.build_table(tx, biz); print(f"pipeline features built ({time.time() - T0:.0f}s)")
    summary["categoriser"] = exp_categoriser(tx, results)
    summary["redflags"] = exp_redflags(tx, biz, results)
    summary["scoring"], bundle = exp_scoring(biz, results)
    summary["checker"], summary["latency"] = exp_checker(tx, biz, groups, bundle)
    summary["seconds"] = round(time.time() - T0, 1)
    dump("summary", summary)
    print(json.dumps(summary, indent=1, default=str)[:6000]); print(f"done in {summary['seconds']}s")


if __name__ == "__main__":
    main()
