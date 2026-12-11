"""Orchestrator: statement in, checked credit case out. Every step is a traced span; the LLM is optional."""
from __future__ import annotations
import hashlib
import io
import time
from datetime import datetime

import pandas as pd

from . import categorise as cat, memo, policy, redflags, score, tracing
from .audit import AuditLog
from .integrity import check_integrity
from .llm import redact
from .metrics import compute_metrics
from .parser import parse_statement
from .schema import BASE_COLS


def _records(df: pd.DataFrame) -> list:
    d = df.copy(); d["date"] = d.date.dt.strftime("%Y-%m-%d")
    cols = BASE_COLS + ["category", "counterparty", "cat_source"]
    return d[cols].to_dict("records")


def _llm_context(case: dict, ctx: memo.Ctx) -> str:
    """Redacted, bounded context for the model: metrics, flags, decision inputs and the most relevant rows."""
    m, pack = ctx.metrics, memo.evidence_pack(case, ctx)
    keys = ["n_months", "abb", "avg_monthly_business_credits", "avg_monthly_total_credits", "credit_trend_pct", "foir", "dscr_proxy",
            "bounce_count", "bounce_count_last6m", "cheque_return_count", "cash_deposit_share", "gst_months_paid", "indicative_limit"]
    ids = list(dict.fromkeys(pack["top_credits"][:6] + pack["top_debits"][:6] + [i for f in pack["flags"].values() for i in f[:4]]))
    rows = "\n".join(f"{i}|{r.date:%Y-%m-%d}|{'credit' if r.credit > 0 else 'debit'}|{max(r.credit, r.debit):.2f}|{r.category}|{r.counterparty}"
                     for i, r in ctx.idx.loc[ids].iterrows())
    return redact("Metrics: " + ", ".join(f"{k}={m[k]}" for k in keys) + "\nFlags: "
                  + "; ".join(f"{k}({f['severity']}) evidence={f['evidence'][:6]}" for k, f in ctx.flags.items())
                  + f"\nPolicy decision (fixed): {case['policy']['decision']} rule {case['policy']['rule_id']}"
                  + "\nCounterfactuals: " + str([dict(metric=c['metric'], before=c['before'], after=c['after'], removed=c['removed'][:8]) for c in ctx.cfs])
                  + "\nTransactions (txn_id|date|side|amount|category|counterparty):\n" + rows
                  + f"\nValid months: {m['months']}")


def run_pipeline(source, business_name="", requested_amount=None, opening_balance=None, llm=None, now=None,
                 audit: AuditLog | None = None, filename=None, model=None, id_prefix="B0000") -> dict:
    """source = path, bytes or normalised DataFrame. llm=None runs fully on deterministic code."""
    now = now or datetime.now()
    trace: list = []

    def span(name, fn, inp):
        t0 = time.perf_counter()
        out = fn()
        trace.append(dict(span=name, ms=round((time.perf_counter() - t0) * 1000, 1), input=inp, output=_summ(out)))
        return out

    def _summ(o):
        if isinstance(o, pd.DataFrame):
            return f"{len(o)} rows"
        if isinstance(o, tuple) and o and isinstance(o[0], pd.DataFrame):
            return f"{len(o[0])} rows"
        if isinstance(o, dict):
            return {k: v for k, v in o.items() if isinstance(v, (int, float, str, bool)) and k not in ("reason",)} or "ok"
        return str(o)[:120] if not isinstance(o, list) else f"{len(o)} items"

    def parse():
        if isinstance(source, pd.DataFrame):
            df = source.copy().reset_index(drop=True)
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            if "txn_id" not in df:
                df["txn_id"] = [f"{id_prefix}-T{i + 1:06d}" for i in range(len(df))]
            if "ref" not in df:
                df["ref"] = ""
            op = float(opening_balance) if opening_balance is not None else float(df.balance.iloc[0] - df.credit.iloc[0] + df.debit.iloc[0])
            meta = dict(format="dataframe", rows=len(df), opening_balance=op, warnings=[], period_start=str(df.date.min().date()),
                        period_end=str(df.date.max().date()), closing_balance=float(df.balance.iloc[-1]))
            return df[BASE_COLS], meta
        df, meta = parse_statement(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source, filename, id_prefix)
        if opening_balance is not None:
            meta["opening_balance"] = float(opening_balance)
        return df, meta

    df, meta = span("parser_agent", parse, f"{type(source).__name__} source")
    case_id = "CP-" + hashlib.sha1(pd.util.hash_pandas_object(df[["date", "debit", "credit", "balance"]], index=False).values.tobytes()).hexdigest()[:8].upper()
    log = audit if audit is not None else AuditLog()
    log.append("statement_ingested", case=case_id, rows=len(df), fmt=meta["format"])
    integ = span("integrity_agent", lambda: check_integrity(df, meta["opening_balance"], meta.get("closing_stated")), dict(rows=len(df)))
    log.append("integrity_checked", case=case_id, ok=integ["ok"], breaks=len(integ["breaks"]))
    c = span("categoriser_agent", lambda: cat.categorise(df, business_name, llm), dict(rows=len(df), llm=getattr(llm, "name", "none")))
    m = span("cashflow_analyst", lambda: compute_metrics(c, meta["opening_balance"], requested_amount), dict(rows=len(c)))
    flags = span("redflag_agent", lambda: redflags.detect_flags(c, m, integ), dict(metrics=len(m)))

    def risk():
        f = score.features(c, m, flags)
        bundle = model if model is not None else score.load_model()
        p = score.predict_pd(bundle, f)
        return dict(pd=round(p, 4), model="gradient boosting" if bundle is not None else "rule scorecard (no trained model found)",
                    scorecard_points=score.scorecard_points(f), explanation=score.explain(bundle, f), counterfactuals=score.counterfactuals(c, m, flags))
    sc = span("risk_agent", risk, dict(flags=len(flags)))
    pol = span("policy_engine", lambda: policy.decide(m, flags, sc["pd"], requested_amount), dict(pd=sc["pd"], flags=len(flags)))
    log.append("policy_decided", case=case_id, decision=pol["decision"], rule=pol["rule_id"], pd=sc["pd"])

    case = dict(case_id=case_id, created=now.isoformat(timespec="seconds"),
                business=dict(name=business_name, requested_amount=requested_amount), meta=meta, integrity=integ,
                transactions=_records(c), metrics={k: v for k, v in m.items()}, flags=flags, score=sc, policy=pol,
                engine=getattr(llm, "name", None) or "rules-only")
    ctx = memo.Ctx(case)

    def write_memo():
        claims = memo.draft_memo_template(case, ctx)
        questions, llm_claims = [], []
        if llm is not None:
            lc, bad, _ = llm.draft_memo_claims(_llm_context(case, ctx))
            llm_claims = [dict(x, source="llm", section=memo.section_for(x) if isinstance(x.get("asserts"), dict) else "Cash-flow summary") for x in lc]
            try:
                questions = llm.underwriter_questions(_llm_context(case, ctx))
            except Exception:
                questions = []
        return claims, llm_claims, questions
    claims, llm_claims, questions = span("memo_writer", write_memo, dict(engine=case["engine"]))
    log.append("memo_drafted", case=case_id, template_claims=len(claims), llm_claims=len(llm_claims))

    def check():
        use = llm_claims if llm_claims else claims
        res, summ = memo.check_memo(use, case, ctx)
        if llm_claims and summ["verified"] < 0.5 * max(summ["total"], 1):  # weak model output: add the template claims
            res2, summ2 = memo.check_memo(claims, case, ctx)
            res += res2
            summ = dict(total=summ["total"] + summ2["total"], verified=summ["verified"] + summ2["verified"],
                        rejected=summ["rejected"] + summ2["rejected"], by_source={**summ["by_source"], **summ2["by_source"]})
        return res, summ
    checked, summ = span("claim_checker", check, dict(claims=len(llm_claims) or len(claims)))
    log.append("claim_checked", case=case_id, verified=summ["verified"], rejected=summ["rejected"])
    case["memo"] = memo.assemble_memo(checked, case, ctx, summ, questions)
    case["questions"] = questions
    case["audit"] = log.for_case(case_id)
    case["audit_head"] = log.head
    case["trace"] = trace
    url = tracing.langfuse_export(case)
    if url:
        case["trace_url"] = url
    return case
