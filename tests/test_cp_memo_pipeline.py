import copy
import io
import json
import urllib.error

import pandas as pd
import pytest

from cashproof import llm as llm_mod
from cashproof.agents import run_pipeline
from cashproof.audit import AuditLog
from cashproof.llm import LLM, GroqLLM, get_llm, parse_claims
from cashproof.memo import Ctx, check_claim, check_memo, draft_memo_template
from cashproof.perturb import perturbations
from cashproof.statement_pdf import render_pdf
from cashproof.synth import inject_tamper


def test_template_claims_all_verify(cases):
    for case in cases:
        ctx = Ctx(case)
        claims = draft_memo_template(case, ctx)
        assert len(claims) >= 20
        bad = [(c["text"], check_claim(c, case, ctx)[1]) for c in claims if not check_claim(c, case, ctx)[0]]
        assert bad == [], case["case_id"]


def test_every_perturbation_is_rejected(cases):
    n = 0
    for case in cases:
        ctx = Ctx(case)
        for c in draft_memo_template(case, ctx):
            for label, p in perturbations(c, case, ctx):
                n += 1
                assert not check_claim(p, case, ctx)[0], (label, c["asserts"])
    assert n > 200


def test_perturbations_cover_every_claim_kind(cases):
    kinds = set()
    for case in cases:
        ctx = Ctx(case)
        for c in draft_memo_template(case, ctx):
            if perturbations(c, case, ctx):
                kinds.add(c["asserts"]["kind"])
    assert kinds == {"txn", "aggregate", "monthly_total", "metric", "redflag", "counterfactual", "decision"}


def test_checker_specific_rejections(cases):
    case = cases[0]; ctx = Ctx(case)
    claims = draft_memo_template(case, ctx)
    agg = next(c for c in claims if c["asserts"]["kind"] == "aggregate")
    incomplete = copy.deepcopy(agg); incomplete["evidence"] = incomplete["evidence"][:-1]; incomplete["asserts"]["count"] -= 1
    incomplete["asserts"]["total"] = round(ctx.idx.loc[incomplete["evidence"]][agg["asserts"]["side"]].sum(), 2)
    ok, why = check_claim(incomplete, case, ctx)
    assert not ok and "incomplete" in why
    for bad in (dict(text="x", evidence=[], asserts={}), dict(text="x", evidence=["B0000-T000001"], asserts={"kind": "magic"}),
                dict(text="x", evidence=[agg["evidence"][0]], asserts={"kind": "aggregate"}), dict(text="x", asserts="not a dict"),
                dict(text="x", evidence=["B0000-T000001", "B0000-T000001"], asserts={"kind": "txn", "txn_id": "B0000-T000001"})):
        assert not check_claim(bad, case, ctx)[0]
    metric = next(c for c in claims if c["asserts"]["kind"] == "metric" and c["asserts"]["name"] == "abb")
    close = copy.deepcopy(metric); close["asserts"]["value"] *= 1.004
    assert check_claim(close, case, ctx)[0]  # within 0.5%
    close["asserts"]["value"] = metric["asserts"]["value"] * 1.02
    assert not check_claim(close, case, ctx)[0]
    unknown = dict(text="x", evidence=[], asserts={"kind": "metric", "name": "profit", "value": 1})
    assert not check_claim(unknown, case, ctx)[0]


def test_pipeline_end_to_end_rules_only(cases):
    for case in cases:
        assert case["engine"] == "rules-only" and case["policy"]["decision"] in ("APPROVE", "REFER", "DECLINE")
        assert case["memo"]["summary"]["rejected"] == 0 and case["memo"]["rejected"] == []
        assert all(c["verdict"]["ok"] for c in case["memo"]["claims"])
        assert case["memo"]["verified_text"].count("Policy decision") == 1 and case["case_id"].startswith("CP-")
        assert [s["span"] for s in case["trace"]] == ["parser_agent", "integrity_agent", "categoriser_agent", "cashflow_analyst", "redflag_agent",
                                                       "risk_agent", "policy_engine", "memo_writer", "claim_checker"]
        assert 0 <= case["score"]["pd"] <= 1 and case["audit"][-1]["event"] == "claim_checked"
        json.dumps(case, default=str)


def test_pipeline_flags_match_profiles(cases):
    by = {}
    for case in cases:
        by[case["business"]["name"]] = {f["kind"] for f in case["flags"]}
    kinds = set().union(*by.values())
    assert {"circular_flow", "window_dressing"} <= kinds


def test_pipeline_counterfactual_for_round_trips(cases):
    circ = next(c for c in cases if any(f["kind"] == "circular_flow" for f in c["flags"]))
    cf = circ["score"]["counterfactuals"][0]
    assert cf["after"] < cf["before"] and cf["removed"]
    assert any(c["asserts"]["kind"] == "counterfactual" for c in circ["memo"]["claims"])


def test_tampered_statement_is_declined(synth_small):
    tx, biz = synth_small
    b = biz.iloc[2]; g = tx[tx.business_id == b.business_id].drop(columns=["business_id"]).reset_index(drop=True)
    case = run_pipeline(inject_tamper(g, "edit_amount", seed=3), b["name"], b.requested_amount, b.opening_balance)
    assert case["policy"]["decision"] == "DECLINE" and case["policy"]["rule_id"] == "P1"
    assert any(f["kind"] == "tamper" for f in case["flags"])


def test_pipeline_from_pdf_bytes_and_csv(tmp_path, synth_small):
    tx, biz = synth_small
    b = biz.iloc[1]; g = tx[tx.business_id == b.business_id].reset_index(drop=True)
    render_pdf(g, b, tmp_path / "s.pdf")
    from_pdf = run_pipeline((tmp_path / "s.pdf").read_bytes(), b["name"], b.requested_amount)
    assert from_pdf["meta"]["format"] == "pdf" and from_pdf["integrity"]["ok"] and from_pdf["memo"]["summary"]["rejected"] == 0
    csv = g[["date", "narration", "ref", "debit", "credit", "balance"]].assign(date=g.date.dt.strftime("%d-%m-%Y")).to_csv(index=False)
    from_csv = run_pipeline(csv.encode(), b["name"], b.requested_amount, filename="x.csv")
    assert from_csv["case_id"] == from_pdf["case_id"] and from_csv["policy"] == from_pdf["policy"]


def test_shared_audit_log_verifies(synth_small):
    tx, biz = synth_small
    log = AuditLog()
    for i in (0, 1):
        b = biz.iloc[i]; run_pipeline(tx[tx.business_id == b.business_id].drop(columns=["business_id"]), b["name"], b.requested_amount, audit=log)
    assert len(log.entries) == 10 and log.verify()["valid"]
    log.append("underwriter_approved", actor="u1", case=log.entries[0]["case"])
    assert log.verify()["valid"]


# ---------------------------------------------------------------- LLM paths (fake backends, no network)
class ScriptedLLM(LLM):
    name = "scripted"

    def __init__(self, claims_json, questions=None): self.claims_json, self.questions = claims_json, questions or []

    def chat_json(self, system, user, max_tokens=800, raw=False):
        if "questions" in user and "short questions" in user:
            return dict(questions=self.questions)
        return self.claims_json if raw else None


def test_llm_garbage_claims_are_dropped_and_template_fills_in(synth_small):
    tx, biz = synth_small
    b = biz.iloc[0]; g = tx[tx.business_id == b.business_id].drop(columns=["business_id"])
    good = {"text": "Average bank balance is very high", "evidence": [], "asserts": {"kind": "metric", "name": "abb", "value": 1}}
    invented = {"text": "Big cash deposit", "evidence": ["B0000-T999999"], "asserts": {"kind": "txn", "txn_id": "B0000-T999999", "date": "2026-01-01", "amount": 5, "side": "credit"}}
    case = run_pipeline(g, b["name"], b.requested_amount, llm=ScriptedLLM(json.dumps([good, invented]), ["Why did EMI bounce?"]))
    m = case["memo"]
    assert case["engine"] == "scripted" and m["source_counts"]["llm"] == dict(total=2, verified=0)
    assert m["source_counts"]["template"]["verified"] == m["source_counts"]["template"]["total"] > 10
    assert len(m["rejected"]) == 2 and "Average bank balance is very high" not in m["verified_text"]
    assert "AI suggestion (not a checked fact): Why did EMI bounce?" in m["verified_text"] and case["questions"] == ["Why did EMI bounce?"]


def test_llm_verified_claims_are_rendered_from_asserts_not_model_text(synth_small):
    tx, biz = synth_small
    b = biz.iloc[0]; g = tx[tx.business_id == b.business_id].drop(columns=["business_id"])
    base = run_pipeline(g, b["name"], b.requested_amount)
    abb = base["metrics"]["abb"]
    claims = [{"text": "Wonderful business with a stellar balance", "evidence": [], "asserts": {"kind": "metric", "name": "abb", "value": abb}}]
    claims += [dict(c) for c in draft_memo_template(base)[:12]]  # >50% verified, so no template top-up
    case = run_pipeline(g, b["name"], b.requested_amount, llm=ScriptedLLM(json.dumps(claims)))
    assert "stellar" not in case["memo"]["verified_text"] and "Average bank balance (ABB)" in case["memo"]["verified_text"]
    assert set(case["memo"]["source_counts"]) == {"llm"}  # at least half verified, so no template top-up


def test_parse_claims_robustness():
    good = '{"text": "t", "evidence": ["T1"], "asserts": {"kind": "metric", "name": "abb", "value": 1}}'
    assert parse_claims("[" + good + "]") == (json.loads("[" + good + "]"), 0)
    c, bad = parse_claims("Here:\n```json\n[" + good + "," + good + "]\n```\nDone [x].")
    assert len(c) == 2 and bad == 0
    c, bad = parse_claims("[" + good + ', {"text": "cut off", "evid')
    assert len(c) == 1 and bad == 1
    assert parse_claims("I cannot help with that.") == ([], 1)
    c, bad = parse_claims('[1, {"text": "no asserts"}, ' + good + "]")
    assert len(c) == 1 and bad == 2
    c, bad = parse_claims('[{"text": "t", "evidence": ["T1"], "asserts": [{"kind": "metric"}]}]')
    assert bad == 0 and c[0]["asserts"]["kind"] == "metric"
    assert parse_claims("") == ([], 1)


class Resp:
    def __init__(self, body): self.body = body
    def read(self): return json.dumps(self.body).encode()


def _groq_reply(content): return Resp({"choices": [{"message": {"content": content}}]})


def test_groq_client_retries_then_parses(monkeypatch):
    calls = []

    def fake(req, timeout=0):
        calls.append(json.loads(req.data)["model"])
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "rate", {"retry-after": "0"}, io.BytesIO(b""))
        return _groq_reply('{"labels": [{"i": 0, "category": "sales_upi"}, {"i": 1, "category": "made_up"}]}')
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    out = GroqLLM("k", "m").classify_batch(["a", "b"], ["sales_upi", "salary"])
    assert out == ["sales_upi", None] and len(calls) == 2


def test_groq_client_gives_up_quietly(monkeypatch):
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("no network")))
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    assert GroqLLM("k").chat_json("s", "u") is None
    assert GroqLLM("k").classify_batch(["a"], ["salary"]) == [None]


def test_get_llm_defaults_to_none(monkeypatch):
    monkeypatch.delenv("CASHPROOF_LLM", raising=False)
    assert get_llm() is None
    monkeypatch.setenv("CASHPROOF_LLM", "groq"); monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert get_llm() is None
    monkeypatch.setenv("GROQ_API_KEY", "x"); assert isinstance(get_llm(), GroqLLM)
    monkeypatch.setenv("CASHPROOF_LLM", "local"); assert get_llm().name.startswith("local:")  # loads nothing until used


def test_torch_is_not_imported_by_the_package():
    import subprocess, sys
    code = "import sys, cashproof.agents, cashproof.llm; llm = cashproof.llm.LocalLLM(); assert 'torch' not in sys.modules and 'transformers' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, cwd=str(__import__('pathlib').Path(__file__).parents[1])).returncode == 0


def test_langfuse_export_is_off_without_keys(monkeypatch, cases):
    from cashproof.tracing import langfuse_export
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert langfuse_export(cases[0]) is None
