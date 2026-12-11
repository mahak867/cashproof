"""Optional Langfuse export (OTLP/HTTP JSON). Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to enable."""
from __future__ import annotations
import base64
import json
import os
import secrets
import time
import urllib.request


def _attrs(d: dict) -> list:
    out = []
    for k, v in d.items():
        if isinstance(v, bool):
            out.append(dict(key=k, value=dict(boolValue=v)))
        elif isinstance(v, list):
            out.append(dict(key=k, value=dict(arrayValue=dict(values=[dict(stringValue=str(x)) for x in v]))))
        else:
            out.append(dict(key=k, value=dict(stringValue=v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str))))
    return out


def langfuse_export(case: dict):
    """One root span per case, one child span per agent. Only summaries leave the system, never raw narrations."""
    pk, sk = os.environ.get("LANGFUSE_PUBLIC_KEY"), os.environ.get("LANGFUSE_SECRET_KEY")
    if not (pk and sk):
        return None
    host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
    tid, root = secrets.token_hex(16), secrets.token_hex(8)
    t = time.time_ns() - int(sum(s["ms"] for s in case["trace"]) * 1e6) - 1_000_000
    t0, spans = t, []
    for sp in case["trace"]:
        dur = max(int(sp["ms"] * 1e6), 1_000_000)
        spans.append(dict(traceId=tid, spanId=secrets.token_hex(8), parentSpanId=root, name=sp["span"], kind=1,
                          startTimeUnixNano=str(t), endTimeUnixNano=str(t + dur),
                          attributes=_attrs({"langfuse.observation.input": sp["input"], "langfuse.observation.output": sp["output"]})))
        t += dur
    out = dict(decision=case["policy"]["decision"], rule=case["policy"]["rule_id"], pd=case["score"]["pd"])
    spans.insert(0, dict(traceId=tid, spanId=root, name="credit_case_pipeline", kind=1, startTimeUnixNano=str(t0), endTimeUnixNano=str(t),
                         attributes=_attrs({"langfuse.trace.name": "credit_case_pipeline", "langfuse.trace.output": out,
                                            "langfuse.trace.tags": [case["policy"]["decision"], case["engine"]],
                                            "langfuse.trace.metadata.case_id": case["case_id"]})))
    body = dict(resourceSpans=[dict(resource=dict(attributes=_attrs({"service.name": "cashproof"})),
                                    scopeSpans=[dict(scope=dict(name="cashproof"), spans=spans)])])
    try:
        req = urllib.request.Request(host + "/api/public/otel/v1/traces", json.dumps(body, default=str).encode(),
                                     {"Content-Type": "application/json", "User-Agent": "cashproof/0.1",
                                      "Authorization": "Basic " + base64.b64encode(f"{pk}:{sk}".encode()).decode()})
        urllib.request.urlopen(req, timeout=8)
        pid = os.environ.get("LANGFUSE_PROJECT_ID")
        return f"{host}/project/{pid}/traces/{tid}" if pid else f"{host} trace {tid}"
    except Exception as e:  # observability never blocks a case
        return f"export failed: {str(e)[:120]}"
