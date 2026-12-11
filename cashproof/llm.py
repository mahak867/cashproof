"""Optional LLM backends (Groq API or a local Hugging Face model) plus redaction and claim parsing.

Nothing here is required: with CASHPROOF_LLM unset, get_llm() returns None and every caller
falls back to deterministic code. torch/transformers are imported only if the local backend is used.
"""
from __future__ import annotations
import json
import os
import re
import time
import urllib.error
import urllib.request

# ------------------------------------------------------------------ redaction
def redact(t: str) -> str:
    """Mask personal identifiers before any text leaves the system. IFSC codes are kept (not personal)."""
    t = str(t)
    t = re.sub(r"\b[A-Z]{5}\d{4}[A-Z]\b", "[PAN]", t)
    t = re.sub(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)", "[PHONE]", t)
    t = re.sub(r"(?<!\d)\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)", "[ID-NUMBER]", t)
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", t)
    t = re.sub(r"[\w.+-]+@([A-Za-z][\w-]*)", r"[UPI]@\1", t)  # UPI handle: keep the bank handle, drop the person part
    t = re.sub(r"(?<![\w])\d{9,18}(?![\w])", "[ACCT]", t)
    return t


# ------------------------------------------------------------------ claim parsing
def parse_claims(text: str):
    """Extract a list of claim dicts from raw model output. Returns (claims, n_malformed)."""
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("[")
    if start < 0:
        return [], 1
    data, end = None, t.rfind("]")
    while end > start:
        try:
            data = json.loads(t[start:end + 1]); break
        except json.JSONDecodeError:
            end = t.rfind("]", start, end)
    bad_tail = 0
    if data is None:  # truncated output: keep the complete top-level objects
        data, depth, s, ins, esc = [], 0, None, False, False
        for i, ch in enumerate(t[start + 1:], start + 1):
            if ins:
                esc = (ch == "\\" and not esc)
                if ch == '"' and not esc:
                    ins = False
                continue
            if ch == '"':
                ins = True
            elif ch == "{":
                s = i if depth == 0 else s; depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and s is not None:
                    try:
                        data.append(json.loads(t[s:i + 1]))
                    except json.JSONDecodeError:
                        data.append(None)
        if not data:
            return [], 1
        bad_tail = 1
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return [], 1
    good, bad = [], bad_tail
    for c in data:
        if isinstance(c, dict) and isinstance(c.get("asserts"), list) and len(c["asserts"]) == 1:
            c["asserts"] = c["asserts"][0]  # small models often wrap asserts in a list
        if (isinstance(c, dict) and isinstance(c.get("asserts"), dict)
                and isinstance(c.get("evidence", []), list) and isinstance(c.get("text", ""), str)):
            c["evidence"] = [str(e) for e in c.get("evidence", [])]
            good.append(c)
        else:
            bad += 1
    return good, bad


def _json_from(text: str):
    """First JSON object or array in a model reply, or None."""
    t = re.sub(r"```(?:json)?", "", text or "")
    for open_, close in (("{", "}"), ("[", "]")):
        a, z = t.find(open_), t.rfind(close)
        if 0 <= a < z:
            try:
                return json.loads(t[a:z + 1])
            except json.JSONDecodeError:
                pass
    return None


# ------------------------------------------------------------------ prompts
CLASSIFY_SYS = ("You label Indian business bank statement narrations. Reply with JSON only: "
                '{"labels": [{"i": <index>, "category": <one allowed category>}]}. '
                "If unsure choose the matching other_* category. Never invent categories.")
CLAIM_SYS = ("You help draft a credit appraisal memo for an MSME loan. Use ONLY the facts given. "
             "Never invent transaction IDs, amounts, dates or counterparties. You do not decide; rules decide.")
CLAIM_HELP = """Output a JSON array of at most 12 claims and nothing else. Each claim: {"text": "<one sentence>", "evidence": ["<txn_id>", ...], "asserts": {...}}
Allowed "asserts" (asserts is ONE object):
- {"kind":"txn","txn_id":ID,"date":"YYYY-MM-DD","amount":NUMBER,"side":"credit"|"debit","counterparty":NAME}  (evidence=[ID])
- {"kind":"aggregate","category":CAT,"side":"credit"|"debit","count":N,"total":NUMBER,"month":"YYYY-MM" (optional)}  (evidence = ALL rows of that category/month)
- {"kind":"monthly_total","month":"YYYY-MM","side":"credit"|"debit","business_only":true|false,"total":NUMBER}  (evidence = all qualifying rows)
- {"kind":"metric","name":METRIC_NAME,"value":NUMBER}  (evidence only for bounce_count, cheque_return_count, bounce_count_last6m: the exact rows)
- {"kind":"redflag","flag":FLAG_KIND}  (evidence: subset of that flag's evidence)
- {"kind":"counterfactual","metric":NAME,"before":NUMBER,"after":NUMBER}  (evidence = removed ids)
- {"kind":"decision","decision":D,"rule_id":R}
Copy IDs, categories and numbers exactly from the context."""


class LLM:
    """Base class: backends implement chat_json; the three tasks are built on it."""
    name = "llm"

    def chat_json(self, system: str, user: str, max_tokens: int = 800, raw: bool = False):  # pragma: no cover - overridden
        raise NotImplementedError

    def classify_batch(self, narrations: list, allowed: list) -> list:
        """One category per (already redacted) narration; unknown or missing -> None."""
        lines = "\n".join(f"{i}: {n}" for i, n in enumerate(narrations))
        out = self.chat_json(CLASSIFY_SYS, f"Allowed categories: {allowed}\nNarrations:\n{lines}", 40 + 24 * len(narrations))
        labels = out.get("labels") if isinstance(out, dict) else out
        res = [None] * len(narrations)
        for it in labels or []:
            try:
                i, c = int(it["i"]), it["category"]
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= i < len(res) and c in allowed:
                res[i] = c
        return res

    def draft_memo_claims(self, context: str):
        """Returns (claims, n_malformed, raw). Claims still go through the deterministic checker."""
        raw = self.chat_json(CLAIM_SYS, context + "\n\n" + CLAIM_HELP, 1400, raw=True)
        claims, bad = parse_claims(raw or "")
        return claims, bad, raw

    def underwriter_questions(self, context: str) -> list:
        """Suggested questions for the underwriter. Text only; these are not checked facts."""
        out = self.chat_json(CLAIM_SYS, context + '\n\nList up to 5 short questions the underwriter should ask the borrower. '
                             'Reply as JSON: {"questions": ["...", ...]}', 400)
        qs = out.get("questions") if isinstance(out, dict) else out
        return [str(q)[:200] for q in (qs or []) if isinstance(q, str)][:5]


class GroqLLM(LLM):
    def __init__(self, key, model=None):
        self.key, self.model = key, model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        self.name = f"groq:{self.model}"

    def chat_json(self, system, user, max_tokens=800, raw=False):
        body = json.dumps(dict(model=self.model, temperature=0, max_tokens=max(max_tokens, 1200),
                               response_format={"type": "json_object"} if not raw else None,
                               reasoning_effort=os.environ.get("CASHPROOF_LLM_EFFORT", "low"),
                               messages=[{"role": "system", "content": system}, {"role": "user", "content": user[:12000]}])).encode()
        for attempt in range(4):  # retry rate limits and transient errors; after that callers use rules
            try:
                req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", body,
                                             {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}",
                                              "User-Agent": "cashproof/0.1"})
                text = json.loads(urllib.request.urlopen(req, timeout=30).read())["choices"][0]["message"]["content"]
                return text if raw else _json_from(text)
            except urllib.error.HTTPError as ex:
                if ex.code not in (429, 500, 502, 503):
                    return None
                time.sleep(min(20, float(ex.headers.get("retry-after") or 2 * (attempt + 1))))
            except Exception:
                time.sleep(1)
        return None


class LocalLLM(LLM):
    """Open-weights instruct model on CPU (greedy). torch/transformers are imported on first use."""

    def __init__(self, model_id=None, threads=4):
        self.model_id = model_id or os.environ.get("CASHPROOF_LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self.name = f"local:{self.model_id}"; self.threads = threads; self._m = None

    def _load(self):
        if self._m is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch.manual_seed(0); torch.set_num_threads(self.threads)
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(self.model_id)
            self._m = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.float32).eval()

    def chat_json(self, system, user, max_tokens=800, raw=False):
        try:
            self._load()
            ids = self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                               add_generation_prompt=True, return_tensors="pt", return_dict=True)
            with self.torch.no_grad():
                out = self._m.generate(**ids, max_new_tokens=min(max_tokens, 700), do_sample=False)
            text = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        except Exception:
            return None
        return text if raw else _json_from(text)


def get_llm():
    """Backend chosen by CASHPROOF_LLM = groq | local | none (default none)."""
    mode = os.environ.get("CASHPROOF_LLM", "none").lower()
    if mode == "groq" and os.environ.get("GROQ_API_KEY"):
        return GroqLLM(os.environ["GROQ_API_KEY"])
    if mode == "local":
        return LocalLLM()
    return None
