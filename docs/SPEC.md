# CashProof — build spec (v0.1)

**Problem statement (college Gen-AI PBL):** Bank Statement Analysis for Credit Underwriting of MSMEs Using LLM Agents on Transaction Data.

**One-line pitch:** LLM agents read an MSME's bank statement and write a credit appraisal memo. Every number and claim in the memo is checked against the statement's own transactions before an underwriter sees it. AI proposes, rules decide, the underwriter signs off.

CashProof is built on TraceProof (this repo's history). Reuse, don't rewrite:
- `traceproof/report.py` → evidence-ID claim schema + deterministic `check_claim` (adapt claim kinds).
- `traceproof/llm_draft.py` → `parse_claims`, `safe_check`, `unsupported_mentions`, local HF `LLMDrafter` pattern.
- `traceproof/audit.py` → hash-chained audit log (copy as-is, change EVENTS).
- `traceproof/explain.py` → networkx cycle detection idea for circular trading; greedy counterfactual idea.
- `traceproof/detect.py` → HistGradientBoosting + PR-AUC/precision@k evaluation helpers.
- From sibling project Nyay Setu (`/home/user/setu-builders/backend/app/engine.py`): `llm_intake` Groq client pattern (urllib, JSON mode, retries on 429/5xx, falls back to rules on any error), `validate_llm` (drop anything outside allowed values), `redact` (PII masking before any text leaves), `langfuse_export` (OTLP/HTTP JSON span export, optional via env), and the `span()` trace wrapper in `submit()`. Copy and adapt these; keep the "LLM may only move toward more caution" merge principle.

All LLM use is optional. With no key/model configured, every agent falls back to deterministic code and the whole pipeline, tests and CI run offline.

## Package layout (new package `cashproof/`; keep `traceproof/` untouched so old scripts still run)

```
cashproof/
  __init__.py
  schema.py        # Transaction columns, CATEGORIES list, dataclasses/TypedDicts
  synth.py         # synthetic MSME statements + ground-truth labels
  statement_pdf.py # render a statement DataFrame to a bank-style PDF (fpdf2)
  parser.py        # PDF (pdfplumber) / CSV / XLSX → normalised transactions
  integrity.py     # balance-continuity + tamper checks
  categorise.py    # narration rules + optional LLM for unknowns
  metrics.py       # cash-flow analytics
  redflags.py      # circular trading, window dressing, bounces, structuring...
  score.py         # features, GBM default model, rule scorecard baseline, explanation
  policy.py        # deterministic lending policy → APPROVE / REFER / DECLINE + limit
  memo.py          # evidence pack, template memo drafter, claim checker
  llm.py           # backends: groq | local HF | none; parse_claims; redact
  agents.py        # orchestrator with traced spans; run_pipeline(statement) -> case dict
  tracing.py       # langfuse export (optional)
  audit.py         # copied from traceproof, events for underwriting
scripts/
  make_dataset.py      # generate N businesses → data/synth/*.csv (+ a few PDFs)
  run_experiment.py    # parser, categoriser, scorer, checker evaluations → results/*.json
  llm_eval.py          # optional: LLM drafter/categoriser eval with local Qwen
tests/                 # pytest, offline
```

Do not delete TraceProof's files in this pass (a later pass will decide). Do not touch `api/` or `ui/` in this pass.

## Data model

Normalised transaction DataFrame columns (exact names):
`txn_id` (str, `T` + business-local 6 digits, e.g. `B0007-T000123`), `date` (datetime64, day precision), `narration` (str), `ref` (str, may be empty), `debit` (float ≥0), `credit` (float ≥0), `balance` (float), and after categorisation: `category` (str in CATEGORIES), `counterparty` (str, normalised UPPER name or ""), `cat_source` ("rule" | "llm" | "default").

CATEGORIES (credit side / debit side):
- credits: `sales_upi`, `sales_neft_rtgs`, `cash_deposit`, `loan_disbursal`, `interest_received`, `refund_reversal`, `related_party_in`, `other_credit`
- debits: `supplier_payment`, `salary`, `rent`, `utilities`, `gst_tax`, `emi_loan_repayment`, `bounce_charge`, `cheque_return`, `bank_charges`, `cash_withdrawal`, `related_party_out`, `other_debit`

## 1. synth.py — synthetic MSME statements

`generate(n_businesses=400, months=12, seed=0) -> (txns: DataFrame, businesses: DataFrame)`
- `txns` has all normalised columns plus hidden ground truth `business_id`, `true_category`, `true_counterparty`.
- `businesses`: `business_id`, `name` (fake Indian trade names, e.g. "Shree Ganesh Traders"), `sector` (trading, manufacturing, services, retail, food_processing), `profile`, `opening_balance`, `requested_amount`, `defaulted` (0/1 label), `latent_risk`.
- Profiles (mix roughly): `healthy` 40%, `seasonal` 15%, `stressed` 15%, `circular_trader` 10%, `window_dresser` 8%, `cash_heavy` 7%, `over_leveraged` 5%.
  - healthy: steady sales growth, regular GST, salary, 0–1 EMI, rare bounces.
  - seasonal: strong festive/harvest months (Oct–Nov or Mar–Apr), thin months otherwise; still repays.
  - stressed: declining inflows over time, rising cheque returns/ACH bounces (`ACH D- RETURN`, `CHQ RTN CHGS`), balance near zero late in period.
  - circular_trader: a ring of 2–4 related entities (shared counterparties) sending money in and back out within 1–5 days for similar amounts (inflates turnover). Cross-business: ring members can be other businesses in the dataset (so a networkx cycle exists across business statements via counterparty names).
  - window_dresser: large credit(s) in the last 3 days of the statement period (or each quarter end) followed by an equal-ish debit within 3–7 days.
  - cash_heavy: >50% credits as cash deposits, often just under ₹50,000 / ₹2,00,000 thresholds (structuring).
  - over_leveraged: several EMIs (3–5 lenders: BAJAJ FIN, TATA CAP, LENDINGKART, HDFC BANK LOAN, NBFC names), EMI/inflow > 50%.
- Realistic Indian narrations, e.g.
  `UPI/CR/412378965412/RAMESH KIRANA/YESB/ramesh@ybl/Payment`, `NEFT CR-HDFC0001234-SHARMA DISTRIBUTORS-INV 2231`, `RTGS CR-SBIN0004567-...`, `IMPS/P2A/...`, `CASH DEPOSIT BY SELF - BRANCH`, `ACH D- BAJAJ FINANCE LTD-EMI-...`, `NACH DR TATA CAPITAL`, `GST PAYMENT CBDT/CPIN 2510...`, `GIB/GSTN/...`, `SALARY JUL STAFF`, `BY TRANSFER RENT SHOP`, `BESCOM ELECTRICITY`, `CHQ RTN CHGS 000123`, `I/W CHQ RETURN - FUNDS INSUFFICIENT`, `ATM WDL`, `CASH WDL SELF CHQ`, `SMS CHGS`, `INT.PD`, `LOAN DISB LENDINGKART`. Include some messy/ambiguous narrations (~10%) that rules cannot classify, so the LLM path has work to do.
- Running balance consistent: balance_t = balance_{t-1} + credit − debit. Opening balance stored.
- Default label: `defaulted ~ Bernoulli(sigmoid(latent_risk))`, where latent risk rises with bounce rate, EMI burden, declining trend, low ABB vs requested amount, circular share, cash share; plus noise so the problem is learnable but not trivial (target overall default rate 12–20%). Keep label generation honest: risk comes from *behaviour* that is visible in the statement, plus noise.
- `inject_tamper(txns_one_business, kind)` for tests: edit an amount without fixing balances; delete a row; change a balance.

## 2. statement_pdf.py + parser.py

- `render_pdf(txns_one_business, business_row, path)`: bank-like layout with header (bank name "Demo Bank of India" — fictional, account number masked `XXXXXXXX1234`, period, opening balance), table columns `Date | Narration | Chq/Ref No | Withdrawal (Dr) | Deposit (Cr) | Balance`, multi-page, Indian number format `1,23,456.00`, dates `dd-mm-yyyy`. Long narrations wrap.
- `parse_statement(path_or_buffer, filename=None) -> (DataFrame, meta)`: dispatch by extension. CSV/XLSX: fuzzy header mapping (date/txn date/value date; narration/description/particulars/remarks; withdrawal/debit/dr; deposit/credit/cr; balance/closing balance; chq/ref). Also handle a single `amount` column with `Dr/Cr` indicator. PDF: pdfplumber table extraction per page, merge wrapped rows (a row with no date continues the previous narration), parse Indian-formatted numbers. Return meta: rows, period start/end, opening/closing balance, pages, warnings.
- Optional LLM fallback: not required in v0.1. Leave a clear TODO hook.
- Evaluation: on 20 generated PDFs, field-level accuracy vs ground truth (date, amounts, balance exact; narration exact after whitespace normalisation). Target ≥99%.

## 3. integrity.py

`check_integrity(df, opening_balance=None) -> dict(ok, breaks=[{txn_id, expected_balance, stated_balance}], duplicate_refs, date_order_ok, score)`. Detect: running-balance breaks (tolerance ₹1), out-of-order dates, duplicate txn refs, round-number anomalies. A tampered statement must be flagged. This is a deterministic agent; it runs before anything else and its findings become red flags.

## 4. categorise.py

- `RULES`: ordered list of (regex, category, side) on UPPERCASED narration. Side must match (credit rows only get credit categories).
- `extract_counterparty(narration)`: parse UPI (`UPI/CR/<ref>/<NAME>/...`), NEFT/RTGS/IMPS formats, ACH/NACH lender names. Normalise (upper, strip M/S, PVT LTD → keep, collapse spaces).
- Related-party detection: a counterparty that both sends to and receives from the business with similar amounts within 7 days, ≥2 times, OR whose name shares a distinctive token with the business name → recategorise to `related_party_in/out`.
- `categorise(df, business_name, llm=None)`: rules first; unknowns go to `llm.classify_batch(redacted narrations, allowed categories)` if an LLM backend is configured, validated against CATEGORIES and side (invalid → `other_credit`/`other_debit`, `cat_source="default"`). Never send unredacted narration (mask account numbers, phone, PAN `[A-Z]{5}\d{4}[A-Z]`, Aadhaar, UPI handles' local part optional keep).
- Evaluate accuracy vs `true_category`, overall and on the ambiguous subset, rules-only vs rules+LLM.

## 5. metrics.py

`compute_metrics(df, opening_balance, requested_amount=None) -> dict` with, and keep for each metric the list of evidence txn_ids it was computed from where meaningful:
- monthly table: month, credits total/count, debits total/count, business credits (excluding loan_disbursal, related_party_in, refund_reversal, interest), closing balance, min balance, EMI total, bounces.
- `abb` average bank balance: mean of end-of-day balances on days 5, 10, 15, 20, 25 and month-end each month (state the method in a docstring; forward-fill days without txns).
- `avg_monthly_business_credits`, `credit_trend_pct` (slope of business credits via linear fit, as % per month of mean), `seasonality_cv`.
- `emi_monthly` (mean), `emi_lenders` (distinct), `foir` = emi_monthly / avg_monthly_business_credits.
- `dscr_proxy` = (avg monthly business credits − avg monthly operating debits excl. EMI) / emi_monthly (inf if no EMI → cap at 99).
- `bounce_count`, `bounce_months`, `cheque_return_count` (inward returns are the bad ones).
- `cash_deposit_share`, `top5_customer_concentration`, `gst_months_paid` / months, `negative_or_low_balance_days` (balance < 5% of ABB or < 0), `related_party_share` of credits.
- `indicative_limit`: simple banker rule, e.g. min(2 × ABB × 12 / 12 …) — choose and document: `min(0.2 × annual business credits, 4 × ABB)`, rounded down to ₹10,000.

## 6. redflags.py

Each flag: `dict(kind, severity: low|medium|high, title, detail, evidence: [txn_ids], value)`.
- `circular_flow`: in-and-out pairs with same counterparty, amount within 5%, within 7 days; plus cross-business cycles via networkx on the counterparty graph (`detect_cycles(all_statements)` for the dataset-level experiment; for a single statement use the pair rule).
- `window_dressing`: credit ≥ 3× median credit in last 3 days of a month/period reversed by similar debit within 7 days.
- `cheque_bounces` / `emi_bounces`: count ≥2 in any 3-month window → high.
- `cash_structuring`: ≥3 cash deposits in [45,000, 49,999] or [1,90,000, 1,99,999].
- `declining_inflows`: last-3-month business credits < 70% of first-3-month.
- `high_leverage`: foir > 0.5 or ≥3 lenders.
- `tamper`: from integrity.
- `low_balance`: many low-balance days.

## 7. score.py

- `features(df, metrics, flags) -> dict` numeric feature vector (metrics + flag counts/severity).
- Dataset build: for every synthetic business run the deterministic pipeline (no LLM) → feature table + `defaulted` label.
- Models: (a) rule scorecard baseline (points for bounces, foir, dscr, trend, abb vs request — like a hand-built bank scorecard), (b) logistic regression, (c) HistGradientBoostingClassifier. Stratified 5-fold CV over 3 seeds. Report ROC-AUC, PR-AUC, Brier, KS statistic, and approval-rate vs bad-rate at the policy cut-off. Save `results/scoring.json`.
- `explain(model, x)`: top feature contributions via permutation on the single row against the training median (simple, model-agnostic) → list of (feature, value, effect). Plus a transaction-level counterfactual like TraceProof: "excluding the N flagged circular credits, average monthly business credits drop from X to Y" (recompute metrics with those txns removed) — these become memo claims with evidence.
- Persist trained model with joblib to `models/pd_model.joblib` (gitignored? No — small, commit it so the app works offline; keep < 2 MB).

## 8. policy.py — deterministic, numbered rules, first match wins (AI proposes, rules decide)

```
P1 statement tamper detected                         → DECLINE
P2 PD ≥ 0.50                                         → DECLINE
P3 bounces (cheque/EMI) ≥ 3 in last 6 months         → DECLINE
P4 dscr_proxy < 1.25 or foir > 0.6                   → REFER
P5 circular_flow or window_dressing (high severity)  → REFER (underwriter must verify turnover)
P6 PD ≥ 0.25                                         → REFER
P7 requested_amount > indicative_limit               → APPROVE at indicative_limit (counter-offer)
P8 otherwise                                         → APPROVE at requested amount
```
Return `dict(decision, rule_id, reason, limit)`. Thresholds live in one dict `POLICY` at the top. The LLM never decides.

## 9. memo.py — evidence-checked credit memo

Claim schema (same idea as TraceProof): `{"text", "evidence": [txn_ids], "asserts": {...}}`. Kinds:
- `txn` {txn_id, date "YYYY-MM-DD", amount, side "credit"|"debit", counterparty?}
- `aggregate` {category | categories, side, count, total, month? "YYYY-MM"} — checker recomputes from the cited rows: all rows must have that category (and month), count and total must match (₹1).
- `monthly_total` {month, side, business_only: bool, total} — evidence = all qualifying rows of that month.
- `metric` {name, value} — checker recomputes the metric from the case's metrics dict (tolerance 0.5% or 0.01) and requires evidence only for count-type metrics (bounce_count etc.: evidence rows must be exactly those bounce rows).
- `redflag` {kind} — must be a detected flag, and evidence ⊆ that flag's evidence.
- `counterfactual` {metric, before, after} — must match the computed counterfactual.
- `decision` {decision, rule_id} — must match policy output.
`draft_memo_template(case)` → sections: Business overview, Cash-flow summary, Banking conduct (bounces, EMIs), Red flags, Risk score & explanation, Policy decision, Conditions/questions for the underwriter. `check_claim(claim, case)` → (ok, reason). `check_memo(claims, case)` → list with verdicts + summary counts. Rejected claims are dropped from the final memo; the narrative paragraph shown to the underwriter is generated *from verified claims' asserts*, not from model free text.
Error-injection test (like TraceProof): perturb amounts, counts, months, IDs, categories, invent flags; checker must catch 100%; clean template claims must all pass (0 false rejections).

## 10. llm.py

Backends selected by env:
- `CASHPROOF_LLM=groq` + `GROQ_API_KEY` (model env `GROQ_MODEL`, default `openai/gpt-oss-120b`) — port Nyay Setu's urllib client with retries, JSON mode.
- `CASHPROOF_LLM=local` (model env `CASHPROOF_LOCAL_MODEL`, default `Qwen/Qwen2.5-0.5B-Instruct`) — port TraceProof's `LLMDrafter._gen` (transformers, CPU, greedy). Import torch/transformers lazily; not in requirements.txt (put in `requirements-llm.txt`).
- default `none` → `None` backend; callers use deterministic fallbacks.
Interface: `get_llm() -> LLM | None`; `LLM.chat_json(system, user, max_tokens) -> dict|list|None`; `LLM.name`.
Tasks with prompts: `classify_batch(narrations, allowed)`, `draft_memo_claims(case_context)` (JSON claims in memo schema, ≤ 12 claims), `underwriter_questions(case_context)` (list of questions; text only, labelled as AI suggestions, not checked facts).
`redact(text)`: port Nyay Setu's redact + account numbers (`\b\d{9,18}\b` → `[ACCT]`), PAN, IFSC kept (not personal), UPI handle local part → `[UPI]`.
Context sent to the LLM is redacted and limited (metrics, flags, top evidence rows serialised like TraceProof's `serialise`).

## 11. agents.py — orchestrator

`run_pipeline(source, business_name="", requested_amount=None, opening_balance=None, llm=None, now=None) -> case dict`.
`source` = path / bytes / DataFrame. Steps, each wrapped in `span(name, fn, input_summary)` recording ms, input, output summary (Nyay Setu style):
1. `parser_agent` 2. `integrity_agent` 3. `categoriser_agent` (rules + LLM) 4. `cashflow_analyst` 5. `redflag_agent` 6. `risk_agent` (PD + explanation + counterfactual) 7. `policy_engine` (deterministic) 8. `memo_writer` (LLM if available else template; if LLM output yields < 50% verified claims, also add template claims so the memo is never empty — record which claims came from which source) 9. `claim_checker` 10. `audit` (append events) 11. optional `tracing.langfuse_export`.
Case dict: `case_id`, `business`, `meta`, `integrity`, `transactions` (records), `metrics`, `flags`, `score` {pd, model, explanation, counterfactuals}, `policy`, `memo` {claims with verdicts, verified_text, rejected, source counts}, `questions`, `trace`, `engine` (which LLM or "rules-only").
Audit EVENTS: `statement_ingested`, `integrity_checked`, `memo_drafted`, `claim_checked`, `policy_decided`, `underwriter_approved`, `underwriter_rejected`, `underwriter_override`, `kill_switch`.

## 12. scripts/run_experiment.py → results/*.json and a printed summary

1. Parser: 20 PDFs, field accuracy.  2. Integrity: 50 clean + 50 tampered (3 kinds) → detection rate, false alarms.  3. Categoriser: rules-only accuracy overall + ambiguous subset (LLM row filled by llm_eval.py).  4. Red flags: per-profile detection recall and false-positive rate on healthy (e.g. circular_flow recall on circular_trader businesses).  5. Scoring: table baseline vs LR vs GBM (mean ± std).  6. Checker: clean false-rejection rate and injected-error catch rate.  7. Pipeline latency (median ms per statement, rules-only).
Runs in < 3 minutes on CPU with defaults. Seeds fixed.

## 13. Tests (pytest, offline, fast < 60 s total)

synth balance continuity; PDF render→parse round trip; CSV header variants (incl. single amount + Dr/Cr column); integrity catches each tamper kind and passes clean; categoriser on a table of sample narrations; related-party detection; metrics on a tiny hand-made statement with known answers (ABB, bounces, FOIR); each red flag on a crafted mini statement; policy rule order; checker accepts clean claims and rejects each perturbation; parse_claims robustness (reuse TraceProof's tests); run_pipeline end-to-end with llm=None returns a decision and a memo whose claims all verify; audit chain verify.

## Style
Python 3.11+, type hints where cheap, short docstrings, no unnecessary abstraction, pandas vectorised where easy. Plain English in comments and README text; no hype. Keep each module < ~300 lines. Fictional names only (no real bank branding beyond generic lender names in narrations).
