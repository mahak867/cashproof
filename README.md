# CashProof

**Bank statement analysis for MSME credit underwriting, using LLM agents on transaction data.**

LLM agents read a small business's bank statement and draft a credit appraisal memo. Before the underwriter sees it, every number and claim in the memo is checked against the statement's own transactions. **AI proposes, rules decide, the underwriter signs off.**

Gen-AI & LLM project-based learning (CS5403), Chennai Institute of Technology. Built on our earlier project [TraceProof](docs/TRACEPROOF_README.md), from which it reuses the evidence-ID claim checker, the hash-chained audit log and the graph cycle detection.

> Status: **core pipeline working** on synthetic data and runs offline. The web dashboard and real-LLM evaluation are next.

## Why

India's MSMEs face a credit gap of about ₹30 lakh crore (SIDBI–CRISIL, 2025). Many have no audited accounts, so lenders judge them from 6–12 months of bank statements. Analysts read these by hand or with fixed-rule tools: slow, inconsistent, and easy to fool with circular transactions or end-of-month window dressing. LLMs can read messy narrations and write good notes, but they also invent numbers, which a lender cannot accept.

## How it works

```
statement (PDF / CSV / XLSX)
  → parser_agent        pdfplumber tables, fuzzy header mapping, Indian number formats
  → integrity_agent     running-balance check: catches edited amounts, deleted rows, altered balances
  → categoriser_agent   regex rules on narrations; an LLM only for unclear ones (personal data masked first);
                        counterparty and related-party detection
  → cashflow_analyst    ABB, monthly business credits, trend, seasonality, EMI/FOIR, DSCR proxy, bounces,
                        cash share, customer concentration, GST regularity, indicative limit
  → redflag_agent       round-tripping, window dressing, cheque/EMI bounces, cash structuring,
                        declining inflows, high leverage, low balance, tamper
  → risk_agent          gradient-boosting probability of default + explanation + transaction counterfactual
  → policy_engine       8 numbered rules, first match wins → APPROVE / REFER / DECLINE + limit
  → memo_writer         LLM (Groq or local Qwen) or template; every claim cites transaction IDs
  → claim_checker       recomputes every amount, count, metric and flag from the cited rows; drops what it can't prove
  → audit               hash-chained, tamper-evident log; optional Langfuse trace
```

The LLM never computes a number and never makes the decision. The memo text shown to the underwriter is rebuilt from the *verified* claim values, not from the model's own sentences.

## Results (synthetic data, Dec 2026)

Every figure comes from `python scripts/run_experiment.py` (about 40 s on CPU, fixed seeds). Data: 1,000 synthetic MSMEs × 12 months, 3.9 lakh transactions, seven behaviour profiles, 17.6% default rate.

| Stage | Result |
|---|---|
| Parser (20 generated PDFs, 7,810 rows) | 100% field accuracy (date, debit, credit, balance, narration) |
| Integrity | 50 / 50 tampered statements caught (3 tamper kinds); 0 false alarms on 1,000 clean statements |
| Categoriser, rules only | 93.1% overall; 99.8% on clear narrations; the ~7% ambiguous narrations need the LLM |
| Red flags | Recall on the matching profile: round-tripping 100%, window dressing 100%, high leverage 100%, cash structuring 97.2%; every stressed business gets at least one flag. No high-severity flag on any healthy or seasonal business (7% get a low-severity bounce flag) |
| Claim checker | 0 false rejections on 1,126 clean claims; 2,388 / 2,388 injected errors caught |
| Latency | median 164 ms per statement (rules only, after parsing) |

Default prediction, 5-fold CV × 3 seeds:

| Model | ROC-AUC | PR-AUC | KS |
|---|---|---|---|
| Hand-built bank scorecard | 0.847 ± 0.041 | 0.656 | 0.598 |
| Logistic regression | 0.865 ± 0.029 | 0.705 | 0.635 |
| Gradient boosting | 0.868 ± 0.029 | 0.694 | 0.621 |

**Honest limitations**
- The data, rules and checker were written by the same team, so the near-perfect parser, integrity and flag scores are optimistic. Nothing has yet been tested on real bank PDFs; layouts from real banks will be harder.
- Gradient boosting beats the scorecard by only +0.021 AUC (won 12 of 15 folds). The scorecard is a strong baseline because the synthetic default label is driven by the same visible behaviours.
- The checker verifies *facts* (amounts, counts, IDs, months, flags), not *relevance* or tone. That is why underwriter sign-off stays mandatory.
- The LLM categoriser and memo writer have not been evaluated yet (`scripts/llm_eval.py`).

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                       # 109 tests, offline
python scripts/make_dataset.py            # synthetic statements → data/synth/
python scripts/run_experiment.py          # all evaluations → results/cp_*.json
```

Analyse one statement:

```python
from cashproof.agents import run_pipeline
case = run_pipeline("data/samples/circular_trader.pdf", business_name="Demo Traders", requested_amount=2_000_000)
print(case["policy"])                 # {'decision': 'REFER', 'rule_id': 'P5', ...}
print(case["memo"]["verified_text"])
```

Sample statements (healthy, circular trader, stressed) are in `data/samples/`.

### Optional LLM

| Backend | Set |
|---|---|
| Groq | `CASHPROOF_LLM=groq`, `GROQ_API_KEY`, optional `GROQ_MODEL` (default `openai/gpt-oss-120b`) |
| Local (CPU) | `CASHPROOF_LLM=local`, `pip install -r requirements-llm.txt`, optional `CASHPROOF_LOCAL_MODEL` (default `Qwen/Qwen2.5-0.5B-Instruct`) |
| None (default) | rules and template only |

Langfuse tracing turns on when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set.

## Layout

```
cashproof/     synth, statement_pdf, parser, integrity, categorise, metrics, redflags,
               score, policy, memo, perturb, llm, agents, tracing, audit
scripts/       make_dataset, run_experiment, llm_eval  (tp_* = original TraceProof experiments)
tests/         test_cp_* (CashProof) + TraceProof tests
docs/          SPEC.md (design), 0th-review deck, TraceProof README
models/        pd_model.joblib (trained default model)
results/       cp_*.json
```

## Team

Mahak Fahad (2104251040529) · Amrit V (210425104069) · CSE
Mentor: Ms C. Sankari, Assistant Professor, CSE

All data is synthetic, and all business and person names are fictional.
