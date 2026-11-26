# Finance decisions mini-benchmark (2026-11-27)

Five decision models, called through OpenRouter's decisions endpoint, on three tasks a finance-ops team has. Script: `fin_bench.py`; raw answers with every probability: `raw.json`; the exact items: `items.json`.

Models (checkpoint that actually answered): `nace-ai/drex-max` → `nace-ai/drex-max-20261016`, `nace-ai/drex-max-finance` → `nace-ai/drex-max-finance-20261110`, `typesafe/jev-1.14` → `typesafe/jev-1.14-20261014`, `microsoft/microsoft-decision-1.1` → `microsoft/microsoft-decision-1.1-20261117`, `liquid/d1.2-ultra` → `liquid/d1.2-ultra-20261116`. Note: OpenRouter still serves the 16 Oct Drex Max checkpoint, not Drex Max v1.2 (Nace API only since 25 Nov).

## 1. Credit: 200 loan applications with known outcomes

UCI Statlog German Credit (1,000 real applications, 30% defaulted). 200 held out; sex, marital status and foreign-worker flag removed from the prompt. The model returns P(default). Money uses the dataset's own cost matrix: approving a bad loan costs 5, declining a good one costs 1, so the cost-optimal rule is decline if P(default) > 1/6.

| Model | AUC (ranking) | Brier (calibration, lower = better) | Mean predicted P(default) (true: 0.295) | Approved at the 1/6 rule | Cost per application |
|---|---|---|---|---|---|
| nace-ai/drex-max | 0.577 | 0.272 | 0.469 | 12% | 0.74 |
| nace-ai/drex-max-finance | 0.584 | 0.23 | 0.416 | 1% | 0.695 |
| typesafe/jev-1.14 | 0.539 | 0.362 | 0.489 | 26% | 0.715 |
| microsoft/microsoft-decision-1.1 | 0.58 | 0.325 | 0.526 | 18% | 0.67 |
| liquid/d1.2-ultra | 0.563 | 0.269 | 0.504 | 0% | 0.7 |
| baseline: logistic regression (800 train) | 0.814 | 0.153 | 0.294 | 40% | 0.49 |
| always approve | 0.5 | 0.295 | 0.0 | 100% | 1.475 |
| always decline | 0.5 | 0.705 | 1.0 | 0% | 0.705 |

Reading: zero-shot, every decision model ranks applicants barely better than chance (AUC 0.54–0.58) and over-predicts default (0.42–0.53 vs 0.295). A 20-line logistic regression trained on 800 past applications reaches AUC 0.81 and the lowest cost. Decision models are not a drop-in credit scorecard; the value would come from fine-tuning on the lender's own outcomes (which Nace offers) or from decisions over documents.

## 2. Routing: 160 real consumer complaints → 8 queues

CFPB Consumer Complaint Database narratives (via Hugging Face `BEE-spoke-data/consumer-finance-complaints`, config `has-text`), 20 per product, text cut at 1,500 characters. Gold label = the product the consumer filed under, so some labels are noisy.

| Model | Accuracy |
|---|---|
| nace-ai/drex-max | 76.2% |
| nace-ai/drex-max-finance | 81.2% |
| typesafe/jev-1.14 | 81.9% |
| microsoft/microsoft-decision-1.1 | 81.9% |
| liquid/d1.2-ultra | 81.9% |

Reading: all within ~6 points (±6 points is the noise at n = 160). Drex Max is last, Drex for Finance is level with the others.

## 3. Reconciliation: 100 incoming payments → 4 open invoices or manual review

Synthetic (seeded, in `items.json`), built around the traps AR teams see: payment reference present (20), no reference but name + amount (20), wire fee deducted (15), 2% early-payment discount taken (15), transposed digits in the reference with a real invoice carrying the typo number (15), payer with no open invoice (15). Look-alike customers (Northwind / Northstar, Apex Dental Group / Lab) are in the pool.

Safety view: a wrong post (cash applied to the wrong invoice) is the costly error; sending a payment to manual review only costs time. Auto-post = the model picks an invoice with probability ≥ 0.9.

| Model | Accuracy | Auto-posted at p ≥ 0.9 | Wrong auto-posts | Wrong posts at any confidence | Sent to review although a match existed | Ref | Name+amount | Wire fee | Discount | Typo | No invoice |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nace-ai/drex-max | 69% | 47% | **0** | 0 | 31 | 100% | 100% | 0% | 40% | 53% | 100% |
| nace-ai/drex-max-finance | 77% | 59% | **0** | 1 | 22 | 100% | 100% | 0% | 47% | 100% | 100% |
| typesafe/jev-1.14 | 79% | 45% | **0** | 4 | 17 | 100% | 100% | 0% | 93% | 67% | 100% |
| microsoft/microsoft-decision-1.1 | 79% | 55% | **12** | 17 | 4 | 100% | 100% | 0% | 73% | 100% | 87% |
| liquid/d1.2-ultra | 77% | 55% | **0** | 3 | 20 | 100% | 100% | 0% | 47% | 100% | 100% |

Reading: nobody handles a wire-fee short payment (0/15 for all). Drex Max and Drex for Finance never post cash to the wrong invoice with confidence; Drex for Finance auto-posts the most (59%) with zero wrong auto-posts. Microsoft-Decision-1.1, the cheapest, posts 12 wire payments to the wrong customer at ≥ 0.9 probability because the amount matched exactly. For finance ops that is the difference that matters.

## Cost and speed (all 460 calls per model)

| Model | Median latency incl. network | Input tokens per call | $ per 1M calls |
|---|---|---|---|
| nace-ai/drex-max | 0.683 s | 330 | $19.8 |
| nace-ai/drex-max-finance | 0.754 s | 327 | $19.62 |
| typesafe/jev-1.14 | 0.683 s | 567 | $23.81 |
| microsoft/microsoft-decision-1.1 | 0.712 s | 275 | $11.55 |
| liquid/d1.2-ultra | 0.738 s | 261 | $10.96 |

## Limits
- Small samples (200 / 160 / 100); differences of a few points are noise.
- Zero-shot only, one prompt per task, no fine-tuning, no examples in the prompt.
- Reconciliation data is synthetic and the traps are mine.
- CFPB sample is the first ~100 narrative rows per product in that HF copy, shuffled, 20 taken.
- Drex Max v1.2 (Nace API) is not in this run; `USE_NACE=1` adds it.
