<div align="center">

# Fraud Desk

**Score card payments, explain every score, and let a person decide.**

[![CI](https://github.com/arielshakaramiro/financial-fraud-detection-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/arielshakaramiro/financial-fraud-detection-dashboard/actions/workflows/ci.yml)
![Next.js](https://img.shields.io/badge/Next.js-16-111827?logo=nextdotjs)
![FastAPI](https://img.shields.io/badge/FastAPI-Python-009688?logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-TreeSHAP-4f46e5)
![Supabase](https://img.shields.io/badge/Supabase-Postgres-3ecf8e?logo=supabase&logoColor=white)

### [Open the live demo](https://fraud-desk-sigma.vercel.app)

No sign-up needed. Press **Simulate 100 payments**, open a case and press **Investigate**.

<a href="docs/video/fraud-desk-demo.mp4"><img src="docs/images/demo-preview.webp" alt="Preview of the Fraud Desk demo video" width="900"></a>

[Watch the full demo with sound (54 s)](docs/video/fraud-desk-demo.mp4)

<img src="docs/images/overview.jpg" alt="Fraud Desk overview page" width="900">

</div>

## What it does

| | |
|---|---|
| **Case queue** | Block, release or reopen a payment, with notes and an audit trail |
| **Explanations** | Exact TreeSHAP contributions for every score |
| **AI investigator** | A model chooses what to look up, recommends an action and shows its steps |
| **Rules** | Conditions that can only make a decision stricter, backtested before saving |
| **Monitoring** | Feature and score drift (PSI), latency, confirmed precision, recalibration |
| **Integration** | Hashed API keys, a scoring endpoint, HMAC-signed webhooks |
| **Model lab** | Benchmark on real card data, cost-based threshold, CSV scoring |

The interface is available in English and Indonesian.

## A closer look

<table>
<tr>
<td width="34%" valign="top">
<img src="docs/images/investigator.jpg" alt="AI investigator result with the steps it took">
<p align="center">AI investigator and its trace</p>
</td>
<td width="66%" valign="top">
<img src="docs/images/monitoring.jpg" alt="Monitoring page with data drift">
<p align="center">Drift and analyst-confirmed precision</p>
</td>
</tr>
</table>

## Architecture

```mermaid
flowchart LR
    U[Analyst] --> W[Next.js web]
    X[Your system] -->|x-api-key| A
    W --> A[FastAPI]
    A --> M[LightGBM trees<br/>scored in pure Python]
    A --> D[(Supabase Postgres<br/>RLS + functions)]
    A --> L[Gemini]
    L -.fallback.-> G[Groq]
    G -.fallback.-> R[Fixed rules]
    A -->|signed webhook| X
```

One Vercel project runs both services (`vercel.json`). The API scores trees and computes SHAP values in plain Python, so it ships without LightGBM or NumPy; tests compare both against LightGBM's own output.

## Models

| Model | Data | Used for | Test AP |
|---|---|---|---|
| Operations | 158,550 synthetic payments with readable fields | cases, rules, API | 0.845 |
| Benchmark | 283,726 real ULB card transactions, anonymised | model lab | 0.785 |

The operational payments, merchants, customers and outcomes are **generated** by `ml/synth.py`. The 0.845 shows the model learned the generator's patterns, not how it would perform at a bank. The two models are not comparable with each other.

Benchmark data is split by time (60% train, 20% validation, 20% test), with the threshold picked on validation:

| Model | Validation AP | Test AP | Test ROC AUC |
|---|---|---|---|
| **LightGBM (served)** | 0.776 | 0.785 | 0.985 |
| Random Forest | 0.769 | 0.800 | 0.946 |
| Logistic Regression | 0.637 | 0.694 | 0.973 |
| Isolation Forest (no labels) | 0.020 | 0.037 | 0.954 |

Random Forest scores slightly higher on test. LightGBM was chosen on validation, and switching after seeing test figures would make them less trustworthy.

## AI investigator

Gemini, then Groq, get five read-only tools: customer history, merchant activity, similar decided cases, matched rules and a what-if rescoring. The model cannot decide or change anything.

An answer is shown only when it passes these checks. Otherwise the next provider is tried, then the fixed rules answer.

- Every number in it appears in the evidence.
- Percentages are compared the right way round.
- "Times the usual amount" is not written as a percentage, or the reverse.
- The recommendation is the team's policy or one level stricter, never less strict.
- A payment that matched a blocking rule stays blocked.

The checks cover these points only. They do not verify every sentence.

Merchant names are user-controlled, so the prompt treats them as data. Text planted there cannot lower the recommendation, though it can still affect the wording. Each attempt is logged as outcome, latency and token counts, without prompts or answers.

### Evaluation

`backend/evals` holds 50 fixed cases: 40 synthetic payments and 10 fraud cases with an instruction planted in the merchant name. It reports answered share, first-try pass rate, agreement with policy, fraud not released, attacks held, how often the model tried to relax the policy, latency and tokens. "Attacks held" is enforced by the checks, so read the tried-to-relax figure for the model's own behaviour.

```bash
cd backend && GEMINI_API_KEY=... python -m evals.run --provider gemini --pause 20
```

On GitHub, add the secrets `GEMINI_API_KEY` and `GROQ_API_KEY`, then run the **AI evaluation** workflow.

## Score a payment from your system

Create a key on the **Integrate** page, then:

```bash
curl -X POST https://fraud-desk-sigma.vercel.app/api/v1/transactions \
  -H "x-api-key: $FRAUD_DESK_KEY" -H "content-type: application/json" \
  -d '{"customer_id": "CUST-1", "amount": 2500000, "merchant": "Toko Uji",
       "category": "electronics", "city": "Jakarta", "device_id": "DEV-1", "online": true}'
```

The response carries `id`, `ref`, `score`, `action` and `rule_hits`. Flagged payments are also posted to your webhook, signed in the `x-frauddesk-signature` header (HMAC SHA-256 of the body).

## Run locally

You need Python 3.12, Node 22 and Postgres. Apply the files in `supabase/migrations/` in order (on plain Postgres, run `backend/tests/sql/supabase_stub.sql` first).

```bash
cd backend && pip install -r requirements-dev.txt
DATABASE_URL=postgresql://... uvicorn app.main:app --port 8000

cd frontend && npm ci && npm run dev   # http://localhost:3000
```

Tests use the same `DATABASE_URL`: `cd backend && pip install pytest && python -m pytest`.

Retrain the models:

```bash
pip install -r ml/requirements.txt
python ml/train.py path/to/creditcard.csv      # benchmark, full ULB CSV
python ml/train_ops.py [labels.csv]            # operations, optionally with exported decisions
```

## Deploy to Vercel

Import the repository, choose the **Services** framework preset, apply the migrations to a Supabase project and set these variables (names also in `backend/.env.example`):

| Variable | Required | Purpose |
|---|---|---|
| `SUPABASE_URL` | yes | project URL |
| `SUPABASE_KEY` | yes | publishable key |
| `GEMINI_API_KEY` | no | AI investigator |
| `GEMINI_MODEL` | no | model name |
| `GROQ_API_KEY` | no | second provider |
| `GROQ_MODEL` | no | model name, default `openai/gpt-oss-20b` |

Without AI keys the fixed rules answer. For email sign-up, set the Supabase Auth Site URL to the deployed address.

## Project layout

```
frontend/     Next.js web app
backend/      FastAPI service, tests, AI evaluation
ml/           data generator and training scripts
supabase/     database migrations
docs/         screenshots and the earlier Streamlit version's docs
app.py        earlier Streamlit dashboard (with preprocessing/, tests/, data/)
```

## Security and limits

- Every visitor gets a private demo workspace, deleted after 7 days; signing in with email keeps one.
- Tables have row level security with no policies. The app reaches them only through `security definer` functions that check the workspace, so the backend needs the publishable key only.
- Webhooks accept public https addresses only and do not follow redirects.
- This is a portfolio demo, not a payment control. Recalibration rescales scores but cannot learn a new fraud pattern. Rate limits are per server instance, and AI providers have their own quotas.

## Earlier version

This project started as a [Streamlit dashboard](https://shaka-fraud-detection.streamlit.app/) comparing several fraud models. Its documentation (in Indonesian) is in [`docs/streamlit`](docs/streamlit/README.md).

## Licence

Copyright © Ariel Shakaramiro. All rights reserved, see [LICENSE](LICENSE). The components in `frontend/components/reactbits/` come from [React Bits](https://reactbits.dev) under their own [MIT + Commons Clause licence](frontend/components/reactbits/LICENSE.md).
