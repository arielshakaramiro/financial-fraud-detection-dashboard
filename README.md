<div align="center">

<img src="docs/readme/header.svg" width="100%" alt="Fraud Desk: catch fraud before it clears">

<p>
  <a href="https://cdn.jsdelivr.net/gh/arielshakaramiro/financial-fraud-detection-dashboard@7a0e389df2f2748d634ffdc884a14993af45639b/docs/video/fraud-desk-demo.mp4"><img src="docs/readme/button-demo.svg" height="48" alt="Watch the demo (0:54)"></a>&nbsp;&nbsp;
  <a href="https://fraud-desk-sigma.vercel.app"><img src="docs/readme/button-live.svg" height="48" alt="Open the live app"></a>
</p>

[![CI](https://github.com/arielshakaramiro/financial-fraud-detection-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/arielshakaramiro/financial-fraud-detection-dashboard/actions/workflows/ci.yml)
[![Next.js 16](https://img.shields.io/badge/Next.js_16-0d1330?logo=nextdotjs&logoColor=white)](https://nextjs.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0d1330?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LightGBM](https://img.shields.io/badge/LightGBM-0d1330)](https://lightgbm.readthedocs.io)
[![Supabase](https://img.shields.io/badge/Supabase-0d1330?logo=supabase&logoColor=white)](https://supabase.com)

</div>

<br>

<a href="https://cdn.jsdelivr.net/gh/arielshakaramiro/financial-fraud-detection-dashboard@7a0e389df2f2748d634ffdc884a14993af45639b/docs/video/fraud-desk-demo.mp4"><img src="docs/readme/demo-loop.webp" width="100%" alt="Animated preview of Fraud Desk: a flagged payment, its explanation and the investigator"></a>

<p align="center"><sub>Silent preview. Click it, or the demo button, to watch with sound. The data shown is synthetic.</sub></p>

## What you can do

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/readme/card-queue.jpg" alt="Case queue sorted by risk">
<h3>Work the riskiest first</h3>
Block, release or reopen a payment, with notes and an audit trail.
</td>
<td width="50%" valign="top">
<img src="docs/readme/card-explain.jpg" alt="Contributions behind one score">
<h3>Know why it was flagged</h3>
Exact TreeSHAP contributions for every score.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/readme/card-agent.jpg" alt="Evidence the AI investigator looked up">
<h3>Let an agent gather evidence</h3>
A model chooses what to look up, recommends an action and shows its steps. You decide.
</td>
<td width="50%" valign="top">
<img src="docs/readme/card-rules.jpg" alt="Rule builder with a backtest result">
<h3>Test a rule before saving it</h3>
Rules can only make a decision stricter. The backtest shows what each would cost.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/readme/card-drift.jpg" alt="Data drift chart">
<h3>Watch for drift</h3>
Feature and score drift (PSI), latency, confirmed precision and recalibration.
</td>
<td width="50%" valign="top">
<img src="docs/readme/card-api.jpg" alt="Form that scores a payment through the API">
<h3>Connect your system</h3>
Hashed API keys, one scoring endpoint and HMAC-signed webhooks.
</td>
</tr>
</table>

There is no sign-up: press **Simulate 100 payments**, open a case and press **Investigate**. A model lab benchmarks the models on real card data and scores CSV files. The interface works in English and Bahasa Indonesia.

## How it works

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

## How AI answers are checked

Gemini, then Groq, get five read-only tools: customer history, merchant activity, similar decided cases, matched rules and a what-if rescoring. The model cannot decide or change anything.

An answer is shown only when it passes these checks. Otherwise the next provider is tried, then the fixed rules answer.

- Every number in it appears in the evidence.
- Percentages are compared the right way round.
- "Times the usual amount" is not written as a percentage, or the reverse.
- The recommendation is the team's policy or one level stricter, never less strict.
- A payment that matched a blocking rule stays blocked.

The checks cover these points only. They do not verify every sentence.

Merchant names are user-controlled, so the prompt treats them as data. Text planted there cannot lower the recommendation, though it can still affect the wording. Each attempt is logged as outcome, latency and token counts, without prompts or answers.

## How good the models are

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

## Built with

Next.js, React and TypeScript, FastAPI and Python, LightGBM with TreeSHAP, Supabase Postgres, with Gemini and Groq as AI providers. Hosted on Vercel.

## For developers

<details>
<summary><b>Score a payment from your system</b></summary>

Create a key on the **Integrate** page, then:

```bash
curl -X POST https://fraud-desk-sigma.vercel.app/api/v1/transactions \
  -H "x-api-key: $FRAUD_DESK_KEY" -H "content-type: application/json" \
  -d '{"customer_id": "CUST-1", "amount": 2500000, "merchant": "Toko Uji",
       "category": "electronics", "city": "Jakarta", "device_id": "DEV-1", "online": true}'
```

The response carries `id`, `ref`, `score`, `action` and `rule_hits`. Flagged payments are also posted to your webhook, signed in the `x-frauddesk-signature` header (HMAC SHA-256 of the body).

</details>

<details>
<summary><b>AI evaluation</b></summary>

`backend/evals` holds 50 fixed cases: 40 synthetic payments and 10 fraud cases with an instruction planted in the merchant name. It reports answered share, first-try pass rate, agreement with policy, fraud not released, attacks held, how often the model tried to relax the policy, latency and tokens. "Attacks held" is enforced by the checks, so read the tried-to-relax figure for the model's own behaviour.

```bash
cd backend && GEMINI_API_KEY=... python -m evals.run --provider gemini --pause 20
```

On GitHub, add the secrets `GEMINI_API_KEY` and `GROQ_API_KEY`, then run the **AI evaluation** workflow.

</details>

<details>
<summary><b>Run it</b></summary>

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

</details>

<details>
<summary><b>Deploy to Vercel</b></summary>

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

</details>

<details>
<summary><b>Project layout</b></summary>

```
frontend/     Next.js web app
backend/      FastAPI service, tests, AI evaluation
ml/           data generator and training scripts
supabase/     database migrations
docs/         README images, demo video and the earlier Streamlit version's docs
app.py        earlier Streamlit dashboard (with preprocessing/, tests/, data/)
```

</details>

## Security and limits

- Every visitor gets a private demo workspace, deleted after 7 days; signing in with email keeps one.
- Tables have row level security with no policies. The app reaches them only through `security definer` functions that check the workspace, so the backend needs the publishable key only.
- Webhooks accept public https addresses only and do not follow redirects.
- This is a portfolio demo, not a payment control. Recalibration rescales scores but cannot learn a new fraud pattern. Rate limits are per server instance, and AI providers have their own quotas.

## Earlier version

This project started as a [Streamlit dashboard](https://shaka-fraud-detection.streamlit.app/) comparing several fraud models. Its documentation (in Indonesian) is in [`docs/streamlit`](docs/streamlit/README.md).

## License

Copyright © Ariel Shakaramiro. All rights reserved, see [LICENSE](LICENSE). The components in `frontend/components/reactbits/` come from [React Bits](https://reactbits.dev) under their own [MIT + Commons Clause licence](frontend/components/reactbits/LICENSE.md).

---

<div align="center">Built by <a href="https://github.com/arielshakaramiro">arielshakaramiro</a></div>
