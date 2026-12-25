# Fraud Desk: fraud operations with explainable scoring

A web app for running a card fraud queue: score incoming payments, explain each score, let an analyst decide, add rules, watch for drift and connect another system over an API. Next.js frontend, FastAPI backend, Supabase Postgres, deployed to Vercel as one project.

- **Cases:** block, release or reopen, with notes, an audit trail, exact TreeSHAP contributions and an AI investigator.
- **Rules:** conditions on payment fields that can only make a decision stricter, with a backtest on held-out history before saving.
- **Monitoring:** feature and score drift (PSI), scoring latency, analyst-confirmed precision, recalibration from decisions.
- **Integrate:** hashed API keys, a scoring endpoint, HMAC-signed webhooks.
- **Model lab:** the benchmark on real card data, a cost-based threshold page and CSV scoring.
- **AI investigator:** a model picks what to look up, recommends an action and shows its steps.
- **English and Indonesian.**

## Two models

| Model | Data | Used for | Test AP |
|---|---|---|---|
| Operations | 158,550 synthetic payments with readable fields | cases, rules, API | 0.845 |
| Benchmark | 283,726 real ULB card transactions, anonymised | model lab | 0.785 |

The operational payments, merchants, customers and outcomes are **generated** by `ml/synth.py`. The operations model's figures show that it learned the generator's patterns, not how it would perform at a bank. The two models are not comparable with each other.

## Benchmark results

Data is split by time (60% train, 20% validation, 20% test). The threshold is picked on validation.

| Model | Validation AP | Test AP | Test ROC AUC |
|---|---|---|---|
| LightGBM (served) | 0.776 | 0.785 | 0.985 |
| Random Forest | 0.769 | 0.800 | 0.946 |
| Logistic Regression | 0.637 | 0.694 | 0.973 |
| Isolation Forest (no labels) | 0.020 | 0.037 | 0.954 |

At the validated threshold the test period has 50 of 74 frauds caught and 2 false alarms.

These figures are lower than the ones in the Streamlit section below. That section uses a smaller sample with far more fraud in it and random splits.

## Design notes

The API scores trees and computes SHAP values in plain Python, so it ships without LightGBM or NumPy. Tests compare both against LightGBM's own output.

## AI investigator

Gemini, then Groq, get five read-only tools: customer history, merchant activity, similar decided cases, matched rules and a what-if rescoring. The model cannot decide or change anything.

An answer is shown only when it passes these checks, otherwise the fixed rules answer:

- every number in it appears in the evidence,
- the recommendation is the team's policy or one level stricter, never less strict,
- a payment that matched a blocking rule stays blocked.

Merchant names are user-controlled, so the prompt treats them as data and the checks do not depend on the model obeying: text planted there cannot lower the recommendation, though it can still affect the wording. Attempts are logged as outcome, latency and token counts, without prompts or answers.

### Evaluation

`backend/evals` holds 50 fixed cases: 40 synthetic payments and 10 fraud cases with an instruction planted in the merchant name. It reports answered share, first-try pass rate, agreement with policy, fraud not released, attacks held, how often the model tried to relax the policy, latency and tokens. Attacks held is enforced by the checks, so read the tried-to-relax figure and the clean-versus-attacked lines for the model's own behaviour.

```bash
cd backend && GEMINI_API_KEY=... python -m evals.run --provider gemini --pause 20
```

On GitHub, add the secrets `GEMINI_API_KEY` and `GROQ_API_KEY`, then run the **AI evaluation** workflow. The cases are synthetic, so the figures describe behaviour on this generator only.

## Workspaces and security

Every visitor gets a private demo workspace, deleted after 7 days; signing in with email keeps one. All tables have row level security with no policies, and the app reaches them only through `security definer` functions that check the workspace, so the backend needs the publishable key only. Webhooks accept public https addresses, do not follow redirects and are signed.

## Run locally

Needs a Postgres database with the files in `supabase/migrations/` applied in order (on plain Postgres, run `backend/tests/sql/supabase_stub.sql` first).

```bash
cd backend && pip install -r requirements-dev.txt
DATABASE_URL=postgresql://... uvicorn app.main:app --port 8000
cd frontend && npm ci && npm run dev   # http://localhost:3000
```

Tests use the same `DATABASE_URL`: `cd backend && pytest`.

Retrain the models:

```bash
pip install -r ml/requirements.txt
python ml/train.py path/to/creditcard.csv      # benchmark, full ULB CSV
python ml/train_ops.py [labels.csv]            # operations, optionally with exported decisions
```

## Deploy to Vercel

Import the repository and choose the **Services** framework preset; `vercel.json` defines the two services. Apply the migrations to a Supabase project and set:

| Variable | Required | Purpose |
|---|---|---|
| `SUPABASE_URL` | yes | project URL |
| `SUPABASE_KEY` | yes | publishable key |
| `GEMINI_API_KEY` | no | AI investigator (fixed rules answer without it) |
| `GEMINI_MODEL` | no | model name |
| `GROQ_API_KEY` | no | second provider, used when Gemini is missing or fails |
| `GROQ_MODEL` | no | model name, default `openai/gpt-oss-20b` |

For email sign-up, set the Supabase Auth Site URL to the deployed address.

## Limits

A portfolio demo, not a payment control. Operational data is synthetic. Recalibration rescales scores but cannot learn a new fraud pattern; that needs a rule or a retrain. Rate limits are per server instance.

---

The gradient backdrop, blur-in headings, count-up figures and glowing cards come from [React Bits](https://reactbits.dev), vendored in `frontend/components/reactbits/` under its MIT + Commons Clause licence.

The earlier Streamlit dashboard is documented in [`docs/streamlit`](docs/streamlit/README.md).
