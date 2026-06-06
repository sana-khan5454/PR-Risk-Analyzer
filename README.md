# PR Risk Analyzer

Multi-agent agentic AI system that evaluates GitHub pull requests before merge, scores risk using LLM analysis, retrieves similar historical regressions via RAG, and delivers structured Slack alerts.

## Tech Stack
- Python, FastAPI, sentence-transformers, FAISS
- n8n (workflow orchestration)
- GitHub Webhooks API
- OpenAI / Claude API (LLM scoring)
- Slack Webhook (alerting)
- Dataset: GitHub Commit Messages Dataset (Kaggle)
  https://www.kaggle.com/datasets/dhruvildave/github-commit-messages-dataset

## Dataset Setup
1. Download `raw_commits.csv` from the Kaggle link above
2. Place it in the `data/` folder
3. Run the filter script to generate your risky PR library:

```bash
python data/filter_risky_prs.py
```

This filters roughly 48k commits down to 50 historically risky PR entries and saves them to `incidents/risky_prs.json`.

## Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the FAISS vector index

```bash
python vector_store/build_pr_index.py
```

### 3. Start the FastAPI server

```bash
uvicorn api.main:app --reload --port 8001
```

### 4. Verify the API is working

Open in browser:

```text
http://localhost:8001/health
http://localhost:8001/docs
```

Test `/similar-prs` in Swagger UI or Postman:

```text
POST http://localhost:8001/similar-prs
Body: {"pr_description": "your PR description here"}
```

### 5. Start n8n

```bash
docker run -it --rm \
  -p 5678:5678 \
  -v ~/.n8n:/home/node/.n8n \
  n8nio/n8n
```

Open: http://localhost:5678

### 6. Expose n8n to GitHub using ngrok

```bash
ngrok http 5678
```

Copy the HTTPS URL and paste into your GitHub repo:
Settings -> Webhooks -> Add webhook
- Payload URL: https://xxxx.ngrok.io/webhook/pr-risk
- Content type: application/json
- Trigger: Pull requests only

### 7. Import n8n workflow

In n8n: Settings -> Import workflow -> upload `n8n/workflow.json`

Update your Slack webhook URL and LLM API key in the workflow nodes.

## Verification

| Check | URL | Expected |
|---|---|---|
| Health | GET localhost:8001/health | {"status":"ok"} |
| Swagger | GET localhost:8001/docs | UI with /similar-prs |
| Similar PRs | POST localhost:8001/similar-prs | 2 matched past PRs |
| n8n UI | localhost:5678 | Workflow visible |
| End to end | Open a PR on GitHub | Slack alert received |

## How it works
1. GitHub fires a webhook when a PR is opened
2. n8n receives the payload and fetches the PR diff via GitHub API
3. PR context is sent to an LLM which returns a risk score and recommendation
4. PR description is embedded and matched against 50 historical risky PRs stored in a FAISS vector index (built from Kaggle commit data)
5. The full report is assembled and posted to Slack if risk score > 60
