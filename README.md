# Agentic AI Fraud Detection System

A multi-agent fraud detection system that combines a LightGBM machine learning model with LLM-powered reasoning agents, connected to a real-time streaming dashboard.

---

## Why This Matters

Financial fraud causes hundreds of billions in losses every year. Traditional rule-based systems produce too many false positives (blocking legitimate customers) and miss novel fraud patterns. A pure ML model gives a probability score but no explanation. This system takes a different approach:

- **ML + LLM together** — LightGBM catches statistical patterns in transaction data; GPT-4o-mini agents reason about context, edge cases, and combinations of signals that the model can't capture alone.
- **Two independent agents** — a primary analyst and a blind reviewer each analyse the transaction separately. Disagreement triggers escalation to a human, dramatically reducing false negatives.
- **Explainability** — every decision comes with SHAP feature contributions, behavioral flags, and a plain-English explanation, so a human analyst always knows *why* a transaction was blocked.
- **Real-time streaming** — analysts see each pipeline step as it runs, not a spinner followed by a verdict. Early signals (e.g. an ML score of 0.97) are visible immediately.

---

## How It Works

### Pipeline

```
Transaction submitted (POST /analyze)
        |
        v
  [intake_node]        Validates and normalises the transaction
        |
        v
  [evidence_node]      Runs three tools in parallel:
                         - ml_fraud_detector   (LightGBM + SHAP)
                         - behavioral_analyzer  (spending pattern anomalies)
                         - transaction_history  (past activity for this customer)
        |
        v
  [primary_node]       GPT-4o-mini agent reasons over all evidence,
                       calls tools autonomously, produces a FraudDecision
        |
        v  (conditional)
  [review_node]        Second GPT-4o-mini agent independently reviews
   (skipped if         the transaction WITHOUT seeing the primary verdict
    ML < 2% fraud      — blind review protocol prevents anchoring bias
    AND legitimate)
        |
        v
  [synthesis_node]     Merges both verdicts into a final FraudDecision.
                       Disagreement between agents → flag_for_review
        |
        v
  Final decision streamed to frontend via SSE
```

### Streaming Architecture

The API uses a **job queue pattern** so long-running analyses (10–30 s) never hit HTTP timeouts:

1. `POST /analyze` returns a `job_id` immediately
2. The pipeline runs as a background task, emitting events to an in-memory job store after each node
3. `GET /analyze/{job_id}/stream` opens an SSE connection and replays all past events, then streams new ones as they arrive
4. Late-connecting clients never miss events — all past events are replayed on connect

### Frontend

The dashboard has three components:

| Component | Role |
|---|---|
| `TransactionForm` | Collects transaction details and submits to the API |
| `AnalysisStream` | Shows real-time pipeline progress via SSE (`useSSE` hook) |
| `DecisionPanel` | Renders the final verdict, confidence scores, and risk factors |

---

## Technology Stack

### Backend

| Technology | Role |
|---|---|
| **FastAPI** | Async REST API and SSE streaming |
| **LangGraph** | Orchestrates the multi-node agent pipeline as a state graph |
| **LangChain + OpenAI** | GPT-4o-mini agents with tool use (primary analyst and reviewer) |
| **LightGBM** | Gradient-boosted tree model for fast fraud probability scoring |
| **SHAP** | Explains which features drove the ML model's score |
| **Pydantic v2** | Enforces structured output from LLM agents |
| **Python 3.11+** | Runtime |

### Frontend

| Technology | Role |
|---|---|
| **Next.js 16** (App Router) | React 19 framework |
| **TypeScript** | Type safety across the frontend |
| **Tailwind CSS v4** | Utility-first styling |
| **shadcn/ui + Radix UI** | Accessible, unstyled component primitives |

---

## Project Structure

```
.
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   │   ├── primary.py        # Primary fraud analyst agent (GPT-4o-mini)
│   │   │   ├── reviewer.py       # Independent reviewer agent (blind review)
│   │   │   └── synthesis.py      # Merges both verdicts into final decision
│   │   ├── graph/
│   │   │   ├── state.py          # LangGraph TypedDict state definition
│   │   │   ├── nodes.py          # Individual pipeline nodes
│   │   │   └── workflow.py       # Compiles nodes into a runnable StateGraph
│   │   ├── schemas/
│   │   │   ├── transaction.py    # Input schema (Transaction)
│   │   │   └── decision.py       # Output schema (FraudDecision, Verdict, etc.)
│   │   ├── store/
│   │   │   ├── jobs.py           # In-memory job queue (submit → stream)
│   │   │   ├── customers.py      # Customer profile store
│   │   │   └── transactions.py   # Historical transaction store
│   │   ├── streaming/
│   │   │   └── sse.py            # SSE event generator
│   │   ├── tools/
│   │   │   ├── ml_detector.py    # LightGBM + SHAP tool
│   │   │   ├── behavioral.py     # Spending pattern anomaly tool
│   │   │   ├── history.py        # Transaction history lookup tool
│   │   │   └── risk_calculator.py# Composite risk score tool
│   │   └── main.py               # FastAPI app, endpoints, lifespan
│   ├── data/                     # Training / test CSV datasets
│   ├── models/                   # Trained LightGBM model (.pkl) + metadata
│   └── requirements.txt
├── frontend/
│   ├── app/
│   │   ├── page.tsx              # Main dashboard page
│   │   ├── layout.tsx
│   │   └── globals.css
│   ├── components/
│   │   ├── TransactionForm.tsx   # Submission form
│   │   ├── AnalysisStream.tsx    # Real-time progress display
│   │   ├── DecisionPanel.tsx     # Final verdict display
│   │   └── ui/                   # shadcn/ui component library
│   ├── hooks/
│   │   └── useSSE.ts             # SSE connection hook
│   └── lib/
│       └── api.ts                # API client functions
├── .env                          # API keys (not committed)
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.11 or higher
- Node.js 20 or higher
- An OpenAI API key

### 1. Clone the repository

```bash
git clone https://github.com/your-username/fraud-detection-system.git
cd fraud-detection-system
```

### 2. Set up the backend

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r backend/requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

### 4. Start the backend

```bash
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

### 5. Set up the frontend

```bash
cd frontend
npm install
```

### 6. Start the frontend

```bash
npm run dev
```

The dashboard will be available at `http://localhost:3000`.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/analyze` | Submit a transaction → returns `job_id` |
| `GET` | `/analyze/{job_id}/stream` | SSE stream of analysis progress |
| `GET` | `/analyze/{job_id}` | Poll for job status (non-streaming fallback) |
| `POST` | `/analyze/batch` | Submit up to 20 transactions at once |

### Example: Submit a transaction

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TX_001",
    "customer_id": "CUST_ABC123",
    "amount": 4500.00,
    "transaction_type": "online_purchase",
    "merchant_category": "electronics",
    "timestamp": "2026-05-30T14:00:00",
    "is_weekend": false,
    "customer_country": "US"
  }'
```

Response:

```json
{
  "job_id": "a1b2c3d4-...",
  "status": "pending",
  "transaction_id": "TX_001",
  "message": "Analysis started. Stream progress at /analyze/a1b2c3d4-.../stream"
}
```

### Example: Stream results

```bash
curl -N http://localhost:8000/analyze/a1b2c3d4-.../stream
```

---

## Decision Output

Every analysis produces a `FraudDecision` with:

- **verdict** — `legitimate`, `suspicious`, or `fraudulent`
- **ml_confidence** — LightGBM fraud probability (0–1)
- **agent_confidence** — LLM self-reported confidence (0–1)
- **risk_factors** — list of flagged signals with severity and SHAP contribution scores
- **recommended_action** — `approve`, `flag_for_review`, or `block`
- **reviewer_agreement** — whether both agents agreed (disagreement → escalation)
- **explanation** — plain-English summary for human analysts
