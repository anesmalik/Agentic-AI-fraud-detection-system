"""
FastAPI backend for the fraud detection system.

Exposes three endpoints:
    GET  /health                      -- liveness check
    POST /analyze                     -- submit a transaction for analysis
    GET  /analyze/{job_id}/stream     -- stream real-time analysis progress
    POST /analyze/batch               -- submit multiple transactions at once

The job queue pattern decouples submission from processing:
    1. Client POSTs transaction → receives job_id immediately
    2. Pipeline runs in background, emitting events to the job store
    3. Client GETs /stream → receives events as they arrive

This prevents HTTP timeouts on long-running analyses (30+ seconds).
"""

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.app.schemas.transaction import Transaction
from backend.app.store.jobs import JobStore
from backend.app.streaming.sse import stream_job_events


# Module-level job store -- shared across all requests
job_store = JobStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    Preloads the customer store and transaction store at startup
    so the first request doesn't pay the loading cost.
    """
    from backend.app.graph.nodes import get_customer_store
    from backend.app.tools.behavioral import get_stores
    print("Preloading data stores...")
    get_customer_store()
    get_stores()
    print("Stores loaded. API ready.")
    yield


app = FastAPI(
    title="Fraud Detection API",
    description="Multi-agent fraud detection with real-time SSE streaming",
    version="1.0.0",
    lifespan=lifespan
)

# CORS -- allow localhost origins for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Liveness check endpoint. Returns 200 if the API is running."""
    return {"status": "ok", "version": "1.0.0"}


async def run_pipeline(job_id: str, transaction: Transaction):
    """
    Background task that runs the LangGraph pipeline for a job.

    Runs in a thread pool since the pipeline is synchronous (LangChain,
    LightGBM, and the agent loop are all blocking calls).

    Emits pipeline events to the job store as they arrive so the SSE
    endpoint can stream them to connected clients.

    Args:
        job_id: The job to update as the pipeline runs.
        transaction: The transaction to analyze.
    """
    from backend.app.graph.workflow import run_fraud_analysis

    job_store.set_running(job_id)

    try:
        # Run synchronous pipeline in thread pool to avoid blocking event loop
        loop = asyncio.get_event_loop()
        final_state = await loop.run_in_executor(
            None,
            lambda: _run_pipeline_sync(job_id, transaction)
        )
        job_store.complete(job_id, final_state)

    except Exception as e:
        job_store.fail(job_id, str(e))
        job_store.add_event(job_id, {
            "type": "error",
            "data": {"message": str(e)}
        })


def _run_pipeline_sync(job_id: str, transaction: Transaction):
    """
    Synchronous pipeline runner that emits events to the job store.

    Patches the graph state's stream_events into the job store
    after each node completes so SSE clients see progress in real time.
    """
    from backend.app.graph.workflow import fraud_graph
    import uuid

    # Monkey-patch: wrap each node to emit events to job_store after execution
    from backend.app.graph.state import FraudAnalysisState

    initial_state = FraudAnalysisState(
        transaction=transaction,
        job_id=job_id,
        ml_evidence=None,
        behavioral_evidence=None,
        history_evidence=None,
        primary_decision=None,
        review_verdict=None,
        final_decision=None,
        stream_events=[],
        error=None,
        retry_count=0
    )

    last_event_count = 0

    for chunk in fraud_graph.stream(initial_state):
        # Each chunk is a dict: {node_name: state_update}
        for node_name, state_update in chunk.items():
            new_events = state_update.get("stream_events", [])
            # Only emit events that are new since last chunk
            for event in new_events[last_event_count:]:
                job_store.add_event(job_id, event)
            last_event_count = len(new_events)

        # Get final_decision from last chunk if available
        for node_name, state_update in chunk.items():
            if state_update.get("final_decision"):
                return state_update["final_decision"]

    return None


@app.post("/analyze")
async def analyze_transaction(
    transaction: Transaction,
    background_tasks: BackgroundTasks
):
    """
    Submit a transaction for fraud analysis.

    Creates a job immediately and starts the pipeline in the background.
    Returns the job_id so the client can stream progress via GET /analyze/{job_id}/stream.

    The client should connect to the stream endpoint immediately after
    receiving the job_id to avoid missing early events.
    """
    job = job_store.create(transaction)
    background_tasks.add_task(run_pipeline, job.job_id, transaction)

    return {
        "job_id": job.job_id,
        "status": job.status,
        "transaction_id": transaction.transaction_id,
        "message": f"Analysis started. Stream progress at /analyze/{job.job_id}/stream"
    }


@app.get("/analyze/{job_id}/stream")
async def stream_analysis(job_id: str):
    """
    Stream real-time analysis progress for a job via SSE.

    Replays all past events first (safe for late-connecting clients),
    then streams new events as the pipeline runs.

    Connect immediately after POST /analyze to avoid missing events.
    Reconnecting is safe -- all past events are replayed on connect.

    Returns SSE stream with events:
        step_start    -- pipeline stage beginning
        tool_result   -- tool returned a result
        step_complete -- pipeline stage finished
        final_result  -- complete FraudDecision (last event)
        error         -- something went wrong
        heartbeat     -- keep-alive ping
    """
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    return StreamingResponse(
        stream_job_events(job_id, job_store),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"  # disable nginx buffering
        }
    )


@app.get("/analyze/{job_id}")
async def get_job_status(job_id: str):
    """
    Get the current status and result of an analysis job.

    Use this to poll for completion if SSE is not available.
    For real-time updates, prefer the /stream endpoint.
    """
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    response = {
        "job_id": job.job_id,
        "status": job.status,
        "transaction_id": job.transaction.transaction_id,
        "created_at": job.created_at.isoformat()
    }

    if job.result:
        response["result"] = job.result.model_dump(mode="json")
    if job.error:
        response["error"] = job.error

    return response


@app.post("/analyze/batch")
async def analyze_batch(
    transactions: list[Transaction],
    background_tasks: BackgroundTasks
):
    """
    Submit multiple transactions for analysis in parallel.

    Creates one job per transaction. Each job can be streamed independently
    via GET /analyze/{job_id}/stream.

    Returns list of job_ids in the same order as the input transactions.
    """
    if len(transactions) > 20:
        raise HTTPException(
            status_code=400,
            detail="Batch size limited to 20 transactions"
        )

    jobs = []
    for transaction in transactions:
        job = job_store.create(transaction)
        background_tasks.add_task(run_pipeline, job.job_id, transaction)
        jobs.append({
            "job_id": job.job_id,
            "transaction_id": transaction.transaction_id,
            "stream_url": f"/analyze/{job.job_id}/stream"
        })

    return {"jobs": jobs, "count": len(jobs)}