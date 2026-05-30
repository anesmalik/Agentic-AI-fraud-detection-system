"""
In-memory job store for tracking fraud analysis jobs.

Each API request creates a job that tracks the analysis lifecycle:
    queued    -- job created, pipeline not yet started
    running   -- LangGraph pipeline executing
    completed -- final decision produced
    failed    -- pipeline error, fallback decision produced

Jobs accumulate SSE events as the pipeline runs. When a client
connects to the stream endpoint, it receives all events emitted
so far plus any new ones -- this handles reconnection gracefully.

In production this would be replaced by Redis with TTL-based expiry.
The interface is designed to make that swap straightforward.
"""

import uuid
from datetime import datetime
from typing import Optional, Literal
from pydantic import BaseModel
from backend.app.schemas.transaction import Transaction
from backend.app.schemas.decision import FraudDecision


class AnalysisJob(BaseModel):
    """
    Represents a single fraud analysis job.

    Fields:
        job_id: Unique identifier returned to the client on submission.
        status: Current lifecycle state of the job.
        transaction: The transaction being analyzed.
        events: SSE events accumulated during pipeline execution.
            New clients receive all past events on connect (replay).
        result: The final FraudDecision, set when status is completed.
        created_at: Job creation timestamp for TTL and monitoring.
        error: Error message if status is failed.
    """
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    transaction: Transaction
    events: list[dict] = []
    result: Optional[FraudDecision] = None
    created_at: datetime = datetime.now()
    error: Optional[str] = None


class JobStore:
    """
    In-memory store for analysis jobs.

    Thread-safe for single-process deployments. For multi-process
    or distributed deployments, replace with Redis.

    Usage:
        store = JobStore()
        job = store.create(transaction)
        store.add_event(job.job_id, {"type": "step_start", ...})
        store.complete(job.job_id, decision)
    """

    def __init__(self):
        self._jobs: dict[str, AnalysisJob] = {}

    def create(self, transaction: Transaction) -> AnalysisJob:
        """
        Create a new job for a transaction and store it.

        Returns:
            The created AnalysisJob with status=queued.
        """
        job = AnalysisJob(
            job_id=str(uuid.uuid4()),
            status="queued",
            transaction=transaction
        )
        self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Optional[AnalysisJob]:
        """Fetch a job by ID. Returns None if not found."""
        return self._jobs.get(job_id)

    def add_event(self, job_id: str, event: dict) -> None:
        """
        Append an SSE event to the job's event log.

        Events are replayed to clients that connect after the pipeline
        has already started, ensuring they don't miss progress updates.
        """
        job = self._jobs.get(job_id)
        if job:
            job.events.append(event)

    def set_running(self, job_id: str) -> None:
        """Mark a job as running when the pipeline starts."""
        job = self._jobs.get(job_id)
        if job:
            job.status = "running"

    def complete(self, job_id: str, result: FraudDecision) -> None:
        """Mark a job as completed and store the final decision."""
        job = self._jobs.get(job_id)
        if job:
            job.status = "completed"
            job.result = result

    def fail(self, job_id: str, error: str) -> None:
        """Mark a job as failed and store the error message."""
        job = self._jobs.get(job_id)
        if job:
            job.status = "failed"
            job.error = error

    def all_jobs(self) -> list[AnalysisJob]:
        """Return all jobs sorted by creation time, newest first."""
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)