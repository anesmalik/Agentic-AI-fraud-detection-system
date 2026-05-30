"""
Server-Sent Events (SSE) utilities for real-time analysis streaming.

SSE is a simple protocol where the server pushes events to the client
over a persistent HTTP connection. Each event is a text chunk formatted as:
    data: {"type": "step_start", "data": {...}}\n\n

Why SSE over WebSockets:
    We only need server-to-client communication. SSE is simpler, works
    over plain HTTP/1.1, auto-reconnects on disconnect, and requires
    no special client library -- the browser's EventSource API handles it.

Event types emitted by the pipeline:
    step_start    -- a pipeline stage is beginning
    tool_result   -- a tool returned a result
    step_complete -- a pipeline stage finished
    final_result  -- the complete FraudDecision (last event)
    error         -- something went wrong
    heartbeat     -- keep-alive ping every 15 seconds
"""

import json
import asyncio
from backend.app.store.jobs import JobStore


async def stream_job_events(job_id: str, job_store: JobStore):
    """
    Async generator that streams SSE events for a job.

    Replays all past events first (for clients connecting after pipeline
    has started), then streams new events as they arrive.

    Sends a heartbeat every 15 seconds to keep the connection alive
    through proxies and load balancers that close idle connections.

    Args:
        job_id: The job to stream events for.
        job_store: The job store to poll for new events.

    Yields:
        SSE-formatted strings ready to send over HTTP.
    """
    job = job_store.get(job_id)
    if not job:
        yield format_event({"type": "error", "data": {"message": f"Job {job_id} not found"}})
        return

    # Replay all past events for late-connecting clients
    replayed = 0
    for event in job.events:
        yield format_event(event)
        replayed += 1

    # Stream new events as they arrive
    last_sent = replayed
    heartbeat_counter = 0

    while True:
        job = job_store.get(job_id)
        if not job:
            break

        # Send any new events since last check
        current_events = job.events
        if len(current_events) > last_sent:
            for event in current_events[last_sent:]:
                yield format_event(event)
            last_sent = len(current_events)

        # Stop streaming when job is done
        if job.status in ("completed", "failed"):
            break

        # Heartbeat every 15 seconds (30 * 0.5s sleep)
        heartbeat_counter += 1
        if heartbeat_counter >= 30:
            yield format_event({"type": "heartbeat", "data": {}})
            heartbeat_counter = 0

        await asyncio.sleep(0.5)


def format_event(event: dict) -> str:
    """
    Format a dict as an SSE-compliant string.

    SSE format requires each event to end with two newlines.
    The 'data:' prefix is required by the SSE spec.

    Args:
        event: Dict to serialize as the event payload.

    Returns:
        SSE-formatted string ready to stream to the client.
    """
    return f"data: {json.dumps(event)}\n\n"