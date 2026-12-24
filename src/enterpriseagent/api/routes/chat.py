"""单轮聊天路由。"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request

from enterpriseagent.api.dependencies import get_current_employee_id, get_service
from enterpriseagent.api.request_execution import (
    build_request_control,
    emit_route_error,
    run_in_threadpool_with_control,
)
from enterpriseagent.api.schemas import ChatRequest, ChatResponse
from enterpriseagent.api.service import build_chat_response
from enterpriseagent.api.sse import (
    emit_final_if_needed,
    preflight_stream,
    sse_options,
    start_sse_stream,
)
from enterpriseagent.events import (
    EventSink,
    EventType,
    emit_event,
    final_payload_from_response,
)

router = APIRouter(prefix="/api/v1")


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ChatResponse:
    service = get_service(request)
    request_id = request.state.request_id
    control = build_request_control(request)
    event_sink = EventSink(request_id)
    try:
        result = await run_in_threadpool_with_control(
            request,
            control,
            service.chat,
            payload.question,
            payload.mode.value,
            employee_id,
            request_id,
            event_sink=event_sink,
        )
    except Exception as error:
        emit_route_error(event_sink, error)
        raise
    response = build_chat_response(
        result,
        request_id=request_id,
        session_id=None,
        citation_store=getattr(service, "citation_store", None),
        owner_employee_id=employee_id,
    )
    emit_event(
        event_sink,
        EventType.FINAL,
        final_payload_from_response(response),
    )
    return response


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
):
    service = get_service(request)
    request_id = request.state.request_id
    control = build_request_control(request)
    await preflight_stream(service, employee_id=employee_id)
    control.check()
    event_sink = EventSink(request_id)

    def finalize(result: Any) -> None:
        if event_sink.terminal_emitted:
            return
        response = build_chat_response(
            result,
            request_id=request_id,
            session_id=None,
            citation_store=getattr(service, "citation_store", None),
            owner_employee_id=employee_id,
        )
        emit_final_if_needed(event_sink, response)

    heartbeat, max_queue_size = sse_options(request)
    return start_sse_stream(
        request_control=control,
        event_sink=event_sink,
        func=service.chat,
        args=(
            payload.question,
            payload.mode.value,
            employee_id,
            request_id,
        ),
        finalize=finalize,
        started_payload={"mode": payload.mode.value, "path": "chat_stream"},
        heartbeat_seconds=heartbeat,
        max_queue_size=max_queue_size,
    )
