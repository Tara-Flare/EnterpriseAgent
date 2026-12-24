"""进程内多轮会话路由。"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Request, Response, status
from starlette.concurrency import run_in_threadpool

from enterpriseagent.api.dependencies import get_current_employee_id, get_service
from enterpriseagent.api.request_execution import (
    build_request_control,
    emit_route_error,
    run_in_threadpool_with_control,
)
from enterpriseagent.api.schemas import (
    ChatResponse,
    CreateSessionRequest,
    MessageRequest,
    SessionResponse,
)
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


@router.post("/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
async def create_session(
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
    payload: Annotated[CreateSessionRequest | None, Body()] = None,
) -> SessionResponse:
    service = get_service(request)
    body = payload or CreateSessionRequest()
    request_id = request.state.request_id
    record = await run_in_threadpool(
        service.create_session,
        body.mode.value,
        employee_id,
        request_id,
    )
    return SessionResponse(session_id=record.session_id, mode=record.mode)


@router.post("/sessions/{session_id}/messages", response_model=ChatResponse)
async def session_message(
    session_id: str,
    payload: MessageRequest,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ChatResponse:
    service = get_service(request)
    request_id = request.state.request_id
    control = build_request_control(request)
    event_sink = EventSink(request_id)
    try:
        result, record = await run_in_threadpool_with_control(
            request,
            control,
            service.ask_session,
            session_id,
            payload.question,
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
        session_id=record.session_id,
        citation_store=getattr(service, "citation_store", None),
        owner_employee_id=employee_id,
    )
    emit_event(
        event_sink,
        EventType.FINAL,
        final_payload_from_response(response),
    )
    return response


@router.post("/sessions/{session_id}/messages/stream")
async def session_message_stream(
    session_id: str,
    payload: MessageRequest,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
):
    service = get_service(request)
    request_id = request.state.request_id
    control = build_request_control(request)
    session_record = await preflight_stream(
        service,
        employee_id=employee_id,
        session_id=session_id,
    )
    control.check()
    event_sink = EventSink(request_id)
    mode = getattr(session_record, "mode", None)

    def finalize(result_pair: Any) -> None:
        if event_sink.terminal_emitted:
            return
        result, record = result_pair
        response = build_chat_response(
            result,
            request_id=request_id,
            session_id=record.session_id,
            citation_store=getattr(service, "citation_store", None),
            owner_employee_id=employee_id,
        )
        emit_final_if_needed(event_sink, response)

    heartbeat, max_queue_size = sse_options(request)
    return start_sse_stream(
        request_control=control,
        event_sink=event_sink,
        func=service.ask_session,
        args=(
            session_id,
            payload.question,
            employee_id,
            request_id,
        ),
        finalize=finalize,
        started_payload={
            "mode": (
                getattr(mode, "value", str(mode))
                if mode is not None
                else None
            ),
            "path": "session_stream",
        },
        heartbeat_seconds=heartbeat,
        max_queue_size=max_queue_size,
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> Response:
    service = get_service(request)
    request_id = request.state.request_id
    await run_in_threadpool(service.delete_session, session_id, employee_id, request_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
