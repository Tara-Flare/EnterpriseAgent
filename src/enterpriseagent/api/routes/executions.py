"""Agentic Execution 启动、恢复与人工确认路由。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from enterpriseagent.api.dependencies import get_current_employee_id, get_service
from enterpriseagent.api.request_execution import (
    build_request_control,
    emit_route_error,
    run_in_threadpool_with_control,
)
from enterpriseagent.api.schemas import (
    ExecutionConfirmRequest,
    ExecutionResponse,
    ExecutionStartRequest,
)
from enterpriseagent.api.service import build_execution_response
from enterpriseagent.events import (
    EventSink,
    EventType,
    emit_event,
    final_payload_from_response,
)

router = APIRouter(prefix="/api/v1")


@router.post("/executions", response_model=ExecutionResponse)
async def start_execution(
    payload: ExecutionStartRequest,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ExecutionResponse:
    service = get_service(request)
    control = build_request_control(request)
    event_sink = EventSink(request.state.request_id)
    try:
        outcome = await run_in_threadpool_with_control(
            request,
            control,
            service.start_execution,
            payload.question,
            employee_id,
            request.state.request_id,
            payload.session_id,
            payload.require_confirmation,
            event_sink=event_sink,
        )
    except Exception as error:
        emit_route_error(event_sink, error)
        raise
    response = build_execution_response(
        outcome.record,
        outcome.result,
        citation_store=getattr(service, "citation_store", None),
        owner_employee_id=employee_id,
    )
    emit_event(
        event_sink,
        EventType.FINAL,
        final_payload_from_response(response),
    )
    return response


@router.get("/executions/{execution_id}", response_model=ExecutionResponse)
async def get_execution(
    execution_id: str,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ExecutionResponse:
    service = get_service(request)
    outcome = await run_in_threadpool(
        service.get_execution,
        execution_id,
        employee_id,
    )
    return build_execution_response(
        outcome.record,
        outcome.result,
        citation_store=getattr(service, "citation_store", None),
        owner_employee_id=employee_id,
    )


@router.post("/executions/{execution_id}/resume", response_model=ExecutionResponse)
async def resume_execution(
    execution_id: str,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ExecutionResponse:
    service = get_service(request)
    control = build_request_control(request)
    event_sink = EventSink(request.state.request_id)
    try:
        outcome = await run_in_threadpool_with_control(
            request,
            control,
            service.resume_execution,
            execution_id,
            employee_id,
            request.state.request_id,
            event_sink=event_sink,
        )
    except Exception as error:
        emit_route_error(event_sink, error)
        raise
    response = build_execution_response(
        outcome.record,
        outcome.result,
        citation_store=getattr(service, "citation_store", None),
        owner_employee_id=employee_id,
    )
    emit_event(
        event_sink,
        EventType.FINAL,
        final_payload_from_response(response),
    )
    return response


@router.post("/executions/{execution_id}/confirm", response_model=ExecutionResponse)
async def confirm_execution(
    execution_id: str,
    payload: ExecutionConfirmRequest,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ExecutionResponse:
    service = get_service(request)
    control = build_request_control(request)
    event_sink = EventSink(request.state.request_id)
    try:
        outcome = await run_in_threadpool_with_control(
            request,
            control,
            service.confirm_execution,
            execution_id,
            payload.approved,
            employee_id,
            request.state.request_id,
            event_sink=event_sink,
        )
    except Exception as error:
        emit_route_error(event_sink, error)
        raise
    response = build_execution_response(
        outcome.record,
        outcome.result,
        citation_store=getattr(service, "citation_store", None),
        owner_employee_id=employee_id,
    )
    emit_event(
        event_sink,
        EventType.FINAL,
        final_payload_from_response(response),
    )
    return response
