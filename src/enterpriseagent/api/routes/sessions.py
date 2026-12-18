"""进程内多轮会话路由。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, Request, Response, status
from starlette.concurrency import run_in_threadpool

from enterpriseagent.api.dependencies import get_current_employee_id, get_service
from enterpriseagent.api.schemas import (
    ChatResponse,
    CreateSessionRequest,
    MessageRequest,
    SessionResponse,
)
from enterpriseagent.api.service import build_chat_response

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
    result, record = await run_in_threadpool(
        service.ask_session,
        session_id,
        payload.question,
        employee_id,
        request_id,
    )
    return build_chat_response(
        result,
        request_id=request_id,
        session_id=record.session_id,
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
