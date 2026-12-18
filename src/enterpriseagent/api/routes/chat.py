"""单轮聊天路由。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from enterpriseagent.api.dependencies import get_current_employee_id, get_service
from enterpriseagent.api.schemas import ChatRequest, ChatResponse
from enterpriseagent.api.service import build_chat_response

router = APIRouter(prefix="/api/v1")


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ChatResponse:
    service = get_service(request)
    request_id = request.state.request_id
    result = await run_in_threadpool(
        service.chat,
        payload.question,
        payload.mode.value,
        employee_id,
        request_id,
    )
    return build_chat_response(result, request_id=request_id, session_id=None)
