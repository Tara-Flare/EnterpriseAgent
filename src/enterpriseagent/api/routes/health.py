"""健康检查、可信身份与模式元数据路由。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from enterpriseagent.api.dependencies import get_current_employee_id, get_service
from enterpriseagent.api.schemas import (
    HealthResponse,
    MeResponse,
    ModesResponse,
    ReadinessResponse,
)
from enterpriseagent.api.service import DEFAULT_MODE, ApiService

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """仅表示 API 进程存活，不代表 MySQL/Qdrant/LLM 配置就绪。"""

    return HealthResponse()


@router.get("/api/v1/readiness", response_model=ReadinessResponse)
async def readiness(
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ReadinessResponse:
    _ = employee_id
    service = get_service(request)
    request_id = str(getattr(request.state, "request_id", "") or "")
    return await run_in_threadpool(service.get_readiness, request_id)


@router.get("/api/v1/me", response_model=MeResponse)
async def me(
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> MeResponse:
    service = get_service(request)
    user = await run_in_threadpool(service.get_identity, employee_id)
    return MeResponse(
        employee_id=user.employee_id,
        role=getattr(user.role, "value", str(user.role)),
        department=(
            getattr(user.department, "value", str(user.department))
            if user.department is not None
            else None
        ),
    )


@router.get("/api/v1/modes", response_model=ModesResponse)
def modes(
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> ModesResponse:
    _ = employee_id
    return ModesResponse(default=DEFAULT_MODE, modes=ApiService.modes())
