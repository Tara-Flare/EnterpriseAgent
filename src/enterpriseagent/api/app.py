"""FastAPI 应用工厂、lifespan 资源管理与安全错误处理。"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from enterpriseagent.api.dependencies import ApiAuthConfig
from enterpriseagent.api.routes import chat, health, sessions
from enterpriseagent.api.service import (
    ApiAuthenticationError,
    ApiResources,
    ApiService,
    InfrastructureError,
    build_resources,
)
from enterpriseagent.api.sessions import (
    SessionAccessDeniedError,
    SessionBusyError,
    SessionLimitError,
    SessionNotFoundError,
)
from enterpriseagent.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _request_id_for(request: Request) -> str:
    incoming = request.headers.get("X-Request-ID")
    if incoming and 1 <= len(incoming) <= 128 and incoming.isprintable():
        return incoming
    return f"req_{uuid.uuid4().hex}"


def create_app(
    *,
    settings: Settings | None = None,
    auth_config: ApiAuthConfig | None = None,
    service: Any | None = None,
    resources: ApiResources | None = None,
) -> FastAPI:
    """构造应用；测试可注入 service/auth/resources，不触发真实资源。"""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        owns_service = application.state.service is None
        if owns_service:
            active_settings = application.state.settings or get_settings()
            active_resources = application.state.resources or build_resources(
                active_settings
            )
            application.state.settings = active_settings
            application.state.resources = active_resources
            application.state.service = ApiService(active_resources)
        if application.state.auth_config is None:
            application.state.auth_config = ApiAuthConfig.from_settings(
                application.state.settings
            )
        try:
            yield
        finally:
            if owns_service:
                active_service = application.state.service
                close = getattr(active_service, "close", None)
                if callable(close):
                    close()

    application = FastAPI(
        title="EnterpriseAgent API",
        version="0.1.0",
        description="企业知识库与业务数据 Agent HTTP 服务",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.auth_config = auth_config
    application.state.service = service
    application.state.resources = resources

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request.state.request_id = _request_id_for(request)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001 - 中间件统一返回安全错误，隐藏堆栈
            logger.warning(
                "api_request_failed request_id=%s method=%s path=%s category=%s",
                request.state.request_id,
                request.method,
                request.url.path,
                type(exc).__name__,
            )
            response = JSONResponse(
                status_code=500,
                content={"detail": "服务内部错误，请稍后重试。"},
            )
        elapsed_ms = round(1000 * (time.perf_counter() - started), 3)
        response.headers["X-Request-ID"] = request.state.request_id
        logger.info(
            "api_request request_id=%s method=%s path=%s status=%s elapsed_ms=%s",
            request.state.request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @application.exception_handler(ApiAuthenticationError)
    async def authentication_error_handler(
        request: Request, exc: ApiAuthenticationError
    ) -> JSONResponse:
        _ = exc
        return JSONResponse(
            status_code=401,
            content={"detail": "身份无效或已失效"},
            headers={"WWW-Authenticate": "Bearer"},
        )

    @application.exception_handler(SessionNotFoundError)
    async def session_not_found_handler(
        request: Request, exc: SessionNotFoundError
    ) -> JSONResponse:
        _ = request, exc
        return JSONResponse(status_code=404, content={"detail": "会话不存在或已过期"})

    @application.exception_handler(SessionAccessDeniedError)
    async def session_access_denied_handler(
        request: Request, exc: SessionAccessDeniedError
    ) -> JSONResponse:
        _ = request, exc
        return JSONResponse(status_code=403, content={"detail": "无权访问该会话"})

    @application.exception_handler(SessionBusyError)
    async def session_busy_handler(
        request: Request, exc: SessionBusyError
    ) -> JSONResponse:
        _ = request, exc
        return JSONResponse(
            status_code=409, content={"detail": "会话正在处理消息，请稍后重试"}
        )

    @application.exception_handler(SessionLimitError)
    async def session_limit_handler(
        request: Request, exc: SessionLimitError
    ) -> JSONResponse:
        _ = request, exc
        return JSONResponse(
            status_code=503, content={"detail": "服务暂时不可用，请稍后重试。"}
        )

    @application.exception_handler(InfrastructureError)
    async def infrastructure_error_handler(
        request: Request, exc: InfrastructureError
    ) -> JSONResponse:
        logger.warning(
            "api_infrastructure_error request_id=%s category=%s",
            getattr(request.state, "request_id", None),
            exc.category,
        )
        return JSONResponse(
            status_code=503, content={"detail": "服务暂时不可用，请稍后重试。"}
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.warning(
            "api_unexpected_error request_id=%s category=%s",
            getattr(request.state, "request_id", None),
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=500, content={"detail": "服务内部错误，请稍后重试。"}
        )

    application.include_router(health.router)
    application.include_router(chat.router)
    application.include_router(sessions.router)
    return application


app = create_app()
