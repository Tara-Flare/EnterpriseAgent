"""API 依赖：Bearer 认证映射与资源获取。"""

from __future__ import annotations

import json
import os
import re
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from enterpriseagent.config import Settings, get_settings

_EMPLOYEE_ID = re.compile(r"^E\d{4}$")
_bearer = HTTPBearer(auto_error=False)


class ApiAuthConfig:
    """服务端环境凭证到演示员工编号的只读映射。"""

    def __init__(self, token_map: dict[str, str]) -> None:
        self._token_map = {
            str(token): str(employee_id)
            for token, employee_id in token_map.items()
            if str(token).strip() and _EMPLOYEE_ID.fullmatch(str(employee_id))
        }

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> ApiAuthConfig:
        current = settings or get_settings()
        raw = getattr(current, "api_tokens", "") or os.environ.get("API_TOKENS", "")
        return cls(parse_api_tokens(raw))

    def employee_id_for_token(self, token: str) -> str | None:
        return self._token_map.get(token)

    def __len__(self) -> int:
        return len(self._token_map)


def parse_api_tokens(raw: str | None) -> dict[str, str]:
    """解析 API_TOKENS：支持 JSON 对象或 token:employee_id 逗号列表。"""

    if not raw or not str(raw).strip():
        return {}
    text = str(raw).strip()
    if text.startswith("{"):
        try:
            payload: Any = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError("API_TOKENS JSON 格式不正确") from error
        if not isinstance(payload, dict):
            raise ValueError("API_TOKENS JSON 必须是对象")
        result: dict[str, str] = {}
        for token, employee_id in payload.items():
            if not isinstance(token, str) or not isinstance(employee_id, str):
                raise TypeError("API_TOKENS 键值必须是字符串")
            if not _EMPLOYEE_ID.fullmatch(employee_id):
                raise ValueError("API_TOKENS 员工编号格式不正确")
            result[token] = employee_id
        return result

    result = {}
    for item in text.split(","):
        part = item.strip()
        if not part:
            continue
        token, separator, employee_id = part.partition(":")
        token = token.strip()
        employee_id = employee_id.strip()
        if not separator or not token or not _EMPLOYEE_ID.fullmatch(employee_id):
            raise ValueError("API_TOKENS 需要 token:employee_id 格式")
        result[token] = employee_id
    return result


def get_auth_config(request: Request) -> ApiAuthConfig:
    config = getattr(request.app.state, "auth_config", None)
    if isinstance(config, ApiAuthConfig):
        return config
    settings = getattr(request.app.state, "settings", None)
    config = ApiAuthConfig.from_settings(settings)
    request.app.state.auth_config = config
    return config


def get_current_employee_id(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_bearer)
    ],
    auth: Annotated[ApiAuthConfig, Depends(get_auth_config)],
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未认证或凭证格式不正确",
            headers={"WWW-Authenticate": "Bearer"},
        )
    employee_id = auth.employee_id_for_token(credentials.credentials)
    if employee_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未认证或凭证无效",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return employee_id


def get_service(request: Request) -> Any:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise RuntimeError("API service 尚未初始化")
    return service
