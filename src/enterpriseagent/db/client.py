"""最小 MySQL 只读连接封装。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import pymysql
from pymysql.cursors import DictCursor

from enterpriseagent.config import Settings, get_settings
from enterpriseagent.request_control import RequestControl, check_request_control


class DatabaseError(RuntimeError):
    """数据库连接或查询异常。"""


class DatabaseConfigurationError(DatabaseError):
    """数据库配置缺失。"""


class DatabaseQueryError(DatabaseError):
    """非法查询或查询被拒绝。"""


class MySQLClient:
    """使用应用只读账户执行参数化 SELECT。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        request_control: RequestControl | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.request_control = request_control
        self._connection: pymysql.connections.Connection | None = None

    def _connect(self) -> pymysql.connections.Connection:
        if self.settings.mysql_app_password is None:
            raise DatabaseConfigurationError("MYSQL_APP_PASSWORD 未配置")
        timeout: float = float(self.settings.mysql_connect_timeout)
        if self.request_control is not None:
            timeout = self.request_control.timeout_for(timeout)
        try:
            return pymysql.connect(
                host=self.settings.mysql_host,
                port=self.settings.mysql_port,
                user=self.settings.mysql_app_user,
                password=self.settings.mysql_app_password.get_secret_value(),
                database=self.settings.mysql_database,
                charset="utf8mb4",
                cursorclass=DictCursor,
                connect_timeout=timeout,
                read_timeout=timeout,
                write_timeout=timeout,
                autocommit=True,
            )
        except pymysql.MySQLError as error:
            raise DatabaseError(f"MySQL 连接失败：{error.args}") from error

    def _ensure_connection(self) -> pymysql.connections.Connection:
        if self._connection is None:
            self._connection = self._connect()
        return self._connection

    @staticmethod
    def _validate_read_query(query: str) -> None:
        normalized = query.lstrip().lower()
        if not normalized.startswith(("select", "with")):
            raise DatabaseQueryError("只允许执行 SELECT/CTE 查询")
        if ";" in query.strip().rstrip(";"):
            raise DatabaseQueryError("不允许多语句查询")

    def fetch_all(
        self,
        query: str,
        params: Sequence[Any] | None = None,
    ) -> list[dict[str, Any]]:
        self._validate_read_query(query)
        check_request_control(self.request_control)
        connection = self._ensure_connection()
        check_request_control(self.request_control)
        try:
            with connection.cursor() as cursor:
                cursor.execute(query, params or ())
                rows = list(cursor.fetchall())
        except pymysql.MySQLError as error:
            raise DatabaseError(f"MySQL 查询失败：{error.args}") from error
        check_request_control(self.request_control)
        return rows

    def fetch_one(
        self,
        query: str,
        params: Sequence[Any] | None = None,
    ) -> dict[str, Any] | None:
        rows = self.fetch_all(query, params)
        return rows[0] if rows else None

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> Self:
        self._ensure_connection()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
