"""显式初始化 PostgreSQL ExecutionRepository 表。"""

from __future__ import annotations

import sys

from enterpriseagent.agent.execution_repository import (
    ExecutionRepositoryConfigurationError,
    initialize_execution_repository,
    open_execution_repository,
)
from enterpriseagent.config import get_settings


def main() -> int:
    settings = get_settings()
    resource = None
    try:
        resource = open_execution_repository(settings)
        initialize_execution_repository(resource)
    except ExecutionRepositoryConfigurationError as error:
        print(f"ExecutionRepository 初始化失败：{error}", file=sys.stderr)
        return 1
    finally:
        if resource is not None:
            resource.close()
    print("PostgreSQL ExecutionRepository 初始化完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
