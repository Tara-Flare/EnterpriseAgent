"""显式初始化 PostgreSQL SessionRepository 会话表。"""

from __future__ import annotations

import sys

from enterpriseagent.agent.session_repository import (
    SessionRepositoryConfigurationError,
    initialize_session_repository,
    open_session_repository,
)
from enterpriseagent.config import get_settings


def main() -> int:
    settings = get_settings()
    resource = None
    try:
        resource = open_session_repository(settings)
        initialize_session_repository(resource)
    except SessionRepositoryConfigurationError as error:
        print(f"SessionRepository 初始化失败：{error}", file=sys.stderr)
        return 1
    finally:
        if resource is not None:
            resource.close()
    print("PostgreSQL SessionRepository 初始化完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
