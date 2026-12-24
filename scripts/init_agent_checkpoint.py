"""显式初始化 PostgreSQL LangGraph Checkpointer 表与迁移。"""

from __future__ import annotations

import sys

from enterpriseagent.agent.checkpoint import (
    CheckpointerConfigurationError,
    initialize_checkpointer,
    open_agent_checkpointer,
)
from enterpriseagent.config import get_settings


def main() -> int:
    settings = get_settings()
    resource = None
    try:
        resource = open_agent_checkpointer(settings)
        initialize_checkpointer(resource)
    except CheckpointerConfigurationError as error:
        print(f"Checkpointer 初始化失败：{error}", file=sys.stderr)
        return 1
    finally:
        if resource is not None:
            resource.close()
    print("PostgreSQL LangGraph Checkpointer 初始化完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
