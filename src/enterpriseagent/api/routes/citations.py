"""受保护的引用原文预览路由。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from enterpriseagent.api.dependencies import get_current_employee_id, get_service
from enterpriseagent.api.schemas import CitationPreviewResponse

router = APIRouter(prefix="/api/v1")


@router.get("/citations/{citation_id}/preview", response_model=CitationPreviewResponse)
async def citation_preview(
    citation_id: str,
    request: Request,
    employee_id: Annotated[str, Depends(get_current_employee_id)],
) -> CitationPreviewResponse:
    """按不透明引用标识返回受控原文预览；不调用 LLM/Embedding/Reranker。"""

    service = get_service(request)
    request_id = str(getattr(request.state, "request_id", "") or "")
    return await run_in_threadpool(
        service.get_citation_preview,
        citation_id,
        employee_id,
        request_id,
    )
