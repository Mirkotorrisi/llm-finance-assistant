"""``POST /research/web``: the quarantined web search behind finance-mcp's ``web_research`` tool (see ``src.research``).

Authenticated like every other route (in auth mode on the tool sends the session's service token); the user it
counts the budget against is the token's user, or ``X-User-Id`` in mode off.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from finance_mcp.registry import WEB_RESEARCH_QUESTION_MAX

from src.auth import Identity, current_identity, effective_user_id
from src.llm import LLMError
from src.research import ResearchRefused, researcher

logger = logging.getLogger(__name__)
router = APIRouter(tags=["research"])


class WebResearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=WEB_RESEARCH_QUESTION_MAX)


@router.post("/research/web")
async def research_web(
    body: WebResearchRequest,
    x_user_id: str | None = Header(default=None),
    identity: Identity = Depends(current_identity),
) -> dict[str, Any]:
    user_id = effective_user_id(identity, x_user_id) or "anonymous"
    try:
        return await researcher().ask(user_id, body.question)
    except ResearchRefused as e:
        raise HTTPException(status_code=e.status, detail=e.detail)
    except LLMError as e:
        logger.warning("web research provider failed: %s", e)
        raise HTTPException(status_code=503, detail="The web search provider is unavailable right now: answer without it")


@router.get("/research/status")
async def research_status() -> dict[str, Any]:
    return researcher().info()
