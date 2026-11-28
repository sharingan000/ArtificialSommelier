import asyncio
import logging
import secrets
from collections.abc import Awaitable
from pathlib import Path
from typing import Annotated, cast, get_args
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Header, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from src.agents.label_reader import ImageError
from src.agents.llm import LLMUnavailableError
from src.agents.service import (
    ActionNotPendingError,
    AgentReply,
    AgentService,
    ConversationNotFoundError,
    ServiceUnavailableError,
)
from src.agents.store import ConversationBusyError
from src.recommend.catalog import CatalogProvider
from src.recommend.ranking import Category, Preferences, Ranking
from src.web.logging import log_event
from src.web.settings import Settings

STATIC_DIRECTORY: Path = Path(__file__).parent / "static"
DATABASE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    TimeoutError,
    asyncpg.PostgresError,
    asyncpg.InterfaceError,
)
MessageText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
]

router = APIRouter()


class SommelierMessage(BaseModel):
    conversation_id: UUID | None = None
    text: MessageText
    image: str | None = Field(default=None, max_length=6_000_000)


class OperatorMessage(BaseModel):
    conversation_id: UUID | None = None
    text: MessageText


class ActionDecision(BaseModel):
    approve: bool


class AgentStatus(BaseModel):
    catalog_loaded: bool
    catalog_teas: int
    profile_model_version: str | None
    llm_configured: bool
    llm_model: str
    operator_enabled: bool


class Vocabulary(BaseModel):
    descriptors: list[str]
    categories: list[str]
    profile_model_version: str


def unavailable(reason: str, retry_after: int) -> HTTPException:
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=reason,
        headers={"Retry-After": str(max(1, retry_after))},
    )


async def run_turn(request: Request, turn: Awaitable[AgentReply]) -> AgentReply:
    """Await an agent turn and translate domain failures into HTTP answers."""
    try:
        return await turn
    except LLMUnavailableError as error:
        if error.reason == "rejected":
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "llm_rejected") from error
        if error.reason == "not_configured":
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "llm_not_configured"
            ) from error
        raise unavailable(f"llm_{error.reason}", error.retry_after_seconds) from error
    except ServiceUnavailableError as error:
        raise unavailable(error.reason, error.retry_after_seconds) from error
    except ConversationBusyError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, "conversation_busy") from error
    except ConversationNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "conversation_not_found") from error
    except ActionNotPendingError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, "action_not_pending") from error
    except ImageError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error
    except DATABASE_ERRORS as error:
        log_event(
            "agent_storage_failed",
            level=logging.WARNING,
            request_id=request.state.request_id,
            error_type=type(error).__name__,
        )
        raise unavailable("database_unavailable", 5) from error


def agent_service(request: Request) -> AgentService:
    return cast(AgentService, request.app.state.agent_service)


def require_operator(request: Request, token: str | None) -> None:
    settings = cast(Settings, request.app.state.settings)
    if settings.operator_token is None:
        raise unavailable("operator_disabled", 60)
    expected = settings.operator_token.get_secret_value()
    if token is None or not secrets.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "operator_token_required")


@router.get("/", include_in_schema=False)
async def chat_page() -> FileResponse:
    return FileResponse(STATIC_DIRECTORY / "chat.html", media_type="text/html")


@router.get("/api/v1/agents/status", tags=["Agents"])
async def agent_status(request: Request) -> AgentStatus:
    settings = cast(Settings, request.app.state.settings)
    index = await cast(CatalogProvider, request.app.state.catalog).get()
    return AgentStatus(
        catalog_loaded=index is not None,
        catalog_teas=len(index.teas) if index is not None else 0,
        profile_model_version=index.model_version if index is not None else None,
        llm_configured=settings.llm_configured,
        llm_model=settings.llm_model,
        operator_enabled=settings.operator_token is not None,
    )


@router.get("/api/v1/catalog/vocabulary", tags=["Recommendations"])
async def vocabulary(request: Request) -> Vocabulary:
    index = await cast(CatalogProvider, request.app.state.catalog).get()
    if index is None:
        raise unavailable("catalog_not_indexed", 30)
    categories = list(get_args(Category))
    return Vocabulary(
        descriptors=sorted(index.vocabulary),
        categories=categories,
        profile_model_version=index.model_version,
    )


@router.post(
    "/api/v1/recommendations",
    tags=["Recommendations"],
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Unknown descriptors"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Catalogue is not indexed yet"},
    },
)
async def recommend(preferences: Preferences, request: Request) -> Ranking:
    """Rank catalogue teas by explicit flavour settings, without the LLM.

    Args:
        preferences: Preferences - wanted, avoided and excluded descriptors and categories
        request: Request - access to the catalogue index

    Return:
        Ranking: the best teas with matched and missing descriptors
    """
    index = await cast(CatalogProvider, request.app.state.catalog).get()
    if index is None:
        raise unavailable("catalog_not_indexed", 30)
    unknown = index.unknown_terms(index.preference_terms(preferences))
    if unknown:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"unknown_descriptors": unknown},
        )
    return await asyncio.to_thread(index.recommend, preferences)


@router.post("/api/v1/agents/sommelier/messages", tags=["Agents"])
async def sommelier_message(payload: SommelierMessage, request: Request) -> AgentReply:
    service = agent_service(request)
    return await run_turn(
        request, service.sommelier(payload.conversation_id, payload.text, payload.image)
    )


@router.post("/api/v1/agents/operator/messages", tags=["Agents"])
async def operator_message(
    payload: OperatorMessage,
    request: Request,
    x_operator_token: Annotated[str | None, Header()] = None,
) -> AgentReply:
    require_operator(request, x_operator_token)
    service = agent_service(request)
    return await run_turn(request, service.operator(payload.conversation_id, payload.text))


@router.post("/api/v1/agents/operator/actions/{action_id}", tags=["Agents"])
async def operator_action(
    action_id: UUID,
    decision: ActionDecision,
    request: Request,
    x_operator_token: Annotated[str | None, Header()] = None,
) -> AgentReply:
    require_operator(request, x_operator_token)
    service = agent_service(request)
    log_event(
        "operator_action_decided",
        request_id=request.state.request_id,
        action_id=str(action_id),
        approved=decision.approve,
    )
    return await run_turn(request, service.decide(action_id, decision.approve))
