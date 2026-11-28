import json
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.agents.llm import LLMUnavailableError
from src.agents.operator import OperatorTools
from src.agents.service import AgentService
from src.agents.tools import ToolResult
from src.web.main import create_app
from src.web.settings import Settings
from tests.agent_fakes import (
    MemoryAgentStore,
    ScriptedModel,
    StaticCatalog,
    make_index,
    text,
    tool_call,
)

TOKEN: str = "operator-test-token"
HEADERS: dict[str, str] = {"x-operator-token": TOKEN}


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(
        _env_file=None,
        db_password=SecretStr("test-password"),
        db_timeout_seconds=0.5,
        operator_token=SecretStr(TOKEN),
    )


class Harness:
    def __init__(self, client: TestClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self.store = MemoryAgentStore()
        self.model = ScriptedModel([])
        self.catalog = StaticCatalog(make_index())
        self.replayed: list[int] = []
        self.install()

    def install(self) -> None:
        service = AgentService(self.settings, self.model, self.store, self.catalog, None)  # type: ignore[arg-type]
        operator = MagicMock(spec=OperatorTools)

        async def replay(arguments: object) -> ToolResult:
            self.replayed.append(getattr(arguments, "limit", 0))
            return {"moved": 1, "stopped_because": "dlq_empty"}

        real = OperatorTools(self.settings, MagicMock(), MagicMock(), MagicMock(), AsyncMock())
        tools = real.tools()
        for tool in tools:
            if tool.name == "replay_dead_letters":
                object.__setattr__(tool, "handler", replay)
        operator.tools.return_value = tools
        service.operator_tools = operator
        self.client.app.state.agent_service = service  # type: ignore[attr-defined]
        self.client.app.state.catalog = self.catalog  # type: ignore[attr-defined]

    def script(self, *completions: object) -> None:
        self.model.completions.extend(completions)  # type: ignore[arg-type]


@pytest.fixture
def harness(settings: Settings, pool: MagicMock) -> Iterator[Harness]:
    with TestClient(create_app(settings)) as client:
        yield Harness(client, settings)


def test_chat_page_is_served(harness: Harness) -> None:
    response = harness.client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_status_reports_catalogue_and_agents(harness: Harness) -> None:
    body = harness.client.get("/api/v1/agents/status").json()

    assert body["catalog_loaded"] is True
    assert body["catalog_teas"] == len(make_index().teas)
    assert body["llm_configured"] is False
    assert body["operator_enabled"] is True


def test_structured_recommendations_without_llm(harness: Harness) -> None:
    response = harness.client.post(
        "/api/v1/recommendations",
        json={"wanted": [{"descriptor": "osmanthus"}], "exclude": ["smoke"], "limit": 2},
    )

    assert response.status_code == 200
    assert response.json()["items"][0]["tea"]["tea_id"] == "shop-a:osmanthus-oolong"
    assert harness.model.requests == []


def test_unknown_descriptor_gets_suggestions(harness: Harness) -> None:
    response = harness.client.post(
        "/api/v1/recommendations", json={"wanted": [{"descriptor": "osmantus"}]}
    )

    assert response.status_code == 422
    assert response.json()["detail"]["unknown_descriptors"] == {"osmantus": ["osmanthus"]}


def test_vocabulary_lists_only_rankable_categories(harness: Harness) -> None:
    body = harness.client.get("/api/v1/catalog/vocabulary").json()

    assert "osmanthus" in body["descriptors"]
    assert "unknown" not in body["categories"]


def test_missing_catalogue_is_503(harness: Harness) -> None:
    harness.catalog.index = None

    response = harness.client.post("/api/v1/agents/sommelier/messages", json={"text": "hi"})

    assert response.status_code == 503
    assert response.json()["detail"] == "catalog_not_indexed"
    assert response.headers["retry-after"] == "30"


def test_sommelier_turn_returns_teas_and_keeps_history(harness: Harness) -> None:
    harness.script(
        tool_call("search_teas", {"wanted": [{"descriptor": "osmanthus", "weight": 1.0}]}),
        text("Османтусовый улун"),
        text("Пожалуйста"),
    )

    first = harness.client.post(
        "/api/v1/agents/sommelier/messages", json={"text": "хочу османтус"}
    ).json()
    second = harness.client.post(
        "/api/v1/agents/sommelier/messages",
        json={"conversation_id": first["conversation_id"], "text": "спасибо"},
    ).json()

    assert first["teas"][0]["tea_id"] == "shop-a:osmanthus-oolong"
    assert first["tools"][0]["name"] == "search_teas"
    assert second["reply"] == "Пожалуйста"
    sent = harness.model.requests[-1]["messages"]
    assert [message["role"] for message in sent][-2:] == ["assistant", "user"]


def test_photo_is_read_by_tool_less_model_first(harness: Harness) -> None:
    reading = {"is_tea_package": True, "name": "Earl Grey", "flavour_notes": ["bergamot"]}
    harness.script(text(json.dumps(reading)), text("Нашёл похожие"))
    image = "data:image/png;base64,iVBORw0KGgo="

    body = harness.client.post(
        "/api/v1/agents/sommelier/messages", json={"text": "что это?", "image": image}
    ).json()

    assert body["photo"]["name"] == "Earl Grey"
    assert harness.model.requests[0]["tools"] is None
    assert "[photo]" in harness.model.requests[1]["messages"][-1]["content"]
    assert image not in json.dumps(harness.model.requests[1]["messages"])


def test_bad_image_is_422(harness: Harness) -> None:
    response = harness.client.post(
        "/api/v1/agents/sommelier/messages",
        json={"text": "что это?", "image": "data:image/gif;base64,AAAA"},
    )

    assert response.status_code == 422


def test_llm_overload_is_503_with_retry_after(harness: Harness) -> None:
    harness.script(LLMUnavailableError("busy", 17))

    response = harness.client.post("/api/v1/agents/sommelier/messages", json={"text": "чай"})

    assert response.status_code == 503
    assert response.json()["detail"] == "llm_busy"
    assert response.headers["retry-after"] == "17"


def test_unknown_conversation_is_404(harness: Harness) -> None:
    response = harness.client.post(
        "/api/v1/agents/sommelier/messages",
        json={"conversation_id": str(uuid4()), "text": "чай"},
    )

    assert response.status_code == 404


def test_operator_requires_token(harness: Harness) -> None:
    missing = harness.client.post("/api/v1/agents/operator/messages", json={"text": "status"})
    wrong = harness.client.post(
        "/api/v1/agents/operator/messages",
        json={"text": "status"},
        headers={"x-operator-token": "nope"},
    )

    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert harness.model.requests == []


def test_operator_disabled_without_token(harness: Harness) -> None:
    harness.client.app.state.settings = harness.settings.model_copy(  # type: ignore[attr-defined]
        update={"operator_token": None}
    )

    response = harness.client.post(
        "/api/v1/agents/operator/messages", json={"text": "status"}, headers=HEADERS
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "operator_disabled"


def test_action_runs_only_after_approval_and_only_once(harness: Harness) -> None:
    harness.script(tool_call("replay_dead_letters", {"limit": 2}), text("Готово, перенёс"))

    proposed = harness.client.post(
        "/api/v1/agents/operator/messages", json={"text": "перешли DLQ"}, headers=HEADERS
    ).json()
    action_id = proposed["pending_action"]["action_id"]

    assert proposed["outcome"] == "pending_action"
    assert harness.replayed == []

    approved = harness.client.post(
        f"/api/v1/agents/operator/actions/{action_id}", json={"approve": True}, headers=HEADERS
    )
    again = harness.client.post(
        f"/api/v1/agents/operator/actions/{action_id}", json={"approve": True}, headers=HEADERS
    )

    assert approved.json()["reply"] == "Готово, перенёс"
    assert harness.replayed == [2]
    assert again.status_code == 409


def test_new_message_supersedes_undecided_action(harness: Harness) -> None:
    harness.script(tool_call("replay_dead_letters", {"limit": 2}, "call-9"), text("Ок, не трогаю"))
    proposed = harness.client.post(
        "/api/v1/agents/operator/messages", json={"text": "перешли DLQ"}, headers=HEADERS
    ).json()

    harness.client.post(
        "/api/v1/agents/operator/messages",
        json={"conversation_id": proposed["conversation_id"], "text": "передумал"},
        headers=HEADERS,
    )
    late = harness.client.post(
        f"/api/v1/agents/operator/actions/{proposed['pending_action']['action_id']}",
        json={"approve": True},
        headers=HEADERS,
    )

    sent = harness.model.requests[-1]["messages"]
    tool_results = [m for m in sent if m["role"] == "tool"]
    assert tool_results[-1]["tool_call_id"] == "call-9"
    assert "superseded" in tool_results[-1]["content"]
    assert late.status_code == 409
    assert harness.replayed == []
