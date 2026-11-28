"""Function tools exposed to an agent, validated with Pydantic before they run."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

ToolResult = dict[str, Any]
RESULT_LIMIT: int = 6000


class ToolError(Exception):
    """A failure the model should read and may recover from, such as an unknown tea id."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: type[BaseModel]
    handler: Callable[[Any], Awaitable[ToolResult]]
    requires_confirmation: bool = False
    summary: Callable[[Any], str] | None = None

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": inline_schema(self.arguments.model_json_schema()),
            },
        }

    def parse(self, raw_arguments: str) -> BaseModel:
        """Validate the model's JSON arguments.

        Args:
            raw_arguments: str - JSON text produced by the model

        Return:
            BaseModel: validated arguments; ToolError explains what to fix otherwise
        """
        try:
            payload = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as error:
            raise ToolError(f"arguments are not valid JSON: {error.msg}") from error
        try:
            return self.arguments.model_validate(payload)
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in item['loc']) or 'arguments'}: {item['msg']}"
                for item in error.errors()[:5]
            )
            raise ToolError(f"invalid arguments: {problems}") from error

    def describe(self, arguments: BaseModel) -> str:
        if self.summary is not None:
            return self.summary(arguments)
        return f"{self.name}({arguments.model_dump_json()})"


def inline_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local $ref entries and drop titles, which some OpenAI-compatible servers reject."""
    definitions = schema.get("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(definitions[node["$ref"].rsplit("/", 1)[-1]])
            return {
                key: resolve(value) for key, value in node.items() if key not in {"title", "$defs"}
            }
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    resolved: dict[str, Any] = resolve(schema)
    return resolved


def encode_result(result: ToolResult) -> str:
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) <= RESULT_LIMIT:
        return text
    return text[:RESULT_LIMIT] + '..." [truncated]'
