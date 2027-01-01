from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any, TypeAlias

from pydantic import BaseModel, TypeAdapter

JSONSchema: TypeAlias = Mapping[str, Any]
RPCSchema: TypeAlias = type[BaseModel] | TypeAdapter[Any]
ToolInputSchema: TypeAlias = RPCSchema | JSONSchema | None
SchemaLike: TypeAlias = ToolInputSchema

_DEFAULT_JSON_SCHEMA: dict[str, Any] = {"type": "object", "additionalProperties": True}


def validation_adapter(schema: RPCSchema) -> TypeAdapter[Any]:
    """Return a validator, never a declaration-only JSON schema."""

    if schema is None or isinstance(schema, Mapping):
        raise ValueError("Validation requires Pydantic model or TypeAdapter schemas")
    return schema if isinstance(schema, TypeAdapter) else TypeAdapter(schema)


class SchemaAdapter:
    def __init__(self, schema: SchemaLike = None) -> None:
        self._schema = schema
        self._adapter: TypeAdapter[Any] | None = None
        if schema is not None and not isinstance(schema, Mapping):
            self._adapter = validation_adapter(schema)

    @property
    def has_validation(self) -> bool:
        return self._adapter is not None

    def json_schema(self) -> dict[str, Any]:
        if self._adapter is not None:
            schema = self._adapter.json_schema()
            return dict(schema)
        if isinstance(self._schema, Mapping):
            return {str(key): value for key, value in self._schema.items()}
        return dict(_DEFAULT_JSON_SCHEMA)

    def validate(self, value: Any, *, preserve_null: bool = False) -> Any:
        if value is None and not preserve_null and not isinstance(self._schema, Mapping):
            value = {}
        return self._adapter.validate_python(value) if self._adapter is not None else value


def infer_schema_from_callable(func: Any) -> SchemaLike:
    signature = inspect.signature(func)
    for parameter in signature.parameters.values():
        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            continue
        annotation = parameter.annotation
        if annotation is inspect.Signature.empty:
            return None
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return annotation
        return None
    return None
