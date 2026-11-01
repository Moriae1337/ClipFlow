"""Pure provider-specific JSON Schema conversions."""

from typing import Any


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Adapt Pydantic's schema to the strict subset accepted by Responses."""
    if isinstance(schema, list):
        return [_strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result: dict[str, Any] = {key: _strict_schema(value) for key, value in schema.items() if key != "default"}
    if result.get("type") == "object":
        properties = result.get("properties", {})
        result["required"] = list(properties)
        result["additionalProperties"] = False
    return result


def _anthropic_schema(schema: Any) -> Any:
    """Remove constraints unsupported by Anthropic's JSON Schema grammar."""
    if isinstance(schema, list):
        return [_anthropic_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    unsupported = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
    result = {key: _anthropic_schema(value) for key, value in schema.items() if key not in unsupported}
    if result.get("type") == "object":
        result["additionalProperties"] = False
    return result
