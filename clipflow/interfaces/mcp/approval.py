"""Single-action approval forms shared by the MCP handlers."""

from pydantic import BaseModel, StrictBool


class Approval(BaseModel):
    """Require an explicit boolean for one operation."""

    approve: StrictBool

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        # Codex rejects form-level annotations before the user can answer.
        schema = handler(core_schema)
        return {key: schema[key] for key in ("type", "properties", "required")}


async def confirm_graphics(ctx, message: str) -> str:
    """Ask the MCP client once and cancel if it cannot collect a decision."""
    try:
        answer = await ctx.elicit(message=message, schema=Approval)
    except Exception:
        return "confirmation_unavailable"
    if answer.action == "cancel":
        return "confirmation_cancelled"
    if answer.action != "accept" or answer.data is None or answer.data.approve is not True:
        return "confirmation_declined"
    return "approved"
