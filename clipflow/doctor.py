"""Check a fresh local MCP server independently of editor-specific permissions."""

import argparse
import asyncio
import json
from pathlib import Path


async def diagnose(workspace, *, video=None, full=False, required=()):
    """Verify discovery, invocation and optional paired media transport through stdio."""
    from clipflow.sdk import editing_session

    async with editing_session(workspace) as session:
        tools = sorted(tool.name for tool in (await session.list_tools()).tools)
        context = await session.call_tool("project_context", {"guide_for": "health"} if full or required else {})
        if context.isError:
            raise RuntimeError("project_context failed in the local stdio client")
        info = json.loads(context.content[0].text)
        result = dict(tools=tools, context=info, client="local stdio", host_approval="untested")
        if video:
            response = await session.call_tool("review_edit", {
                "action": "sync", "options": {"video": video, "start": 0, "end": 1, "frames": 2}
            })
            media = {p.type for p in response.content if getattr(p, "data", None)}
            result["media"] = not response.isError and {"image", "audio"} <= media
        result["missing_models"] = [name for name in required
                                    if info.get("models", {}).get(name, {}).get("status") != "present"]
        result["ok"] = ({"project_context", "inspect_scene", "review_edit", "export_edit"} <= set(tools)
                        and not result["missing_models"] and result.get("media", True)
                        and all(info["executables"].values()) and info.get("writable", True)
                        and not info.get("warning"))
        return result


def main():
    """Return a nonzero exit status for failed transport or workspace checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--video", help="Workspace video with audio and at least one second of media")
    parser.add_argument("--full", action="store_true", help="Probe local weights, GPU and output access")
    parser.add_argument("--require-model", action="append", default=[], help="Require a local profile, repeatable")
    args = parser.parse_args()
    try:
        result = asyncio.run(diagnose(args.workspace, video=args.video, full=args.full, required=args.require_model))
    except Exception as exc:
        while getattr(exc, "exceptions", None):
            exc = exc.exceptions[0]
        result = dict(ok=False, error=type(exc).__name__, detail=str(exc)[:300])
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
