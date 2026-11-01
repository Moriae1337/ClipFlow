"""Subprocess-only synthetic operations for MCP protocol isolation checks."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import SceneCard
from clipflow.interfaces.mcp.tools import create_server
from clipflow.interfaces.mcp.transport import run_stdio


class Answer(BaseModel):
    scene: int


class Operations:
    def generate(self, job, progress):
        print("Python library chatter", flush=True)
        os.write(1, b"Native library chatter\n")
        job.model.generate(ModelRequest("Pick a scene", {}, [SceneCard(3, b"fixture jpeg", "image/jpeg")], Answer))
        return "finished"

    def publish(self, job, result):
        path = job.directory / "edit.edit_plan.json"
        path.write_text(result, encoding="utf-8")
        return {"plan": str(path)}


if __name__ == "__main__":
    jobs = EditJobs(Workspace(Path(sys.argv[1])), Operations())
    try:
        run_stdio(create_server(jobs))
    finally:
        jobs.close()
