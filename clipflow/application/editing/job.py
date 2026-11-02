"""Durable stage proofs and model-dispatch accounting for one catalog job."""

import hashlib
import json
import logging
from pathlib import Path

from clipflow.infrastructure.json_io import write_json_atomic

logger = logging.getLogger(__name__)


class _BudgetExhausted(RuntimeError):
    pass


def _digest(path):
    """Hash a complete stage or publication artifact."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CatalogJob:
    """Track completed stages and request counts while the caller holds the job lock."""

    def __init__(self, directory, state_path, state):
        self.directory = directory
        self.state_path = state_path
        self.state = state
        self.initial_dispatches = len(state["attempts"])

    def save(self):
        """Persist the current ledger while the caller retains the job lock."""
        write_json_atomic(self.state_path, self.state, ensure_ascii=False)

    def result(self, status, **details):
        """Save a terminal status and report total and newly consumed requests."""
        self.state["status"] = status
        self.save()
        return dict(
            status=status,
            job=str(self.directory),
            model_dispatches=len(self.state["attempts"]),
            new_model_dispatches=len(self.state["attempts"]) - self.initial_dispatches,
            **details,
        )

    def step(self, name, operation, proof=None):
        """Reuse intact completed stages or preserve recoverable interrupted work."""
        path = self.directory / (name + ".json")
        record = self.state["stages"].get(name)
        if path.is_symlink():
            raise ValueError("Stage artifact changed to a symlink")
        if record and record.get("sha256"):
            if not path.is_file() or _digest(path) != record["sha256"]:
                raise ValueError("Completed stage artifact changed: " + name)
        elif path.exists() and not record:
            raise ValueError("Unowned stage artifact; refusing to overwrite: " + name)
        else:
            self.state["stages"][name] = dict(status="started")
            self.save()
            if not path.exists():
                logger.info("Catalog stage: %s", name)
                operation(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if any(data.get(k) != v for k, v in (proof or {}).items()):
            raise ValueError("Stage provenance changed: " + name)
        for filename, digest in data.get("artifacts", {}).items():
            artifact = self.directory / filename
            if (
                Path(filename).name != filename
                or artifact.is_symlink()
                or not artifact.is_file()
                or _digest(artifact) != digest
            ):
                raise ValueError("Completed timing artifact changed")
        completed = dict(status="complete", sha256=_digest(path))
        if self.state["stages"].get(name) != completed:
            self.state["stages"][name] = completed
            self.save()
        return path, data

    def budgeted_provider(self, provider, limit):
        """Count each fresh attempt before dispatch and retain failures across resumes."""
        run = self

        class BudgetedProvider:
            name, model = provider.name, provider.model

            def generate(self, request, repair_hint=None):
                if len(run.state["attempts"]) >= limit:
                    raise _BudgetExhausted("Job dispatch budget exhausted")
                entry = dict(schema=request.response_schema.__name__, status="started")
                run.state["attempts"].append(entry)
                run.save()
                logger.info(
                    "Catalog model dispatch %d/%d: %s", len(run.state["attempts"]), limit, entry["schema"]
                )
                attempts = getattr(provider, "attempts", None)
                if attempts is not None:
                    provider.attempts = 1
                try:
                    raw = provider.generate(request, **({"repair_hint": repair_hint} if repair_hint else {}))
                    entry["status"] = "received"
                    return raw
                except Exception:
                    entry["status"] = "failed"
                    raise
                finally:
                    if attempts is not None:
                        provider.attempts = attempts
                    # Persist the raw response cache before the next ledger write.

        return BudgetedProvider()
