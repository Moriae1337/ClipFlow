"""Persist connected-agent requests before waiting; replay only exact answered inputs."""

import hashlib
import json
from uuid import uuid4

from clipflow.application.mcp.bridge import _finite_float, _reject_constant
from clipflow.catalog.cache import read_evidence_image, save_evidence_image
from clipflow.catalog.payloads import encode_json, payload_identity
from clipflow.contracts.media import SceneCard


def validate_response(payload, response):
    if not isinstance(response, str) or len(response.encode("utf-8")) > 256 * 1024:
        raise ValueError("Batch response exceeds 256 KiB")
    data = json.loads(response, parse_constant=_reject_constant, parse_float=_finite_float)
    if payload["kind"] == "descriptions":
        from clipflow.scenes.models import SceneDescriptionBatch
        from clipflow.scenes.vlm import parse_description_batch

        schema = SceneDescriptionBatch
        parse_description_batch(response, {c["scene_id"] for c in payload["scene_cards"]})
    elif payload["kind"] == "fusion":
        from clipflow.planning.library_fusion import LibraryFusionDecision, validate_library_fusion

        schema = LibraryFusionDecision
        validate_library_fusion(response, payload["storyboard"])
    elif payload["kind"] == "audit":
        from clipflow.application.editing.cut_audit import CutAuditResponse

        schema = CutAuditResponse
        decision = schema.model_validate(data)
        context = payload["storyboard"]
        if (
            decision.audit_id != context["audit_id"]
            or [c.clip_index for c in decision.clips] != list(range(len(context["clips"])))
            or [c.cut_index for c in decision.transitions] != list(range(len(context["transitions"])))
        ):
            raise ValueError("Audit answer must cover this exact audit once in order")
    else:
        raise ValueError("Unsupported batch model schema")
    if schema.model_json_schema() != payload["response_schema"]:
        raise ValueError("Model schema changed; resume to regenerate the pending request")
    schema.model_validate(data)


class DurableModel:
    name = "codex-batch-connected"
    description_cache_enabled = True

    def __init__(self, owner, job_id, store, stage):
        self.owner, self.job_id, self.store, self.stage = owner, job_id, store, stage
        self.model = "connected-batch-" + job_id

    def generate(self, request, repair_hint=None):
        self.owner._check(self.store)
        self.owner._guard_inputs()
        kinds = {
            "SceneDescriptionBatch": "descriptions",
            "LibraryFusionDecision": "fusion",
            "CutAuditResponse": "audit",
        }
        kind = kinds.get(request.response_schema.__name__)
        if kind is None:
            raise ValueError("Unsupported batch model schema")
        if (
            len(request.scene_cards) > 64
            or sum(len(c.image_bytes) for c in request.scene_cards) > 8 * 1024 * 1024
        ):
            raise ValueError("Batch evidence exceeds 64 cards or 8 MiB")
        root = self.owner._contained(self.store.path.parent / "request-assets")
        cards = []
        for card in sorted(request.scene_cards, key=lambda c: c.candidate_index):
            if (
                type(card.candidate_index) is not int
                or card.candidate_index < 0
                or card.mime_type != "image/jpeg"
            ):
                raise ValueError("Invalid batch evidence card")
            cards.append(
                dict(
                    scene_id=card.candidate_index,
                    mime_type=card.mime_type,
                    **save_evidence_image(root, card.image_bytes),
                )
            )
        if len({c["scene_id"] for c in cards}) != len(cards):
            raise ValueError("Repeated batch scene card ID")
        payload = dict(
            kind=kind,
            system_prompt=request.system_prompt,
            storyboard=request.storyboard,
            response_schema=request.response_schema.model_json_schema(),
            scene_cards=cards,
            repair_hint=repair_hint,
        )
        if len(encode_json(payload).encode("utf-8")) > 256 * 1024:
            raise ValueError("Batch model request exceeds 256 KiB")
        key = payload_identity(payload)
        with self.store.db(write=True) as db:
            row = db.execute("SELECT * FROM requests WHERE key=?", (key,)).fetchone()
            if row is not None and row["response"] is not None:
                if hashlib.sha256(row["response"].encode("utf-8")).hexdigest() != row["response_hash"]:
                    raise ValueError("Saved batch answer integrity check failed")
                validate_response(payload, row["response"])
                return row["response"]
            if row is None:
                maximum = db.execute("SELECT max_requests FROM job WHERE id=1").fetchone()[0]
                if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] >= maximum:
                    raise ValueError("Batch model request budget exhausted; resume with a larger budget")
                db.execute("UPDATE requests SET status='stale' WHERE status='pending'")
                request_id = uuid4().hex
                db.execute(
                    "INSERT INTO requests(request_id,key,stage,payload,status) VALUES(?,?,?,?,?)",
                    (request_id, key, self.stage, encode_json(payload), "pending"),
                )
            else:
                request_id = row["request_id"]
                db.execute("UPDATE requests SET status='stale' WHERE status='pending' AND key<>?", (key,))
                db.execute("UPDATE requests SET status='pending' WHERE key=?", (key,))
            db.execute(
                "UPDATE job SET state='awaiting_model',message=?,revision=revision+1 WHERE id=1",
                ("Awaiting connected agent: " + kind,),
            )
            db.execute("UPDATE stages SET status='awaiting_model' WHERE name=?", (self.stage,))
        self.owner._notify()
        while True:
            self.owner._check(self.store)
            with self.store.db() as db:
                row = db.execute(
                    "SELECT response,response_hash FROM requests WHERE request_id=?", (request_id,)
                ).fetchone()
            if row["response"] is not None:
                if hashlib.sha256(row["response"].encode("utf-8")).hexdigest() != row["response_hash"]:
                    raise ValueError("Saved batch answer integrity check failed")
                self.owner._guard_inputs()
                validate_response(payload, row["response"])
                return row["response"]
            with self.owner.condition:
                self.owner.condition.wait(timeout=0.25)


def pending_request(store):
    with store.db() as db:
        row = db.execute(
            "SELECT request_id,key,payload,error FROM requests WHERE status='pending'"
        ).fetchone()
        if row is None:
            raise ValueError("No batch model request is pending")
        payload = json.loads(row["payload"])
        if payload_identity(payload) != row["key"]:
            raise ValueError("Batch request integrity check failed")
        return {
            **payload,
            "request_id": row["request_id"],
            "validation_error": row["error"],
        }


def request_card(owner, store, request_id, scene_id):
    request = pending_request(store)
    if request["request_id"] != request_id or type(scene_id) is not int:
        raise ValueError("Unknown or stale batch model request")
    root = owner._contained(store.path.parent / "request-assets")
    for card in request["scene_cards"]:
        if card["scene_id"] == scene_id:
            owner._contained(root / card["image"])
            image = read_evidence_image(root, card)
            if image is None or hashlib.sha256(image).hexdigest() != card["sha256"]:
                raise ValueError("Batch evidence image changed or disappeared")
            return SceneCard(scene_id, image, card["mime_type"])
    raise ValueError("Unknown batch scene card ID")
