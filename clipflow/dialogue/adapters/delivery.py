"""Explicit Gemini audio inspection of original dialogue auditions."""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from clipflow.contracts.inference import ModelRequest
from clipflow.dialogue.models import VocalDeliveryObservation


class GeminiDeliveryModel:
    """Send actual WAV bytes with structured delivery output and SDK retries disabled."""

    name = "gemini-audio-delivery"

    def __init__(self, audio: Path, model: str):
        if not model.startswith("gemini-"):
            raise ValueError("Select an explicit Gemini audio model")
        self.audio, self.model = audio, model

    def generate(self, request: ModelRequest, repair_hint: Optional[str] = None) -> str:
        """Inspect the bound source bytes; key/SDK/provider failures propagate without retry."""
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("Audio delivery inspection requires GEMINI_API_KEY")
        audio = self.audio.read_bytes()
        if hashlib.sha256(audio).hexdigest() != request.storyboard["audio_sha256"]:
            raise ValueError("Source audition changed before audio inspection")
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=120000, retry_options=types.HttpRetryOptions(attempts=1)),
        )
        try:
            contents: list[types.PartUnionDict] = [
                json.dumps(request.storyboard),
                types.Part.from_bytes(data=audio, mime_type="audio/wav"),
            ]
            response = client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=request.system_prompt,
                    response_mime_type="application/json",
                    response_schema={
                        k: v
                        for k, v in VocalDeliveryObservation.model_json_schema().items()
                        if k != "additionalProperties"
                    },
                ),
            )
            return response.text or ""
        finally:
            client.close()
