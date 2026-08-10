from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI

from .json_tools import parse_json_object


class OpenAIGateway:
    """Small Responses API boundary so the rest of the job is testable offline."""

    def __init__(self, *, model: str, api_key: str | None = None) -> None:
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not configured for the content job.")
        self.model = model
        self.client = OpenAI(api_key=key)

    def json_response(
        self,
        *,
        instructions: str,
        prompt: str,
        image_paths: list[Path] | None = None,
        reasoning_effort: str = "high",
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for path in image_paths or []:
            mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{mime};base64,{encoded}",
                    "detail": "high",
                }
            )

        response = self.client.responses.create(
            model=self.model,
            instructions=instructions,
            input=[{"role": "user", "content": content}],
            reasoning={"effort": reasoning_effort},
        )
        return parse_json_object(response.output_text)


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
