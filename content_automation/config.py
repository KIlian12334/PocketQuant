from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    project_id: str = os.getenv("GOOGLE_CLOUD_PROJECT", "pocketquant-content-20260810")
    bucket_name: str = os.getenv(
        "CONTENT_BUCKET", "pocketquant-content-20260810-artifacts"
    )
    openai_model: str = os.getenv("CONTENT_OPENAI_MODEL", "gpt-5.6-sol")
    graph_api_version: str = os.getenv("META_GRAPH_API_VERSION", "v25.0")
    artifact_prefix: str = os.getenv("CONTENT_ARTIFACT_PREFIX", "daily")
    max_generation_attempts: int = int(os.getenv("CONTENT_MAX_ATTEMPTS", "3"))
    local_artifact_dir: str = os.getenv("CONTENT_LOCAL_DIR", ".content-artifacts")
    dry_run: bool = os.getenv("CONTENT_DRY_RUN", "false").lower() in {
        "1", "true", "yes", "on"
    }


SETTINGS = Settings()
