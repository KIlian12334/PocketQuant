from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any


class ArtifactStore:
    def put_bytes(self, key: str, payload: bytes, *, content_type: str) -> None:
        raise NotImplementedError

    def get_bytes(self, key: str) -> bytes:
        raise NotImplementedError

    def exists(self, key: str) -> bool:
        raise NotImplementedError

    def signed_url(self, key: str, *, minutes: int = 90) -> str:
        raise NotImplementedError

    def put_json(self, key: str, value: Any) -> None:
        self.put_bytes(key, json.dumps(value, ensure_ascii=False, indent=2, default=str).encode(), content_type="application/json")

    def get_json(self, key: str) -> dict[str, Any]:
        value = json.loads(self.get_bytes(key))
        if not isinstance(value, dict):
            raise ValueError(f"Stored object {key} is not a JSON object.")
        return value


class LocalArtifactStore(ArtifactStore):
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        root = self.root.resolve()
        if root not in path.parents and path != root:
            raise ValueError("Artifact key escapes local root.")
        return path

    def put_bytes(self, key: str, payload: bytes, *, content_type: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def signed_url(self, key: str, *, minutes: int = 90) -> str:
        return self._path(key).as_uri()


class GCSArtifactStore(ArtifactStore):
    def __init__(self, bucket_name: str) -> None:
        from google.cloud import storage
        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket_name)

    def put_bytes(self, key: str, payload: bytes, *, content_type: str) -> None:
        self.bucket.blob(key).upload_from_string(payload, content_type=content_type)

    def get_bytes(self, key: str) -> bytes:
        return self.bucket.blob(key).download_as_bytes()

    def exists(self, key: str) -> bool:
        return self.bucket.blob(key).exists()

    def signed_url(self, key: str, *, minutes: int = 90) -> str:
        # Cloud Run uses keyless metadata credentials. Refresh the short-lived
        # token and ask IAM Credentials to sign instead of shipping a JSON key.
        import google.auth
        from google.auth.transport.requests import Request

        credentials, _ = google.auth.default()
        credentials.refresh(Request())
        service_account_email = getattr(credentials, "service_account_email", None)
        if not service_account_email:
            raise RuntimeError("Cloud credentials do not expose a service account email.")
        return self.bucket.blob(key).generate_signed_url(
            version="v4",
            expiration=timedelta(minutes=minutes),
            method="GET",
            service_account_email=service_account_email,
            access_token=credentials.token,
        )


def daily_prefix(root: str, run_date: date) -> str:
    return f"{root.rstrip('/')}/{run_date.isoformat()}"
