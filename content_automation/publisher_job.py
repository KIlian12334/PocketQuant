from __future__ import annotations

from datetime import date, datetime, timezone
import json
import logging
import os

from .config import SETTINGS
from .instagram import InstagramPublisher
from .storage import GCSArtifactStore, LocalArtifactStore, daily_prefix


LOGGER = logging.getLogger("pocketquant.content.publisher")


def _store():
    if SETTINGS.dry_run:
        return LocalArtifactStore(SETTINGS.local_artifact_dir)
    return GCSArtifactStore(SETTINGS.bucket_name)


def _persist_instagram_token(token: str) -> None:
    from google.cloud import secretmanager

    client = secretmanager.SecretManagerServiceClient()
    parent = (
        f"projects/{SETTINGS.project_id}/secrets/content-instagram-access-token"
    )
    client.add_secret_version(parent=parent, payload={"data": token.encode("utf-8")})


def run(run_date: date | None = None) -> dict:
    run_date = run_date or datetime.now(timezone.utc).date()
    prefix = daily_prefix(SETTINGS.artifact_prefix, run_date)
    key = f"{prefix}/manifest.json"
    store = _store()
    manifest = store.get_json(key)
    if manifest.get("status") == "published":
        LOGGER.info("Already published as %s", manifest.get("instagram_media_id"))
        return manifest
    if manifest.get("status") == "publishing":
        raise RuntimeError(
            "A prior publishing call may have reached Instagram. Refusing an "
            "automatic retry to prevent a duplicate post; inspect Meta first."
        )
    if manifest.get("status") != "ready":
        raise RuntimeError(f"Daily manifest is not ready: {manifest.get('status')}")
    if SETTINGS.dry_run:
        return {**manifest, "status": "dry_run_ready"}

    account_id = os.environ.get("INSTAGRAM_ACCOUNT_ID", "").strip()
    token = os.environ.get("INSTAGRAM_ACCESS_TOKEN", "").strip()
    app_secret = os.environ.get("META_APP_SECRET", "").strip()
    if not account_id or not token:
        raise RuntimeError("Instagram account ID/access token are not configured.")
    urls = [store.signed_url(key, minutes=90) for key in manifest["slides"]]
    publisher = InstagramPublisher(
        account_id=account_id,
        access_token=token,
        api_version=SETTINGS.graph_api_version,
        app_secret=app_secret or None,
    )
    try:
        refreshed_token = publisher.refresh_long_lived_token()
    except Exception:
        # A newly issued token cannot always be refreshed immediately. It is
        # still valid for publishing; a later daily run will renew it.
        LOGGER.warning("Instagram token refresh skipped", exc_info=True)
    else:
        if refreshed_token != token:
            _persist_instagram_token(refreshed_token)
            publisher = InstagramPublisher(
                account_id=account_id,
                access_token=refreshed_token,
                api_version=SETTINGS.graph_api_version,
                app_secret=app_secret or None,
            )
    # Persist the uncertainty boundary before the external write. If the process
    # dies after Meta accepts the post but before our final write, the next run
    # stops for inspection instead of publishing a duplicate.
    manifest.update(
        {
            "status": "publishing",
            "publishing_started_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    store.put_json(key, manifest)
    media_id = publisher.publish_carousel(image_urls=urls, caption=manifest["caption"])
    manifest.update(
        {
            "status": "published",
            "published_at": datetime.now(timezone.utc).isoformat(),
            "instagram_media_id": media_id,
        }
    )
    store.put_json(key, manifest)
    return manifest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run(), indent=2, default=str))
