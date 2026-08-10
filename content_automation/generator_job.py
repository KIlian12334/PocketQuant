from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import tempfile

from .backtest_runner import assert_publishable, run_litescript
from .carousel import create_carousel_plan, render_carousel
from .chart_renderer import render_backtest_images
from .config import SETTINGS
from .openai_gateway import OpenAIGateway
from .storage import GCSArtifactStore, LocalArtifactStore, daily_prefix
from .strategy_generator import generate_strategy


LOGGER = logging.getLogger("pocketquant.content.generator")


def _store():
    if SETTINGS.dry_run:
        return LocalArtifactStore(SETTINGS.local_artifact_dir)
    return GCSArtifactStore(SETTINGS.bucket_name)


def run(run_date: date | None = None) -> dict:
    run_date = run_date or datetime.now(timezone.utc).date()
    prefix = daily_prefix(SETTINGS.artifact_prefix, run_date)
    manifest_key = f"{prefix}/manifest.json"
    store = _store()
    if store.exists(manifest_key):
        manifest = store.get_json(manifest_key)
        if manifest.get("status") in {"ready", "published"}:
            LOGGER.info("Daily content already exists: %s", manifest_key)
            return manifest

    gateway = OpenAIGateway(model=SETTINGS.openai_model)
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="pq-content-") as temp:
        temp_dir = Path(temp)
        for attempt in range(1, SETTINGS.max_generation_attempts + 1):
            try:
                draft = generate_strategy(gateway, run_date=run_date, attempt=attempt)
                artifact = run_litescript(draft.litescript)
                assert_publishable(artifact)
                evidence_images = render_backtest_images(artifact, temp_dir / "evidence")
                plan = create_carousel_plan(
                    gateway, draft=draft, artifact=artifact, images=evidence_images
                )
                slides = render_carousel(
                    plan,
                    metrics=artifact.metrics,
                    source_images=evidence_images,
                    out_dir=temp_dir / "slides",
                    strategy_title=draft.title,
                )
                for path in evidence_images + slides:
                    folder = "evidence" if path in evidence_images else "slides"
                    store.put_bytes(
                        f"{prefix}/{folder}/{path.name}", path.read_bytes(), content_type="image/png"
                    )
                manifest = {
                    "status": "ready",
                    "run_date": run_date.isoformat(),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "attempt": attempt,
                    "model": SETTINGS.openai_model,
                    "strategy": asdict(draft),
                    "compiled_strategy": artifact.strategy,
                    "metrics": artifact.metrics,
                    "caption": plan.caption,
                    "carousel_plan": {
                        "caption": plan.caption,
                        "slides": [asdict(slide) for slide in plan.slides],
                    },
                    "slides": [f"{prefix}/slides/{p.name}" for p in slides],
                    "evidence": [f"{prefix}/evidence/{p.name}" for p in evidence_images],
                    "failures_before_success": failures,
                }
                store.put_json(manifest_key, manifest)
                return manifest
            except Exception as exc:
                LOGGER.exception("Content attempt %s failed", attempt)
                failures.append(f"{type(exc).__name__}: {exc}"[:500])

    failure = {
        "status": "failed",
        "run_date": run_date.isoformat(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "failures": failures,
    }
    store.put_json(manifest_key, failure)
    raise RuntimeError(f"All content generation attempts failed: {failures}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run(), indent=2, default=str))
