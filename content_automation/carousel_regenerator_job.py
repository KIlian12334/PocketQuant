from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile

from .carousel import create_carousel_plan, render_carousel
from .config import SETTINGS
from .openai_gateway import OpenAIGateway
from .storage import GCSArtifactStore, daily_prefix
from .strategy_generator import StrategyDraft


def run(run_date: date | None = None) -> dict:
    """Regenerate presentation from stored evidence without rerunning the strategy."""
    run_date = run_date or datetime.now(timezone.utc).date()
    prefix = daily_prefix(SETTINGS.artifact_prefix, run_date)
    manifest_key = f"{prefix}/manifest.json"
    store = GCSArtifactStore(SETTINGS.bucket_name)
    manifest = store.get_json(manifest_key)
    if manifest.get("status") != "ready":
        raise RuntimeError(
            f"Carousel regeneration requires a ready manifest, got {manifest.get('status')}."
        )

    draft = StrategyDraft(**manifest["strategy"])
    artifact = SimpleNamespace(metrics=manifest["metrics"])
    with tempfile.TemporaryDirectory(prefix="pq-carousel-") as temp:
        root = Path(temp)
        evidence_paths: list[Path] = []
        for key in manifest["evidence"]:
            path = root / "evidence" / Path(key).name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(store.get_bytes(key))
            evidence_paths.append(path)

        plan = create_carousel_plan(
            OpenAIGateway(model=SETTINGS.openai_model),
            draft=draft,
            artifact=artifact,
            images=evidence_paths,
        )
        slides = render_carousel(
            plan,
            metrics=manifest["metrics"],
            source_images=evidence_paths,
            out_dir=root / "slides",
            strategy_title=draft.title,
        )
        for path in slides:
            store.put_bytes(
                f"{prefix}/slides/{path.name}",
                path.read_bytes(),
                content_type="image/png",
            )

    manifest.update(
        {
            "caption": plan.caption,
            "carousel_plan": {
                "caption": plan.caption,
                "slides": [asdict(slide) for slide in plan.slides],
            },
            "slides_regenerated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    store.put_json(manifest_key, manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
