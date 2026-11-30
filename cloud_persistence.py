"""Firestore-backed persistence for PocketQuant beta workspaces.

The application deliberately stores compact, reconstructable UI state instead of
raw backtest dataframes.  Large numerical results remain downloadable during the
active session; chats, generated DSL, projects, preferences, and course progress
survive Cloud Run revisions and browser changes.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
import re
from typing import Any


PROFILE_COLLECTION = "pocketquant_beta_profiles"
STATE_VERSION = 1
WORKSPACE_RESET_FIELD = "reset_workspace_on_next_load"
WORKSPACE_COLLECTIONS = (
    "nl_chats",
    "lite_nl_chats",
    "research_chats",
    "dsl_projects",
    "litescript_projects",
    "agent_runs",
    "state",
)

# Firestore reserves field names matching ``__.*__``. Keep the marker both
# namespaced and legal so the reversible encoding works against the real API.
_FIRESTORE_ARRAY_MARKER = "pocketquant_nested_array_v1"

PREFERENCE_KEYS = (
    "active_nl_chat_id",
    "active_lite_nl_chat_id",
    "active_research_chat_id",
    "active_dsl_project_id",
    "active_litescript_project_id",
    "education_completed_ids",
    "education_chapter_id",
    "litescript_education_completed_ids",
    "litescript_education_chapter_id",
    "selected_llm_model",
    "selected_reasoning_effort",
    "strategy_capability_mode",
    "selected_editor_theme",
    "selected_litescript_editor_theme",
    "selected_prompt_theme",
    "calibration_enabled",
    "calibration_percent",
    "test_window_percent",
    "workspace_mode",
    "agent_workspace_graph",
    "agent_workspace_messages",
    "agent_workspaces",
    "active_agent_workspace_id",
)


def normalize_profile_name(value: str) -> str:
    return " ".join(str(value or "").strip().split())


def validate_profile_name(value: str) -> str:
    name = normalize_profile_name(value)
    if len(name) < 3:
        raise ValueError("Profile name must contain at least 3 characters.")
    if len(name) > 64:
        raise ValueError("Profile name may contain at most 64 characters.")
    if not re.search(r"[A-Za-z0-9]", name):
        raise ValueError("Profile name must contain a letter or number.")
    return name


def profile_document_id(profile_name: str) -> str:
    normalized = validate_profile_name(profile_name).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


def profile_document_id_from_uid(uid: str) -> str:
    """Return a non-guessable Firestore document ID for a verified Firebase UID."""

    normalized = str(uid or "").strip()
    if not normalized:
        raise ValueError("A verified Firebase user ID is required.")
    return hashlib.sha256(f"firebase:{normalized}".encode("utf-8")).hexdigest()[:40]


def _parse_utc_timestamp(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def claim_agent_run(
    profile_id: str,
    workspace_id: str,
    run_id: str,
    owner_id: str,
    *,
    lease_seconds: int = 600,
    client=None,
) -> bool:
    """Atomically claim or renew one workspace run across browser sessions."""

    from google.cloud import firestore

    client = client or _firestore_client()
    reference = (
        _profile_reference(client, profile_id)
        .collection("agent_runs")
        .document(str(workspace_id))
    )
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=max(60, int(lease_seconds)))
    transaction = client.transaction()

    @firestore.transactional
    def claim(transaction):
        snapshot = reference.get(transaction=transaction)
        current = snapshot.to_dict() or {} if snapshot.exists else {}
        current_expiry = _parse_utc_timestamp(current.get("expires_at"))
        owned_elsewhere = (
            str(current.get("run_id", "")) == str(run_id)
            and str(current.get("owner_id", "")) not in {"", str(owner_id)}
            and current_expiry is not None
            and current_expiry > now
        )
        if owned_elsewhere:
            return False
        transaction.set(reference, {
            "run_id": str(run_id),
            "owner_id": str(owner_id),
            "status": "running",
            "updated_at": now.isoformat(timespec="seconds"),
            "expires_at": expires_at.isoformat(timespec="seconds"),
        })
        return True

    return bool(claim(transaction))


def release_agent_run(
    profile_id: str,
    workspace_id: str,
    run_id: str,
    owner_id: str,
    *,
    client=None,
) -> None:
    """Release a lease only when it still belongs to this execution owner."""

    from google.cloud import firestore

    client = client or _firestore_client()
    reference = (
        _profile_reference(client, profile_id)
        .collection("agent_runs")
        .document(str(workspace_id))
    )
    transaction = client.transaction()

    @firestore.transactional
    def release(transaction):
        snapshot = reference.get(transaction=transaction)
        current = snapshot.to_dict() or {} if snapshot.exists else {}
        if (
            str(current.get("run_id", "")) != str(run_id)
            or str(current.get("owner_id", "")) != str(owner_id)
        ):
            return
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        transaction.set(reference, {
            **current,
            "status": "released",
            "updated_at": now,
            "expires_at": now,
        })

    release(transaction)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {
            str(key): _json_safe(nested)
            for key, nested in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            scalar = value.item()
        except (TypeError, ValueError):
            pass
        else:
            if scalar is not value:
                return _json_safe(scalar)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return str(value)


def _firestore_encode(value: Any) -> Any:
    """Encode JSON-safe state without Firestore's nested-array limitation.

    Strategy clauses intentionally use structures such as ``[[condition_a,
    condition_b], [condition_c]]``. Firestore rejects an array whose direct
    child is another array. Representing every logical array as a marked map
    keeps arbitrary nesting valid and fully reversible while leaving scalar and
    mapping fields readable.
    """
    value = _json_safe(value)
    if isinstance(value, list):
        return {
            _FIRESTORE_ARRAY_MARKER: [
                _firestore_encode(item)
                for item in value
            ]
        }
    if isinstance(value, dict):
        return {
            str(key): _firestore_encode(nested)
            for key, nested in value.items()
        }
    return value


def _firestore_decode(value: Any) -> Any:
    """Restore values written by :func:`_firestore_encode`.

    Documents saved by older PocketQuant revisions remain compatible because
    ordinary Firestore arrays and mappings are decoded recursively as-is.
    """
    if isinstance(value, list):
        return [_firestore_decode(item) for item in value]
    if isinstance(value, dict):
        if set(value) == {_FIRESTORE_ARRAY_MARKER} and isinstance(
            value.get(_FIRESTORE_ARRAY_MARKER), list
        ):
            return [
                _firestore_decode(item)
                for item in value[_FIRESTORE_ARRAY_MARKER]
            ]
        return {
            str(key): _firestore_decode(nested)
            for key, nested in value.items()
        }
    return value


def _compact_backtest(backtest_state: Any) -> dict | None:
    if not isinstance(backtest_state, dict):
        return None
    compact = {
        "run_id": backtest_state.get("run_id"),
        "input_mode": backtest_state.get("input_mode"),
        "strategy": copy.deepcopy(backtest_state.get("strategy")),
        "metrics": copy.deepcopy(backtest_state.get("metrics")),
        "evaluation": copy.deepcopy(backtest_state.get("evaluation")),
    }
    return _json_safe({key: value for key, value in compact.items() if value is not None})


def _compact_research_result(result: Any) -> dict | None:
    if not isinstance(result, dict):
        return None
    compact = {
        "answer": result.get("answer", ""),
        "research": copy.deepcopy(result.get("research")),
        "rows": result.get("rows", 0),
        "narration": copy.deepcopy(result.get("narration")),
        "narration_error": result.get("narration_error", ""),
        # Evidence dataframes can be very large. The exact DSL and deterministic
        # textual audit remain available after reload; tables stay session-local.
        "studies": [],
    }
    return _json_safe(compact)


def compact_nl_chat(chat: dict, order_index: int = 0) -> dict:
    messages = []
    for message in chat.get("messages", []):
        if not isinstance(message, dict):
            continue
        compact = {
            key: copy.deepcopy(message.get(key))
            for key in ("role", "content", "created_at", "strategy_json")
            if message.get(key) is not None
        }
        backtest = _compact_backtest(message.get("backtest_state"))
        if backtest:
            compact["backtest_summary"] = backtest
        messages.append(_json_safe(compact))
    compact_chat = {
        "id": str(chat.get("id", "")),
        "title": str(chat.get("title", "New strategy chat")),
        "created_at": str(chat.get("created_at", "")),
        "messages": messages,
        "order_index": int(order_index),
    }
    preview_tutorial = chat.get("preview_tutorial")
    if isinstance(preview_tutorial, dict):
        compact_chat["preview_tutorial"] = _json_safe(
            copy.deepcopy(preview_tutorial)
        )
    active_request = chat.get("active_request")
    if isinstance(active_request, dict):
        compact_chat["active_request"] = _json_safe(copy.deepcopy(active_request))
    return compact_chat


def compact_lite_nl_chat(chat: dict, order_index: int = 0) -> dict:
    """Persist Lite NL source alongside its deterministic compiled strategy."""

    messages = []
    for message in chat.get("messages", []):
        if not isinstance(message, dict):
            continue
        compact = {
            key: copy.deepcopy(message.get(key))
            for key in (
                "role", "content", "created_at", "litescript", "strategy_json",
            )
            if message.get(key) is not None
        }
        backtest = _compact_backtest(message.get("backtest_state"))
        if backtest:
            compact["backtest_summary"] = backtest
        messages.append(_json_safe(compact))
    return {
        "id": str(chat.get("id", "")),
        "title": str(chat.get("title", "New Lite NL chat")),
        "created_at": str(chat.get("created_at", "")),
        "messages": messages,
        "order_index": int(order_index),
    }


def compact_research_chat(chat: dict, order_index: int = 0) -> dict:
    messages = []
    for message in chat.get("messages", []):
        if not isinstance(message, dict):
            continue
        compact = {
            key: copy.deepcopy(message.get(key))
            for key in ("role", "content", "created_at", "research_dsl")
            if message.get(key) is not None
        }
        result = _compact_research_result(message.get("research_result"))
        if result:
            compact["research_result"] = result
        messages.append(_json_safe(compact))
    return {
        "id": str(chat.get("id", "")),
        "title": str(chat.get("title", "New research question")),
        "created_at": str(chat.get("created_at", "")),
        "messages": messages,
        "order_index": int(order_index),
    }


def compact_dsl_project(project: dict, order_index: int = 0) -> dict:
    return _json_safe(
        {
            "id": str(project.get("id", "")),
            "title": str(project.get("title", "Untitled strategy")),
            "code": str(project.get("code", "")),
            "copilot_messages": copy.deepcopy(project.get("copilot_messages", [])),
            "created_at": str(project.get("created_at", "")),
            "order_index": int(order_index),
        }
    )


def compact_litescript_project(project: dict, order_index: int = 0) -> dict:
    """Persist LiteScript source and its last deterministic translation."""

    return _json_safe(
        {
            "id": str(project.get("id", "")),
            "title": str(project.get("title", "Untitled LiteScript")),
            "code": str(project.get("code", "")),
            "compiled_strategy": copy.deepcopy(project.get("compiled_strategy")),
            "created_at": str(project.get("created_at", "")),
            "order_index": int(order_index),
        }
    )


def compact_workspace(state: Any) -> dict:
    get = state.get
    preferences = {
        key: _json_safe(get(key))
        for key in PREFERENCE_KEYS
        if get(key) is not None
    }
    return {
        "version": STATE_VERSION,
        "preferences": preferences,
        "nl_chats": [
            compact_nl_chat(chat, index)
            for index, chat in enumerate(get("nl_chats", []))
            if isinstance(chat, dict) and chat.get("id")
        ],
        "lite_nl_chats": [
            compact_lite_nl_chat(chat, index)
            for index, chat in enumerate(get("lite_nl_chats", []))
            if isinstance(chat, dict) and chat.get("id")
        ],
        "research_chats": [
            compact_research_chat(chat, index)
            for index, chat in enumerate(get("research_chats", []))
            if isinstance(chat, dict) and chat.get("id")
        ],
        "dsl_projects": [
            compact_dsl_project(project, index)
            for index, project in enumerate(get("dsl_projects", []))
            if isinstance(project, dict) and project.get("id")
        ],
        "litescript_projects": [
            compact_litescript_project(project, index)
            for index, project in enumerate(get("litescript_projects", []))
            if isinstance(project, dict) and project.get("id")
        ],
    }


def workspace_fingerprint(workspace: dict) -> str:
    encoded = json.dumps(
        _json_safe(workspace),
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def workspace_save_required(
    fingerprint: str,
    last_saved_fingerprint: str | None,
    persistence_error: str | None = None,
) -> bool:
    """Return whether autosave must contact Firestore.

    A previous transient failure must force a retry even when the workspace has
    returned to the last known fingerprint. Otherwise the UI can retain a stale
    "cloud save unavailable" state forever without issuing another write.
    """

    return bool(str(persistence_error or "").strip()) or (
        fingerprint != str(last_saved_fingerprint or "")
    )


def persistence_enabled() -> bool:
    explicit = os.getenv("POCKETQUANT_PERSISTENCE_ENABLED")
    if explicit is not None:
        return explicit.strip().lower() in {"1", "true", "yes", "on"}
    return bool(os.getenv("K_SERVICE"))


@lru_cache(maxsize=1)
def _firestore_client():
    """Return one process-wide Firestore client.

    Firestore clients own native gRPC channels and background threads.  Creating
    a new client on every Streamlit rerun (including editor updates) leaks those
    resources until the Cloud Run process becomes unstable.  A client is
    thread-safe and the deployment project is immutable for the lifetime of a
    container, so one cached instance is the correct lifecycle here.
    """

    from google.cloud import firestore

    project = os.getenv("POCKETQUANT_FIRESTORE_PROJECT") or os.getenv(
        "GOOGLE_CLOUD_PROJECT"
    )
    return firestore.Client(project=project or None)


def _profile_reference(client, profile_id: str):
    return client.collection(PROFILE_COLLECTION).document(profile_id)


def _load_documents(profile_ref, collection_name: str) -> list[dict]:
    documents = []
    for snapshot in profile_ref.collection(collection_name).stream():
        value = _firestore_decode(snapshot.to_dict() or {})
        value.setdefault("id", snapshot.id)
        documents.append(value)
    documents.sort(key=lambda item: int(item.get("order_index", 0)))
    for document in documents:
        document.pop("order_index", None)
    return documents


def load_workspace(profile_id: str, client=None) -> dict | None:
    client = client or _firestore_client()
    profile_ref = _profile_reference(client, profile_id)
    profile = profile_ref.get()
    if not profile.exists:
        return None
    preference_snapshot = profile_ref.collection("state").document("preferences").get()
    preferences = (
        _firestore_decode(preference_snapshot.to_dict() or {})
        if preference_snapshot.exists
        else {}
    )
    preferences.pop("version", None)
    preferences.pop("updated_at", None)
    return {
        "version": STATE_VERSION,
        "preferences": preferences,
        "nl_chats": _load_documents(profile_ref, "nl_chats"),
        "lite_nl_chats": _load_documents(profile_ref, "lite_nl_chats"),
        "research_chats": _load_documents(profile_ref, "research_chats"),
        "dsl_projects": _load_documents(profile_ref, "dsl_projects"),
        "litescript_projects": _load_documents(
            profile_ref, "litescript_projects"
        ),
    }


def workspace_reset_requested(profile_id: str, client=None) -> bool:
    """Return whether an administrator requested a one-time workspace reset."""

    client = client or _firestore_client()
    snapshot = _profile_reference(client, profile_id).get()
    if not snapshot.exists:
        return False
    return bool((snapshot.to_dict() or {}).get(WORKSPACE_RESET_FIELD))


def consume_workspace_reset(profile_id: str, client=None) -> bool:
    """Clear only saved workspace data while preserving identity, usage, and billing."""

    client = client or _firestore_client()
    profile_ref = _profile_reference(client, profile_id)
    if not workspace_reset_requested(profile_id, client=client):
        return False

    references = []
    for collection_name in WORKSPACE_COLLECTIONS:
        references.extend(
            snapshot.reference
            for snapshot in profile_ref.collection(collection_name).stream()
        )
    for offset in range(0, len(references), 400):
        batch = client.batch()
        for reference in references[offset : offset + 400]:
            batch.delete(reference)
        batch.commit()

    profile_ref.set(
        {
            WORKSPACE_RESET_FIELD: False,
            "workspace_reset_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
        },
        merge=True,
    )
    return True


def _replace_collection(batch, collection_ref, documents: list[dict]) -> None:
    desired_ids = {str(document["id"]) for document in documents}
    for snapshot in collection_ref.stream():
        if snapshot.id not in desired_ids:
            batch.delete(snapshot.reference)
    for document in documents:
        payload = copy.deepcopy(document)
        document_id = str(payload.pop("id"))
        batch.set(collection_ref.document(document_id), _firestore_encode(payload))


def save_workspace(
    profile_id: str,
    identity: dict[str, Any],
    workspace: dict,
    client=None,
) -> None:
    client = client or _firestore_client()
    profile_ref = _profile_reference(client, profile_id)
    batch = client.batch()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    batch.set(
        profile_ref,
        {
            "display_name": str(identity.get("display_name") or "").strip(),
            "email": str(identity.get("email") or "").strip(),
            "auth_provider": str(identity.get("provider") or "").strip(),
            "version": STATE_VERSION,
            "updated_at": now,
        },
        merge=True,
    )
    preferences = copy.deepcopy(workspace.get("preferences", {}))
    preferences.update({"version": STATE_VERSION, "updated_at": now})
    batch.set(
        profile_ref.collection("state").document("preferences"),
        _firestore_encode(preferences),
    )
    _replace_collection(batch, profile_ref.collection("nl_chats"), workspace["nl_chats"])
    _replace_collection(
        batch,
        profile_ref.collection("lite_nl_chats"),
        workspace["lite_nl_chats"],
    )
    _replace_collection(
        batch,
        profile_ref.collection("research_chats"),
        workspace["research_chats"],
    )
    _replace_collection(
        batch,
        profile_ref.collection("dsl_projects"),
        workspace["dsl_projects"],
    )
    _replace_collection(
        batch,
        profile_ref.collection("litescript_projects"),
        workspace["litescript_projects"],
    )
    batch.commit()


def apply_workspace_to_state(workspace: dict | None, state: Any) -> None:
    if not isinstance(workspace, dict):
        return
    for key, value in workspace.get("preferences", {}).items():
        if key in PREFERENCE_KEYS:
            state[key] = copy.deepcopy(value)
    for key in (
        "nl_chats",
        "lite_nl_chats",
        "research_chats",
        "dsl_projects",
        "litescript_projects",
    ):
        value = workspace.get(key)
        if isinstance(value, list):
            state[key] = copy.deepcopy(value)
