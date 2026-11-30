import copy
import json

import numpy as np

import cloud_persistence


def test_workspace_save_retries_after_transient_error_even_without_new_changes():
    fingerprint = "same-workspace"
    assert not cloud_persistence.workspace_save_required(
        fingerprint,
        fingerprint,
        None,
    )
    assert cloud_persistence.workspace_save_required(
        fingerprint,
        fingerprint,
        "temporary Firestore failure",
    )
    assert cloud_persistence.workspace_save_required(
        "new-workspace",
        fingerprint,
        None,
    )


def test_firestore_encoding_round_trips_nested_strategy_arrays():
    strategy = {
        "entry_if": [["(1)_true", "(2)_true"], ["(3)_true"]],
        "active_conditions": {"buy_if_all": [["a", "b"]]},
    }

    encoded = cloud_persistence._firestore_encode(strategy)

    def assert_no_direct_nested_arrays(value):
        if isinstance(value, list):
            assert not any(isinstance(item, list) for item in value)
            for item in value:
                assert_no_direct_nested_arrays(item)
        elif isinstance(value, dict):
            for item in value.values():
                assert_no_direct_nested_arrays(item)

    assert_no_direct_nested_arrays(encoded)
    assert cloud_persistence._firestore_decode(encoded) == strategy


def test_firestore_decoder_keeps_legacy_unencoded_documents_compatible():
    legacy = {"messages": [{"role": "user", "tags": ["one", "two"]}]}
    assert cloud_persistence._firestore_decode(legacy) == legacy


def test_json_safe_normalizes_nonfinite_and_numpy_scalars_recursively():
    value = {
        "native": [float("nan"), float("inf"), float("-inf")],
        "numpy": {
            "finite": np.float32(1.25),
            "nan": np.float64(np.nan),
            "positive_infinity": np.float32(np.inf),
            "negative_infinity": np.float64(-np.inf),
            "count": np.int64(7),
            "enabled": np.bool_(True),
        },
    }

    safe = cloud_persistence._json_safe(value)

    assert safe == {
        "native": [None, None, None],
        "numpy": {
            "finite": 1.25,
            "nan": None,
            "positive_infinity": None,
            "negative_infinity": None,
            "count": 7,
            "enabled": True,
        },
    }
    assert json.loads(json.dumps(safe, allow_nan=False)) == safe


def test_agent_workspace_graph_and_run_data_round_trip_through_strict_json():
    graph = {
        "nodes": [
            {
                "id": "backtest-1",
                "type": "backtest",
                "status": "Complete",
                "payload": {
                    "run_id": np.int64(42),
                    "metrics": {
                        "total_return_pct": np.float64(8.5),
                        "max_drawdown_pct": np.float32(-3.25),
                        "sharpe": np.float64(np.nan),
                        "profit_factor": np.float64(np.inf),
                    },
                    "evaluation": {
                        "fold_scores": [np.float32(0.4), np.float64(-np.inf)],
                        "passed": np.bool_(False),
                    },
                },
            }
        ],
        "edges": [],
    }
    state = {
        "active_agent_workspace_id": "workspace-1",
        "agent_workspace_graph": graph,
        "agent_workspaces": [
            {
                "id": "workspace-1",
                "name": "Momentum research",
                "graph": graph,
                "messages": [],
                "run": {
                    "status": "running",
                    "run_id": "run-42",
                    "objective": "Build a BTC momentum portfolio",
                    "updated_at": "2026-08-18T00:00:00+00:00",
                    "research": [{"key": "r1", "status": "succeeded"}],
                },
            }
        ],
    }

    workspace = cloud_persistence.compact_workspace(state)
    serialized = json.dumps(workspace, allow_nan=False, sort_keys=True)
    restored = json.loads(serialized)
    restored_payload = restored["preferences"]["agent_workspaces"][0]["graph"][
        "nodes"
    ][0]["payload"]

    assert restored == workspace
    assert restored_payload["run_id"] == 42
    assert restored_payload["metrics"] == {
        "total_return_pct": 8.5,
        "max_drawdown_pct": -3.25,
        "sharpe": None,
        "profit_factor": None,
    }
    assert restored_payload["evaluation"] == {
        "fold_scores": [0.4000000059604645, None],
        "passed": False,
    }
    assert restored["preferences"]["agent_workspaces"][0]["run"] == {
        "status": "running",
        "run_id": "run-42",
        "objective": "Build a BTC momentum portfolio",
        "updated_at": "2026-08-18T00:00:00+00:00",
        "research": [{"key": "r1", "status": "succeeded"}],
    }
    assert cloud_persistence.workspace_fingerprint(workspace)


def test_agent_run_lease_allows_one_owner_and_expires(monkeypatch):
    from google.cloud import firestore

    class Snapshot:
        def __init__(self, document):
            self.document = document
            self.exists = bool(document.data)

        def to_dict(self):
            return copy.deepcopy(self.document.data)

    class Document:
        def __init__(self):
            self.data = {}

        def get(self, transaction=None):
            return Snapshot(self)

    class Collection:
        def __init__(self, document):
            self._document = document

        def document(self, document_id):
            return self._document

    class Profile:
        def __init__(self, document):
            self._document = document

        def collection(self, name):
            assert name == "agent_runs"
            return Collection(self._document)

    class Transaction:
        def set(self, reference, payload):
            reference.data = copy.deepcopy(payload)

    class Client:
        def transaction(self):
            return Transaction()

    document = Document()
    profile = Profile(document)
    monkeypatch.setattr(firestore, "transactional", lambda function: function)
    monkeypatch.setattr(
        cloud_persistence,
        "_profile_reference",
        lambda client, profile_id: profile,
    )
    client = Client()

    assert cloud_persistence.claim_agent_run(
        "profile", "workspace", "run", "owner-a", client=client
    )
    assert not cloud_persistence.claim_agent_run(
        "profile", "workspace", "run", "owner-b", client=client
    )
    document.data["expires_at"] = "2000-01-01T00:00:00+00:00"
    assert cloud_persistence.claim_agent_run(
        "profile", "workspace", "run", "owner-b", client=client
    )
    cloud_persistence.release_agent_run(
        "profile", "workspace", "run", "owner-a", client=client
    )
    assert document.data["status"] == "running"
    cloud_persistence.release_agent_run(
        "profile", "workspace", "run", "owner-b", client=client
    )
    assert document.data["status"] == "released"


def test_firebase_profile_ids_are_stable_and_user_specific():
    first = cloud_persistence.profile_document_id_from_uid("firebase-user-1")
    assert first == cloud_persistence.profile_document_id_from_uid("firebase-user-1")
    assert first != cloud_persistence.profile_document_id_from_uid("firebase-user-2")
    assert len(first) == 40
    assert "firebase-user" not in first


def test_firestore_client_is_reused_across_streamlit_reruns(monkeypatch):
    from google.cloud import firestore

    created = []
    monkeypatch.setattr(
        firestore,
        "Client",
        lambda project=None: created.append(project) or object(),
    )
    monkeypatch.setenv("POCKETQUANT_FIRESTORE_PROJECT", "pocketquant-test")
    cloud_persistence._firestore_client.cache_clear()
    try:
        first = cloud_persistence._firestore_client()
        second = cloud_persistence._firestore_client()
    finally:
        cloud_persistence._firestore_client.cache_clear()

    assert first is second
    assert created == ["pocketquant-test"]


def test_compact_workspace_keeps_reconstructable_state_without_large_frames():
    state = {
        "active_nl_chat_id": "chat-1",
        "education_completed_ids": ["intro"],
        "nl_chats": [
            {
                "id": "chat-1",
                "title": "RSI test",
                "preview_tutorial": {
                    "asset": "BTC-USD",
                    "strategy": "rsi",
                    "stage": "first_complete",
                },
                "active_request": {
                    "prompt": "Test RSI recovery",
                    "started_at": "2026-08-05T12:00:00+00:00",
                },
                "messages": [
                    {
                        "role": "assistant",
                        "content": "Backtest complete.",
                        "strategy_json": {"strategy_id": "rsi"},
                        "backtest_state": {
                            "run_id": "run-1",
                            "strategy": {"strategy_id": "rsi"},
                            "metrics": {"return_pct": 1.2},
                            "compiled_df": object(),
                        },
                    }
                ],
            }
        ],
        "lite_nl_chats": [
            {
                "id": "lite-chat-1",
                "title": "Readable RSI",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "LiteScript compiled.",
                        "litescript": "btc = asset(BTCUSD, 1h)\nentry = close(btc) > 0",
                        "strategy_json": {"strategy_id": "lite-rsi"},
                        "backtest_state": {
                            "run_id": "lite-run-1",
                            "strategy": {"strategy_id": "lite-rsi"},
                            "metrics": {"total_return_pct": 1.0},
                            "compiled_df": object(),
                        },
                    }
                ],
            }
        ],
        "research_chats": [
            {
                "id": "research-1",
                "title": "Gold research",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "Historical result.",
                        "research_result": {
                            "answer": "Historical result.",
                            "research": {"research_id": "gold"},
                            "studies": [{"frame": object()}],
                        },
                    }
                ],
            }
        ],
        "dsl_projects": [
            {
                "id": "dsl-1",
                "title": "Trend",
                "code": '{"strategy_id":"trend"}',
                "copilot_messages": [],
            }
        ],
        "litescript_projects": [
            {
                "id": "lite-1",
                "title": "Readable trend",
                "code": "entry = close(asset(btcusd, 1h)) > 0",
                "compiled_strategy": {"strategy_id": "readable"},
            }
        ],
    }

    workspace = cloud_persistence.compact_workspace(state)

    saved_message = workspace["nl_chats"][0]["messages"][0]
    assert saved_message["backtest_summary"]["run_id"] == "run-1"
    assert "compiled_df" not in saved_message["backtest_summary"]
    assert workspace["nl_chats"][0]["preview_tutorial"] == {
        "asset": "BTC-USD",
        "strategy": "rsi",
        "stage": "first_complete",
    }
    assert workspace["nl_chats"][0]["active_request"]["prompt"] == "Test RSI recovery"
    lite_message = workspace["lite_nl_chats"][0]["messages"][0]
    assert lite_message["litescript"].startswith("btc = asset")
    assert lite_message["backtest_summary"]["run_id"] == "lite-run-1"
    assert "compiled_df" not in lite_message["backtest_summary"]
    research_result = workspace["research_chats"][0]["messages"][0]["research_result"]
    assert research_result["studies"] == []
    assert workspace["dsl_projects"][0]["code"] == '{"strategy_id":"trend"}'
    assert workspace["litescript_projects"][0]["code"].startswith("entry =")
    assert workspace["litescript_projects"][0]["compiled_strategy"] == {
        "strategy_id": "readable"
    }


def test_apply_workspace_restores_preferences_and_project_collections():
    workspace = {
        "preferences": {
            "active_dsl_project_id": "dsl-1",
            "active_litescript_project_id": "lite-1",
            "litescript_education_chapter_id": "first_script",
            "workspace_mode": "DSL Coding",
            "not_a_supported_preference": "ignored",
        },
        "nl_chats": [{"id": "chat-1"}],
        "research_chats": [{"id": "research-1"}],
        "dsl_projects": [{"id": "dsl-1", "code": "{}"}],
        "litescript_projects": [{"id": "lite-1", "code": "entry = true"}],
    }
    original = copy.deepcopy(workspace)
    state = {}

    cloud_persistence.apply_workspace_to_state(workspace, state)

    assert state["active_dsl_project_id"] == "dsl-1"
    assert state["active_litescript_project_id"] == "lite-1"
    assert state["litescript_education_chapter_id"] == "first_script"
    assert state["workspace_mode"] == "DSL Coding"
    assert "not_a_supported_preference" not in state
    assert state["nl_chats"] == [{"id": "chat-1"}]
    state["nl_chats"][0]["id"] = "changed"
    assert workspace == original


def test_empty_account_collections_replace_stale_browser_state():
    state = {
        "nl_chats": [{"id": "another-users-chat"}],
        "lite_nl_chats": [{"id": "another-users-lite-nl-chat"}],
        "research_chats": [{"id": "another-users-research"}],
        "dsl_projects": [{"id": "another-users-project"}],
        "litescript_projects": [{"id": "another-users-lite-project"}],
    }

    cloud_persistence.apply_workspace_to_state(
        {
            "preferences": {},
            "nl_chats": [],
            "lite_nl_chats": [],
            "research_chats": [],
            "dsl_projects": [],
            "litescript_projects": [],
        },
        state,
    )

    assert state == {
        "nl_chats": [],
        "lite_nl_chats": [],
        "research_chats": [],
        "dsl_projects": [],
        "litescript_projects": [],
    }


def test_one_time_workspace_reset_preserves_non_workspace_subcollections(monkeypatch):
    deleted = []
    requested_collections = []
    profile_updates = []

    class DocumentReference:
        def __init__(self, path):
            self.path = path

    class Snapshot:
        def __init__(self, reference):
            self.reference = reference

    class Collection:
        def __init__(self, name):
            self.name = name

        def stream(self):
            return [Snapshot(DocumentReference(f"{self.name}/saved-document"))]

    class ProfileReference:
        def collection(self, name):
            requested_collections.append(name)
            return Collection(name)

        def set(self, payload, merge=False):
            profile_updates.append((payload, merge))

    class Batch:
        def delete(self, reference):
            deleted.append(reference.path)

        def commit(self):
            return None

    class Client:
        def batch(self):
            return Batch()

    profile_reference = ProfileReference()
    monkeypatch.setattr(
        cloud_persistence,
        "workspace_reset_requested",
        lambda profile_id, client=None: True,
    )
    monkeypatch.setattr(
        cloud_persistence,
        "_profile_reference",
        lambda client, profile_id: profile_reference,
    )

    assert cloud_persistence.consume_workspace_reset("profile", client=Client())
    assert requested_collections == list(cloud_persistence.WORKSPACE_COLLECTIONS)
    assert deleted == [
        f"{name}/saved-document" for name in cloud_persistence.WORKSPACE_COLLECTIONS
    ]
    assert all(not path.startswith("usage/") for path in deleted)
    assert all(not path.startswith("billing/") for path in deleted)
    assert profile_updates[0][0][cloud_persistence.WORKSPACE_RESET_FIELD] is False
    assert profile_updates[0][1] is True
