import copy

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
