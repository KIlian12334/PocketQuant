import copy

import cloud_persistence


def test_firebase_profile_ids_are_stable_and_user_specific():
    first = cloud_persistence.profile_document_id_from_uid("firebase-user-1")
    assert first == cloud_persistence.profile_document_id_from_uid("firebase-user-1")
    assert first != cloud_persistence.profile_document_id_from_uid("firebase-user-2")
    assert len(first) == 40
    assert "firebase-user" not in first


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
    research_result = workspace["research_chats"][0]["messages"][0]["research_result"]
    assert research_result["studies"] == []
    assert workspace["dsl_projects"][0]["code"] == '{"strategy_id":"trend"}'


def test_apply_workspace_restores_preferences_and_project_collections():
    workspace = {
        "preferences": {
            "active_dsl_project_id": "dsl-1",
            "workspace_mode": "DSL Coding",
            "not_a_supported_preference": "ignored",
        },
        "nl_chats": [{"id": "chat-1"}],
        "research_chats": [{"id": "research-1"}],
        "dsl_projects": [{"id": "dsl-1", "code": "{}"}],
    }
    original = copy.deepcopy(workspace)
    state = {}

    cloud_persistence.apply_workspace_to_state(workspace, state)

    assert state["active_dsl_project_id"] == "dsl-1"
    assert state["workspace_mode"] == "DSL Coding"
    assert "not_a_supported_preference" not in state
    assert state["nl_chats"] == [{"id": "chat-1"}]
    state["nl_chats"][0]["id"] = "changed"
    assert workspace == original


def test_empty_account_collections_replace_stale_browser_state():
    state = {
        "nl_chats": [{"id": "another-users-chat"}],
        "research_chats": [{"id": "another-users-research"}],
        "dsl_projects": [{"id": "another-users-project"}],
    }

    cloud_persistence.apply_workspace_to_state(
        {
            "preferences": {},
            "nl_chats": [],
            "research_chats": [],
            "dsl_projects": [],
        },
        state,
    )

    assert state == {
        "nl_chats": [],
        "research_chats": [],
        "dsl_projects": [],
    }
