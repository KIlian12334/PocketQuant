import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class FrontendEvaluationUiTests(unittest.TestCase):
    def test_dsl_and_natural_language_share_calibration_and_test_window(self):
        app = AppTest.from_file("frontend.py", default_timeout=30)
        app.session_state["workspace_mode"] = "DSL Coding"
        app.session_state["calibration_percent"] = 40
        app.session_state["test_window_percent"] = (41, 80)
        app.run()
        self.assertFalse(app.exception)

        dsl_calibration_toggle = next(
            toggle
            for toggle in app.toggle
            if toggle.label == "Use adaptive calibration period"
        )
        dsl_calibration = next(
            slider for slider in app.slider if slider.label == "Calibration history"
        )
        dsl_window = next(
            slider for slider in app.slider if slider.label == "Walk-forward test window"
        )
        self.assertTrue(dsl_calibration_toggle.value)
        self.assertEqual(dsl_calibration.value, 40)
        self.assertEqual(dsl_window.value, (41, 80))

        app = AppTest.from_file("frontend.py", default_timeout=30)
        app.session_state["workspace_mode"] = "Natural Language"
        app.session_state["calibration_percent"] = 40
        app.session_state["test_window_percent"] = (41, 80)
        app.run()
        self.assertFalse(app.exception)

        nl_calibration = next(
            slider for slider in app.slider if slider.label == "Calibration history"
        )
        nl_window = next(
            slider for slider in app.slider if slider.label == "Walk-forward test window"
        )
        self.assertEqual(nl_calibration.value, 40)
        self.assertEqual(nl_window.value, (41, 80))

    def test_litescript_and_academy_are_independent_workspaces(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        for expected in (
            'app_mode == "LiteScript"',
            'app_mode == "LiteScript Academy"',
            "def render_litescript_editor()",
            "def render_litescript_compiler_panel(source: str)",
            "def render_litescript_academy()",
            "def render_evaluation_summary(evaluation: dict)",
            "compile_litescript(",
            'key="litescript_run_backtest"',
            'key="litescript_compile_preview"',
            'widget_key = f"litescript_source_{editor_version}"',
            "Exact compiled Quant Script",
        ):
            self.assertIn(expected, source)

        app = AppTest.from_file("frontend.py", default_timeout=30)
        app.session_state["workspace_mode"] = "LiteScript"
        app.run()
        self.assertFalse(app.exception)
        self.assertIn("Run Backtest", [button.label for button in app.button])
        self.assertIn("Compile preview", [button.label for button in app.button])

        academy = AppTest.from_file("frontend.py", default_timeout=30)
        academy.session_state["workspace_mode"] = "LiteScript Academy"
        academy.run()
        self.assertFalse(academy.exception)
        self.assertIn(
            "Try it in LiteScript",
            [button.label for button in academy.button],
        )

    def test_lite_nl_is_an_independent_chat_workspace(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        for expected in (
            'app_mode == "Lite NL"',
            "def render_lite_nl_workspace()",
            "request_litescript(",
            'input_mode="Lite NL"',
            "View LiteScript",
        ):
            self.assertIn(expected, source)

        app = AppTest.from_file("frontend.py", default_timeout=30)
        app.session_state["workspace_mode"] = "Lite NL"
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Lite NL" in block.value for block in app.markdown))
        self.assertIn("New Chat", [button.label for button in app.button])

    def test_prompt_variants_and_confidence_ui_are_removed(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        for removed_text in (
            "selected_strategy_variant_count",
            "Prompt Robustness",
            "Variants tested",
            "Highest simulated return",
            "request_strategy_variants",
            "train_test_enabled",
            "train_percent",
        ):
            self.assertNotIn(removed_text, source)

    def test_model_settings_offer_three_isolated_capability_levels(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        self.assertIn('"Normal"', source)
        self.assertIn('"Advanced functions"', source)
        self.assertIn(
            '"Advanced functions + portfolios and complex multi-asset strategies"',
            source,
        )
        self.assertIn('key="strategy_capability_mode"', source)
        self.assertNotIn('key="advanced_features_enabled"', source)

    def test_workspaces_use_one_page_scroll_without_fixed_chat_frames(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        self.assertNotIn('st.title("PocketQuant Backtesting Terminal")', source)
        self.assertNotIn("height=900", source)
        self.assertIn('[class*="st-key-nl_chat_history_"]', source)
        self.assertIn('[class*="st-key-research_chat_history_"]', source)
        self.assertIn("with st.sidebar:", source)
        self.assertIn('key="workspace_mode_switch_shell"', source)

    def test_top_workspace_switch_contains_profile_and_plan_controls(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        self.assertIn("def _profile_settings_dialog()", source)
        self.assertIn('PROFILE_NAV_OPTION = "Profile"', source)
        self.assertIn("workspace_navigation_options = [*workspace_options, PROFILE_NAV_OPTION]", source)
        self.assertIn('key="workspace_navigation"', source)
        self.assertIn("on_change=_handle_workspace_navigation_change", source)
        dialog_decorator = source.split('@st.dialog(', 1)[1].split(')', 1)[0]
        self.assertNotIn("icon=", dialog_decorator)
        self.assertIn('key="profile_sign_out"', source)
        self.assertIn('key="profile_refresh_subscription_status"', source)
        self.assertNotIn('key="workspace_profile"', source)
        self.assertNotIn('key="profile_menu_button"', source)
        self.assertNotIn('with st.popover(\n        "Profile"', source)

    def test_authenticated_app_uses_the_landing_preview_visual_system(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        for shared_token in (
            "--pq-ink: #101114",
            "--pq-muted: #6f727a",
            "--pq-blue: #5065f5",
            "--pq-violet: #9963e9",
            "--pq-cyan: #28bfcb",
            "background: #efeff1",
            "border: 1px solid #e5e6e8",
        ):
            self.assertIn(shared_token, source)
        self.assertIn('[data-testid="stSidebar"] > div:first-child', source)
        self.assertIn(
            '.st-key-workspace_mode_switch_shell [data-testid="stSegmentedControl"] button p',
            source,
        )
        self.assertIn("width: fit-content", source)
        self.assertIn("background: transparent", source)
        self.assertIn("word-break: keep-all", source)

    def test_free_preview_is_guided_and_quant_script_branded(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        for expected_text in (
            "YOUR FIRST BACKTEST · ABOUT 60 SECONDS",
            "Choose. Click. See the result.",
            "What would you like to test?",
            "Which idea should go first?",
            "Run my first backtest",
            "Now let's merge the two ideas",
            "Merge Momentum + RSI",
            "How do you want to continue?",
            "Test your own strategy now — simply describe it",
            "Add risk management",
            "of 5 free prompts remaining",
            "Quant Script · 20 min",
            "View Quant Script",
            "claim_free_nl_prompt",
        ):
            self.assertIn(expected_text, source)
        for preset in (
            '("BTC-USD", "momentum")',
            '("BTC-USD", "rsi")',
            '("ETH-USD", "momentum")',
            '("ETH-USD", "rsi")',
        ):
            self.assertIn(preset, source)
        self.assertIn(
            '"DSL Coding": "Quant Script"',
            source,
        )
        self.assertNotIn('st.markdown("## PocketQuant Beta")', source)

    def test_chat_progress_result_focus_and_failure_recovery_are_explicit(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        self.assertIn("PocketQuant is building your backtest", source)
        self.assertIn("def _scroll_to_chat_result(run_id: str)", source)
        self.assertIn('block: "start"', source)
        self.assertIn("_nl_scroll_to_result_run_id", source)
        self.assertIn("def _finish_natural_language_request()", source)
        self.assertIn("This test was interrupted before PocketQuant could produce a result", source)
        action_body = source.split("if action is not None:", 1)[1]
        action_start = action_body.split("if effective_input_mode == \"Strategy JSON\":", 1)[0]
        self.assertNotIn('pending_nl_chat_message = ""', action_start)

    def test_chat_reconnect_does_not_auto_restore_or_insert_saved_result_cards(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        natural_chat = source.split(
            "def render_natural_language_chat_workspace", 1
        )[1].split("def _attach_lite_nl_restored_backtest", 1)[0]
        lite_chat = source.split("def render_lite_nl_workspace", 1)[1].split(
            "def render_result_review_panel", 1
        )[0]
        self.assertNotIn("_auto_restore_chats", natural_chat)
        self.assertNotIn("render_saved_backtest_summary(", natural_chat)
        self.assertNotIn("_render_lite_nl_saved_summary(", lite_chat)
        self.assertIn("Full in-memory results stay attached", natural_chat)

    def test_frontend_tables_do_not_use_native_arrow_serialization(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        self.assertIn("def _render_safe_dataframe", source)
        self.assertIn("preview.to_html(", source)
        self.assertNotIn("st.dataframe(", source)

    def test_free_preview_starts_with_a_bounded_simulation(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        preset_block = source.split("FREE_PREVIEW_PROMPTS =", 1)[1].split(
            "FREE_PREVIEW_TUTORIAL_STAGES", 1
        )[0]
        self.assertEqual(preset_block.count("15% maximum strategy drawdown"), 4)
        self.assertEqual(preset_block.count("stop loss"), 4)
        self.assertNotIn("Do not add risk-management rules yet", preset_block)

    def test_landing_has_a_native_login_recovery_control(self):
        source = Path("landing_page.py").read_text(encoding="utf-8")
        self.assertIn("Reload sign-in controls", source)
        self.assertIn("_auth_controls_render", source)
        self.assertIn('key=f"firebase_auth_gate_{auth_render}"', source)
        self.assertIn('key=f"firebase_auth_bootstrap_{auth_render}"', source)
        self.assertIn("showControls=False", source)
        self.assertIn("bootstrap_event == \"authenticated\"", source)
        self.assertIn('auth_event == "signed_out"', source)
        self.assertIn("Restoring your existing session", source)

    def test_backtester_modules_are_not_reloaded_during_user_requests(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        loader = source.split("def load_backtester_module():", 1)[1].split(
            "@st.cache_resource", 1
        )[0]
        self.assertNotIn("importlib.reload", loader)
        self.assertIn("return backtester_v5", loader)

    def test_verified_access_does_not_downgrade_on_a_transient_read_failure(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        resolver = source.split("def _current_access_tier", 1)[1].split(
            "def _can_access_live_terminal", 1
        )[0]
        self.assertIn("entitlement_read_failed", resolver)
        self.assertIn("previous_tier in verified_tiers", resolver)
        self.assertIn("return previous_tier", resolver)

    def test_account_switch_clears_workspace_and_checkout_state(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        self.assertIn("def _reset_session_for_account_transition()", source)
        self.assertIn("for key in list(st.session_state.keys())", source)
        authentication_branch = source.split(
            'auth_result.get("event") == "authenticated"', 1
        )[1].split("st.stop()", 1)[0]
        self.assertLess(
            authentication_branch.index("_reset_session_for_account_transition()"),
            authentication_branch.index("st.session_state.auth_uid"),
        )
        signout_function = source.split("def _sign_out_current_user()", 1)[1].split(
            "render_access_gate()", 1
        )[0]
        self.assertIn("_reset_session_for_account_transition()", signout_function)

    def test_failed_cloud_restore_cannot_open_and_autosave_default_state(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        loader = source.split("def _load_cloud_workspace_once()", 1)[1].split(
            "def _autosave_cloud_workspace", 1
        )[0]
        self.assertIn("return False", loader)
        self.assertNotIn("_cloud_workspace_loaded = True\n        st.session_state._cloud_persistence_error", loader)
        self.assertIn("if not _load_cloud_workspace_once():", source)
        self.assertIn("Retry workspace restore", source)

    def test_free_checkout_uses_a_dialog_without_nested_upgrade_expanders(self):
        source = Path("frontend.py").read_text(encoding="utf-8")
        self.assertIn('@st.dialog("Unlock PocketQuant", width="large")', source)
        self.assertIn("def _free_upgrade_dialog()", source)
        self.assertIn('"Open Stripe Checkout"', source)
        self.assertNotIn(
            'with st.expander("Unlock the full workspace · €6.99/month"',
            source,
        )


if __name__ == "__main__":
    unittest.main()
