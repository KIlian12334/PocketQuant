from pathlib import Path

import auth_service


def test_firebase_web_config_can_be_overridden(monkeypatch):
    monkeypatch.setenv("POCKETQUANT_FIREBASE_PROJECT", "example-project")
    monkeypatch.setenv("POCKETQUANT_FIREBASE_AUTH_DOMAIN", "auth.example.test")

    config = auth_service.firebase_web_config()

    assert config["projectId"] == "example-project"
    assert config["authDomain"] == "auth.example.test"
    assert config["apiKey"]


def test_auth_component_supports_google_email_and_streamlit_protocol():
    html = (Path(__file__).parent / "auth_component" / "index.html").read_text(
        encoding="utf-8"
    )

    assert "signInWithPopup" in html
    assert "signInWithEmailAndPassword" in html
    assert "createUserWithEmailAndPassword" in html
    assert "streamlit:componentReady" in html
    assert "streamlit:setComponentValue" in html
    assert "getIdToken(true)" in html
    assert 'setValue({ event: "signed_out" })' in html
    assert 'class="google-mark"' in html
    assert "showControls" in html
    assert "setControlsVisible" in html
    assert 'class="auth" style="display: none"' in html
    assert "let controlsVisible = false" in html
    assert 'event: "auth_error"' in html
    assert "Session restore timed out" in html
    assert html.index("streamlit:componentReady") < html.index("loadFirebase()")


def test_login_landing_contains_preview_and_unchanged_auth_gate():
    source = (Path(__file__).parent / "landing_page.py").read_text(
        encoding="utf-8"
    )

    assert "If you can describe your idea" in source
    assert "Wait about 20 seconds" in source
    assert "Paid beta / available now" in source
    assert "Waitlist / no payment" in source
    assert "pq-terminal" in source
    assert "waitlist_service.join_waitlist" in source
    assert "auth_component(" in source
    assert 'key=f"firebase_auth_bootstrap_{auth_render}"' in source
    assert "showControls=False" in source
    assert "bootstrap_event == \"authenticated\"" in source
    assert 'key=f"firebase_auth_gate_{auth_render}"' in source
    assert "showControls=True" in source
    assert "Reload sign-in controls" in source
    assert 'auth_event == "signed_out"' in source
    assert "Restoring your existing session" in source


def test_frontend_uses_versioned_auth_component_to_avoid_stale_browser_ui():
    source = (Path(__file__).parent / "frontend.py").read_text(encoding="utf-8")

    assert '"pocketquant_firebase_auth_v2"' in source
