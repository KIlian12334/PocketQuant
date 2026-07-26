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
