import json
from pathlib import Path

import legal_terms
from streamlit.testing.v1 import AppTest


def _profile() -> dict[str, str]:
    return {
        "legal_name": "Example Operator",
        "street": "Example Street 1",
        "postal_city": "10115 Berlin",
        "country": "Germany",
        "email": "support@example.test",
        "phone": "+49 30 123456",
        "terms_effective_date": "26.07.2026",
        "dispute_resolution_participation": "not_willing",
    }


def test_profile_requires_every_public_provider_field():
    profile = _profile()
    assert legal_terms.legal_profile_is_complete(profile)
    profile.pop("street")
    assert not legal_terms.legal_profile_is_complete(profile)


def test_profile_loader_rejects_invalid_json():
    assert legal_terms.load_legal_profile("not json") == {}
    assert legal_terms.load_legal_profile(json.dumps(_profile())) == _profile()


def test_terms_cover_subscription_scope_and_consumer_information():
    content = legal_terms.terms_markdown(_profile())
    assert "6,99 € pro Monat" in content
    assert "kein Live Terminal" in content
    assert "keine Anlageberatung" in content
    assert "vierzehn Tagen" in content
    assert "Muster-Widerrufsformular" in content
    assert "app.link.com" in content
    assert "Example Operator" in content
    assert "als alleinige Grundlage einer realen Anlageentscheidung" in content
    assert "Für die Haftung gelten die gesetzlichen Vorschriften." in content
    assert "Bei leicht fahrlässiger Verletzung" not in content


def test_public_legal_urls_are_stable_and_public():
    urls = legal_terms.public_legal_urls("https://example.test/")
    assert urls == {
        "imprint": "https://example.test/?legal=imprint",
        "privacy": "https://example.test/?legal=privacy",
        "terms": "https://example.test/?legal=terms",
    }


def test_terms_page_renders_before_the_access_gate(monkeypatch):
    monkeypatch.setenv(
        legal_terms.LEGAL_PROFILE_ENV,
        json.dumps(_profile()),
    )
    monkeypatch.setenv("POCKETQUANT_ACCESS_GATE", "true")
    app = AppTest.from_file("frontend.py", default_timeout=30)
    app.query_params["legal"] = "terms"
    app.run()
    assert not app.exception
    markdown = "\n".join(element.value for element in app.markdown)
    assert "Nutzungsbedingungen und Widerrufsbelehrung" in markdown
    assert "PocketQuant Beta" not in markdown


def test_subscriber_sidebar_has_an_explicit_cancellation_action():
    source = Path("frontend.py").read_text(encoding="utf-8")
    assert '"Abo bei Link verwalten oder kündigen"' in source
    assert '"Verträge bei Link verwalten oder kündigen"' in source
    assert '"Vertrag widerrufen"' in source
    assert 'MANAGED_SUBSCRIPTION_URL = "https://app.link.com/"' in source
    assert "create_customer_portal_session" not in source
