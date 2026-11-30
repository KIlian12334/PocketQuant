from types import SimpleNamespace

import pytest

import waitlist_service


class FakeDocument:
    def __init__(self, existing=None):
        self.existing = existing
        self.writes = []

    def get(self):
        return SimpleNamespace(exists=self.existing is not None, to_dict=lambda: self.existing)

    def set(self, payload, merge=False):
        self.writes.append((payload, merge))


class FakeCollection:
    def __init__(self, document):
        self.fake_document = document
        self.document_id = None

    def document(self, document_id):
        self.document_id = document_id
        return self.fake_document


class FakeClient:
    def __init__(self, document):
        self.fake_collection = FakeCollection(document)
        self.collection_name = None

    def collection(self, name):
        self.collection_name = name
        return self.fake_collection


def test_waitlist_rejects_invalid_email_and_missing_consent():
    with pytest.raises(ValueError, match="valid email"):
        waitlist_service.validate_email("not-an-email")
    with pytest.raises(ValueError, match="Confirm"):
        waitlist_service.join_waitlist(
            "person@example.com",
            marketing_consent=False,
            client=FakeClient(FakeDocument()),
        )


def test_waitlist_signup_is_normalized_private_and_discount_eligible():
    document = FakeDocument()
    client = FakeClient(document)
    result = waitlist_service.join_waitlist(
        "  Person@Example.COM ", marketing_consent=True, client=client
    )
    assert client.collection_name == waitlist_service.WAITLIST_COLLECTION
    assert client.fake_collection.document_id != "person@example.com"
    assert len(client.fake_collection.document_id) == 40
    payload, merge = document.writes[-1]
    assert merge is True
    assert payload["email"] == "person@example.com"
    assert payload["release_reminder_requested"] is True
    assert payload["founding_lifetime_discount_eligible"] is True
    assert result["already_joined"] is False


def test_repeat_signup_preserves_original_created_at():
    document = FakeDocument(
        {"email": "person@example.com", "created_at": "2026-08-01T10:00:00+00:00"}
    )
    result = waitlist_service.join_waitlist(
        "person@example.com", marketing_consent=True, client=FakeClient(document)
    )
    assert result["already_joined"] is True
    assert result["created_at"] == "2026-08-01T10:00:00+00:00"
