import os

os.environ.setdefault("LLM_MODE", "extractive")

from app.auth import allowed_teams, get_team


def test_spec_keys_resolve_server_side():
    assert get_team("hr_key") == "hr"
    assert get_team("finance_key") == "finance"
    assert get_team("general_key") == "general"
    assert allowed_teams("general") == {"all"}
    # Legacy aliases keep working and see the same teams.
    assert get_team("test-hr-key-1") == "hr"
    assert get_team("test-all-key-1") == "general"


def test_revoked_key_is_rejected():
    os.environ["REVOKED_KEYS_JSON"] = '["revoked-key-1"]'
    try:
        assert get_team("revoked-key-1") is None
    finally:
        os.environ.pop("REVOKED_KEYS_JSON", None)
