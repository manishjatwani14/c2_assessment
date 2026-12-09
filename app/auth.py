"""Server-side API-key -> team mapping.

Team is NEVER taken from the question, tool args, or prompt.
Only this module decides what a caller may see.
"""
import os

# Default dev keys. Override via env in production.
# Spec keys (hr_key / finance_key / general_key) are first-class;
# legacy test-*-key-1 aliases are kept for backwards compatibility.
_DEFAULT_KEYS = {
    "hr_key": "hr",
    "finance_key": "finance",
    "general_key": "general",
    os.getenv("API_KEY_HR", "test-hr-key-1"): "hr",
    os.getenv("API_KEY_FINANCE", "test-fin-key-1"): "finance",
    os.getenv("API_KEY_ALL", "test-all-key-1"): "general",
}


def _revoked_keys() -> set[str]:
    import json

    raw = os.getenv("REVOKED_KEYS_JSON", "")
    if raw:
        try:
            data = json.loads(raw)
            return {str(k) for k in data} if isinstance(data, list) else set()
        except Exception:
            pass
    extra = os.getenv("REVOKED_API_KEY", "")
    return {extra} if extra else set()


def _load_extra_keys() -> dict:
    """Allow API_KEYS_JSON='{\"key\": \"hr\"}' for deployment."""
    import json

    raw = os.getenv("API_KEYS_JSON", "")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return {str(k): str(v).lower() for k, v in data.items()}
    except Exception:
        return {}


def get_team(api_key: str | None) -> str | None:
    if not api_key:
        return None
    if api_key in _revoked_keys():
        return None
    keys = dict(_DEFAULT_KEYS)
    keys.update(_load_extra_keys())
    # Re-read env in case process env changed (tests)
    keys["hr_key"] = "hr"
    keys["finance_key"] = "finance"
    keys["general_key"] = "general"
    keys[os.getenv("API_KEY_HR", "test-hr-key-1")] = "hr"
    keys[os.getenv("API_KEY_FINANCE", "test-fin-key-1")] = "finance"
    keys[os.getenv("API_KEY_ALL", "test-all-key-1")] = "general"
    return keys.get(api_key)


def allowed_teams(team: str) -> set[str]:
    team = (team or "").lower()
    if team == "hr":
        return {"all", "hr"}
    if team == "finance":
        return {"all", "finance"}
    if team == "admin":
        return {"all", "hr", "finance"}
    # "general" and legacy "all" see only all-team documents
    return {"all"}
