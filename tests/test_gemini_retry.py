import app.agent as agent
from app.agent import GEMINI_STATS, _backoff_wait_s, _generate_with_retry, _is_rate_limit


class _ResourceExhausted(Exception):
    pass


# Rename to match the real google exception so the detector triggers.
_ResourceExhausted.__name__ = "ResourceExhausted"


class _FakeModels:
    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise _ResourceExhausted("429 quota exceeded, retry in 2s")
        return {"ok": True}


class _FakeClient:
    def __init__(self, failures):
        self.models = _FakeModels(failures)


def test_rate_limit_detected():
    assert _is_rate_limit(_ResourceExhausted("429 too many requests"))
    assert _is_rate_limit(Exception("Rate limit hit"))
    assert not _is_rate_limit(Exception("invalid API key"))


def test_retry_then_success_no_real_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    before = GEMINI_STATS["retries"]
    out = _generate_with_retry(_FakeClient(2), "m", {}, "q")
    assert out == {"ok": True}
    assert GEMINI_STATS["retries"] == before + 2
    assert len(sleeps) == 2 and all(s > 0 for s in sleeps)


def test_persistent_429_raises_never_falls_back(monkeypatch):
    import pytest

    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(agent, "GEMINI_MAX_ATTEMPTS", 3)
    before = GEMINI_STATS["calls"]
    with pytest.raises(agent._RateLimited):
        _generate_with_retry(_FakeClient(99), "m", {}, "q")
    assert GEMINI_STATS["calls"] == before + 3


def test_non_rate_error_propagates_immediately(monkeypatch):
    import pytest

    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    class _BadClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                raise ValueError("bad request")

    with pytest.raises(ValueError):
        _generate_with_retry(_BadClient(), "m", {}, "q")
    assert sleeps == []
