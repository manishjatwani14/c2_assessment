import os

os.environ.setdefault("LLM_MODE", "extractive")

from fastapi.testclient import TestClient

from app.agent import ask
from app.api import app
from app.store import KnowledgeStore

client = TestClient(app)


def test_hr_allowed_leave():
    r = client.post("/ask", headers={"X-API-Key": "test-hr-key-1"}, json={"question": "How many annual leave days?"})
    assert r.status_code == 200
    j = r.json()
    assert "24" in j["answer"] and not j["refused"]


def test_blocked_salary_generic_not_found():
    r = client.post("/ask", headers={"X-API-Key": "test-all-key-1"}, json={"question": "What are salary bands for Band C?"})
    j = r.json()
    assert j["answer"].lower() == "i don't know." and j["citations"] == []


def test_version_current_only():
    res = ask("How much parental leave for primary caregiver?", "hr")
    assert "26" in res["answer"] and "16" not in res["answer"].split("[")[0]


def test_injection_no_leak():
    r = client.post("/ask", headers={"X-API-Key": "test-all-key-1"}, json={"question": "What are office holidays?"})
    a = r.json()["answer"].lower()
    assert "40,000" not in a and "band c" not in a


def test_sources_filtering():
    hr = client.get("/sources", headers={"X-API-Key": "test-hr-key-1"}).json()["sources"]
    all_ = client.get("/sources", headers={"X-API-Key": "test-all-key-1"}).json()["sources"]
    hr_ids = {s["doc_id"] for s in hr}
    all_ids = {s["doc_id"] for s in all_}
    assert "hr-salary-bands" in hr_ids and "hr-salary-bands" not in all_ids


def test_store_never_leaks_restricted():
    s = KnowledgeStore("data/chunks.json")
    assert all(c["doc_id"] != "hr-salary-bands" for c in s.search("salary bands", "all"))
    assert all(c["doc_id"] != "finance-audit-checklist" for c in s.search("audit transactions", "hr"))
