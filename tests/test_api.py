import subprocess
import sys
import types

import pytest
from fastapi.testclient import TestClient

from app.api import app


def test_ac3_health_returns_200():
    # Without a `with` block, TestClient does not run startup, so no agent is created.
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ac4_api_does_not_load_real_agent():
    # A separate process, so modules loaded by other tests can't affect the result.
    script = """
import sys
from fastapi.testclient import TestClient
from app.api import app

assert TestClient(app).get("/health").status_code == 200, "health failed"
loaded = {"app.agent", "app.rag", "chromadb", "sentence_transformers"} & set(sys.modules)
assert not loaded, f"loaded: {loaded}"
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, result.stderr


def test_decision7_startup_fails_when_agent_cannot_be_created(monkeypatch):
    class AgentWithoutKey:
        def __init__(self):
            raise ValueError("GEMINI_API_KEY is missing.")

    fake_module = types.ModuleType("app.agent")
    fake_module.NCPDPAgent = AgentWithoutKey
    monkeypatch.setitem(sys.modules, "app.agent", fake_module)

    with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
        with TestClient(app):
            pass
