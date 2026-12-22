import asyncio
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import anyio.to_thread
import httpx
import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import PermissionDenied, ResourceExhausted, RetryError

from app.api import app, get_agent, run_lock


class FakeAgent:
    """Stands in for NCPDPAgent: returns a `run()` result, or raises an error."""

    def __init__(self, final_answer="Final answer", draft_answer="Draft answer", error=None):
        self.final_answer = final_answer
        self.draft_answer = draft_answer
        self.error = error
        self.questions = []

    def run(self, question):
        self.questions.append(question)
        if self.error:
            raise self.error
        return {
            "question": question,
            "rewritten_query": "",
            "judgment": {"sufficient": True},
            "draft_answer": self.draft_answer,
            "reflection": {"grounded": True},
            "final_answer": self.final_answer,
            "contexts_used": 3,
            "tools_used": ["search_kb"],
            "elaborated_queries": [],
            "elaboration_passes": 0,
        }


@pytest.fixture
def client_for():
    """Return a function that builds a client whose requests use the given agent."""

    def build(agent):
        app.dependency_overrides[get_agent] = lambda: agent
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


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


def test_ac1_ask_returns_question_and_answer(client_for):
    response = client_for(FakeAgent()).post("/ask", json={"question": "What is 460-ET?"})

    assert response.status_code == 200
    assert response.json() == {"question": "What is 460-ET?", "answer": "Final answer"}


def test_ac1_ask_returns_not_found_answer_as_200(client_for):
    agent = FakeAgent(final_answer="Not found in provided database.")

    response = client_for(agent).post("/ask", json={"question": "What is 134-UK?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Not found in provided database."


@pytest.mark.parametrize("final_answer", [None, "", "   ", {"text": "not a string"}])
def test_ac1_ask_falls_back_to_draft_answer(client_for, final_answer):
    agent = FakeAgent(final_answer=final_answer)

    response = client_for(agent).post("/ask", json={"question": "What is 460-ET?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Draft answer"


# Gemini's JSON can contain half a character pair, which can't be sent in a response.
def test_ac1_ask_falls_back_when_answer_has_broken_unicode(client_for):
    client_for(FakeAgent(final_answer="Broken \ud800 answer"))
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/ask", json={"question": "What is 460-ET?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Draft answer"


def test_ac1_ask_reuses_agent_created_at_startup(monkeypatch):
    created = []

    class StartupAgent(FakeAgent):
        def __init__(self):
            super().__init__()
            created.append(self)

    fake_module = types.ModuleType("app.agent")
    fake_module.NCPDPAgent = StartupAgent
    monkeypatch.setitem(sys.modules, "app.agent", fake_module)

    with TestClient(app) as client:
        client.post("/ask", json={"question": "First"})
        client.post("/ask", json={"question": "Second"})

    assert len(created) == 1
    assert created[0].questions == ["First", "Second"]


def test_ac1_ask_trims_question_before_running_agent(client_for):
    agent = FakeAgent()

    response = client_for(agent).post("/ask", json={"question": "  What is 460-ET?\n"})

    assert response.json()["question"] == "What is 460-ET?"
    assert agent.questions == ["What is 460-ET?"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": None},
        {"question": 460},
        {"question": ""},
        {"question": " \n\t "},
        {"question": "x" * 2001},
    ],
    ids=["missing", "null", "number", "empty", "whitespace", "too_long"],
)
def test_ac2_ask_rejects_invalid_question(client_for, body):
    agent = FakeAgent()

    response = client_for(agent).post("/ask", json=body)

    assert response.status_code == 422
    assert agent.questions == []


def test_ac2_ask_accepts_2000_character_question(client_for):
    response = client_for(FakeAgent()).post("/ask", json={"question": "x" * 2000})

    assert response.status_code == 200


# These bodies can't be repeated back in a JSON response, which FastAPI does by default.
@pytest.mark.parametrize(
    "body", ['{"question": NaN}', '{"question": "\\ud800"}'], ids=["nan", "broken_unicode"]
)
def test_ac2_ask_rejects_unencodable_question(client_for, body):
    client_for(FakeAgent())
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/ask", content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 422


def test_ac2_ask_rejects_malformed_json(client_for):
    response = client_for(FakeAgent()).post(
        "/ask", content='{"question": ', headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


# FastAPI returns this 400 itself, so an upgrade could change it. The readme documents it.
def test_ac2_ask_returns_400_for_unreadable_body(client_for):
    agent = FakeAgent()

    response = client_for(agent).post(
        "/ask",
        content='{"question": "qué"}'.encode("latin-1"),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 400
    assert agent.questions == []


def test_ac2_validation_error_does_not_repeat_input(client_for):
    response = client_for(FakeAgent()).post("/ask", json={"question": ["patient-secret"]})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "question"]
    assert "patient-secret" not in response.text


@pytest.mark.parametrize(
    "error",
    [
        PermissionDenied("internal details"),
        ResourceExhausted("internal details"),
        RetryError("internal details", cause=None),
    ],
    ids=["rejected_key", "quota", "timeout"],
)
def test_decision3_ask_returns_502_when_gemini_fails(client_for, error):
    client_for(FakeAgent(error=error))
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/ask", json={"question": "What is 460-ET?"})

    assert response.status_code == 502
    assert response.json() == {"detail": "The language model request failed."}


# The Gemini library raises ValueError when a response is blocked or has no text.
@pytest.mark.parametrize(
    "error",
    [ValueError("internal details"), RuntimeError("internal details")],
    ids=["blocked_response", "unexpected"],
)
def test_decision3_ask_returns_500_on_unexpected_error(client_for, error):
    client_for(FakeAgent(error=error))
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/ask", json={"question": "What is 460-ET?"})

    assert response.status_code == 500
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"detail": "The question could not be answered."}


def test_decision3_ask_returns_500_when_both_answers_have_broken_unicode(client_for):
    client_for(FakeAgent(final_answer="Broken \ud800", draft_answer="Broken \udfff"))
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/ask", json={"question": "What is 460-ET?"})

    assert response.status_code == 500
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"detail": "The question could not be answered."}


@pytest.mark.parametrize("empty", [None, "", "  "])
def test_decision10_ask_returns_500_when_both_answers_are_empty(client_for, empty):
    client_for(FakeAgent(final_answer=empty, draft_answer=empty))
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/ask", json={"question": "What is 460-ET?"})

    assert response.status_code == 500
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"detail": "The question could not be answered."}


@pytest.mark.parametrize(
    "agent, question, logged",
    [
        (FakeAgent(final_answer="secret-answer"), "secret-question", None),
        (FakeAgent(error=PermissionDenied("secret-error")), "secret-question", "PermissionDenied"),
        (FakeAgent(error=RuntimeError("secret-error")), "secret-question", "RuntimeError"),
        (FakeAgent(final_answer="", draft_answer=""), "secret-question", "no usable answer"),
        (FakeAgent(), ["secret-question"], None),
    ],
    ids=["success", "gemini_error", "unexpected_error", "empty_answers", "invalid_question"],
)
def test_decision6_ask_does_not_log_or_save_content(
    client_for, caplog, monkeypatch, tmp_path, agent, question, logged
):
    monkeypatch.chdir(tmp_path)
    caplog.set_level("DEBUG")

    # This client re-raises unhandled errors, which the server would log in full.
    client_for(agent).post("/ask", json={"question": question})

    assert "secret" not in caplog.text
    if logged:
        assert logged in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_decision8_ask_runs_one_question_at_a_time(client_for):
    class CountingAgent(FakeAgent):
        active = 0
        most_active = 0
        counter_lock = threading.Lock()

        def run(self, question):
            with self.counter_lock:
                self.active += 1
                self.most_active = max(self.most_active, self.active)
            time.sleep(0.05)
            with self.counter_lock:
                self.active -= 1
            return super().run(question)

    agent = CountingAgent()
    client = client_for(agent)

    with ThreadPoolExecutor(5) as pool:
        responses = list(
            pool.map(lambda i: client.post("/ask", json={"question": f"Question {i}"}), range(5))
        )

    assert [response.status_code for response in responses] == [200] * 5
    assert len(agent.questions) == 5
    assert agent.most_active == 1


def test_decision8_ask_works_after_a_failed_question(client_for):
    agent = FakeAgent(error=RuntimeError("internal details"))
    client = client_for(agent)

    assert client.post("/ask", json={"question": "First"}).status_code == 500
    # Checked first, because a lock left held would make the next request hang.
    assert not run_lock.locked()

    agent.error = None
    assert client.post("/ask", json={"question": "Second"}).status_code == 200


def test_ac3_health_responds_while_question_is_running(client_for):
    started = threading.Event()
    release = threading.Event()

    class SlowAgent(FakeAgent):
        def run(self, question):
            started.set()
            release.wait(10)
            return super().run(question)

    client_for(SlowAgent())

    async def scenario():
        # One worker thread, which the question occupies: /health must not need another.
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            question = asyncio.create_task(client.post("/ask", json={"question": "Slow"}))
            try:
                async with asyncio.timeout(3):
                    while not started.is_set():
                        await asyncio.sleep(0.01)
                    health = await client.get("/health")
                still_running = not question.done()
            finally:
                release.set()
            return health, still_running, await question

    health, still_running, answer = asyncio.run(scenario())

    assert health.status_code == 200
    assert still_running
    assert answer.status_code == 200
