import logging
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from google.api_core.exceptions import GoogleAPIError
from pydantic import BaseModel, StringConstraints

logger = logging.getLogger(__name__)

# The agent handles one question at a time. This covers a single server process.
run_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Imported here so that importing this module doesn't load the ML libraries.
    from app.agent import NCPDPAgent

    app.state.agent = NCPDPAgent()
    yield


app = FastAPI(title="NCPDP RAG Agent", lifespan=lifespan)


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


class AskResponse(BaseModel):
    question: str
    answer: str


def get_agent(request: Request):
    return request.app.state.agent


# FastAPI's default 422 repeats the input, which exposes the question and turns into
# a 500 when the input can't be encoded as JSON.
@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    detail = [{key: error[key] for key in ("type", "loc", "msg")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


# async, so it stays responsive when questions occupy all the worker threads.
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def is_usable(answer: Any) -> bool:
    # The final answer can come from model-written JSON, so it may not be text, or may
    # contain broken Unicode that can't be sent in a response.
    if not isinstance(answer, str) or not answer.strip():
        return False
    try:
        answer.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def usable_answer(result: dict[str, Any]) -> str | None:
    for answer in (result["final_answer"], result["draft_answer"]):
        if is_usable(answer):
            return answer
    return None


@app.post("/ask")
def ask(request: AskRequest, agent=Depends(get_agent)) -> AskResponse:
    # Log only the error type: messages can contain question or answer text.
    try:
        with run_lock:
            result = agent.run(request.question)
        answer = usable_answer(result)
    except GoogleAPIError as exc:
        logger.error("Gemini call failed: %s", type(exc).__name__)
        raise HTTPException(502, "The language model request failed.") from None
    except Exception as exc:
        logger.error("Agent run failed: %s", type(exc).__name__)
        raise HTTPException(500, "The question could not be answered.") from None

    if answer is None:
        logger.error("Agent returned no usable answer")
        raise HTTPException(500, "The question could not be answered.")

    return AskResponse(question=request.question, answer=answer)
