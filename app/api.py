from contextlib import asynccontextmanager

from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Imported here so that importing this module doesn't load the ML libraries.
    from app.agent import NCPDPAgent

    app.state.agent = NCPDPAgent()
    yield


app = FastAPI(title="NCPDP RAG Agent", lifespan=lifespan)


# async, so it stays responsive when questions occupy all the worker threads.
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
