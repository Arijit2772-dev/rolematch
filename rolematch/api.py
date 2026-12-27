"""Run: uvicorn rolematch.api:app   (after python -m rolematch.ingest)"""
import pathlib
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .explain import Explanation, explain, from_env
from .ingest import DATA
from .search import load

WEB = pathlib.Path(__file__).resolve().parent.parent / "web" / "index.html"

class Ask(BaseModel):
    want: str = Field(min_length=3, max_length=500)
    location: str = Field("", max_length=60)
    avoid: list[str] = Field(default_factory=list, max_length=10)
    limit: int = Field(5, ge=1, le=10)

class Match(BaseModel):
    title: str; company: str; location: str; url: str; why: Explanation

@asynccontextmanager
async def lifespan(app):
    if not hasattr(app.state, "index"): app.state.index, app.state.llm = load(DATA), from_env()
    yield

app = FastAPI(title="RoleMatch", lifespan=lifespan)

@app.get("/", include_in_schema=False)
def home(): return FileResponse(WEB)

@app.get("/health")
def health(request: Request): return {"jobs": len(request.app.state.index.jobs), "llm": request.app.state.llm is not None}

@app.post("/match", response_model=list[Match])
def match(ask: Ask, request: Request):
    index, llm = request.app.state.index, request.app.state.llm
    ids = index.rank(ask.want, ok=index.allowed(ask.location, tuple(ask.avoid)))[:ask.limit]
    return [Match(**{k: index.jobs[i][k] for k in ("title", "company", "location", "url")}, why=explain(ask.want, index.jobs[i], llm)) for i in ids]
