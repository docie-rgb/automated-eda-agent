"""오케스트레이터-워커 그래프.

START -> plan -> (Send x N) worker -> review -> (Send x 재작업) worker | synthesize -> END
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Callable

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agents.planner import plan_node
from agents.reviewer import review_node
from agents.synthesizer import synthesize_node
from agents.worker import worker_node
from core.config import Settings
from core.llm import LLMClient, make_llm
from core.schemas import RunRecord
from core.state import EDAState, RunContext, WorkOrder
from tools.profiling import Dataset, build_profile


def dispatch_workers(state: EDAState) -> list[Send]:
    return [Send("worker", WorkOrder(task=t, attempt=0, instruction="", previous=None)) for t in state["tasks"]]


def after_review(state: EDAState) -> list[Send] | str:
    return [Send("worker", order) for order in state["rework"]] or "synthesize"


def build_graph():
    g = StateGraph(EDAState, context_schema=RunContext)
    g.add_node("plan", plan_node)
    g.add_node("worker", worker_node)
    g.add_node("review", review_node)
    g.add_node("synthesize", synthesize_node)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", dispatch_workers, ["worker"])
    g.add_edge("worker", "review")
    g.add_conditional_edges("review", after_review, ["worker", "synthesize"])
    g.add_edge("synthesize", END)
    return g.compile()


GRAPH = build_graph()


def run_multi(df: pd.DataFrame, goal: str = "", name: str = "dataset", mode: str = "live",
              settings: Settings | None = None, llm: LLMClient | None = None, delay: float = 0.0,
              on_event: Callable[[str, dict], None] | None = None) -> RunRecord:
    settings = settings or Settings.from_env()
    ds = Dataset(df, name)
    start = time.time()
    llm = llm or make_llm(mode, settings, delay)
    profile, state = build_profile(ds), {}
    config = {"max_concurrency": settings.max_parallel_workers, "recursion_limit": 5 + 2 * settings.max_rework_per_task}
    for kind, chunk in GRAPH.stream({"goal": goal, "profile": profile}, config,
                                    context=RunContext(ds, llm, settings), stream_mode=["updates", "custom", "values"]):
        if kind == "values":
            state = chunk
        elif on_event:
            on_event(kind, chunk)
    return RunRecord(
        architecture="multi", mode=llm.mode, model=settings.model if llm.mode == "live" else "mock-rules",
        dataset=name, goal=goal, created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), profile=profile,
        plan_rationale=state["plan_rationale"], tasks=state["tasks"], results=state["results"], reviews=state["reviews"],
        spans=state["spans"], report=state["report"], llm_calls=llm.records, errors=state["errors"],
        started_at=start, finished_at=time.time())
