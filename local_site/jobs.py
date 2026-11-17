"""Admin tests that run on the server ("jobs").

A job is a list of steps (one question for one answer method). The worker runs
queued jobs one after another, because the model answers one question at a
time. Every finished step is stored at once, so:

* closing or reloading the admin page does not affect a running test;
* **Stop** finishes the question that is being answered and then stops;
* **Terminate** stops at once (the model may still finish that one question
  in the background, its answer is ignored);
* **Resume** continues with the steps that are not done yet; after a restart of
  the web client, running jobs continue automatically.

Kinds: ``compare`` (one question, several methods), ``benchmark`` (benchmark
cases x methods, graded by src/grading.py), ``inspect`` (retrieval inspector,
stored for the history).
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Awaitable, Callable

from src import grading

# Rough seconds per answer on a laptop CPU, used until real timings exist.
DEFAULT_SECONDS = {"baseline": 40, "rewrite": 50, "hyde": 55, "agentic": 85, "graph": 45, "llm_only": 25}
MODES = ("baseline", "rewrite", "hyde", "agentic", "graph", "llm_only")
NONE_FEATURES = {k: False for k in ("hybrid_search", "staff_answers", "clarify", "conflict_check", "fact_check",
                                    "answer_cache")}


class JobError(ValueError):
    """A problem with the job parameters (shown to the admin)."""


def load_cases(questions_dir: Path, names: list[str], groups: list[str] | None = None,
               limit: int | None = None, case_ids: list[str] | None = None) -> list[dict]:
    """The selected cases of one or more benchmark files, each tagged with its benchmark and group."""
    cases = []
    for name in names:
        path = (questions_dir / f"{name}.json").resolve()
        if not path.is_file() or not path.is_relative_to(questions_dir.resolve()):
            raise JobError(f"Unknown benchmark: {name}")
        picked = []
        for case in json.loads(path.read_text(encoding="utf-8")).get("cases", []):
            case = dict(case)
            case["benchmark"] = name
            case["group"] = case.get("group") or grading._guess_group(case)
            if groups and case["group"] not in groups:
                continue
            if case_ids and case["id"] not in case_ids:
                continue
            picked.append(case)
        cases.extend(picked[:limit] if limit else picked)
    return cases


def benchmark_params(questions_dir: Path, body: dict) -> dict:
    modes = [m for m in body.get("modes") or [] if m in MODES]
    if not modes:
        raise JobError("Choose at least one answer method.")
    names = body.get("benchmarks") or []
    if not names:
        raise JobError("Choose at least one benchmark.")
    cases = load_cases(questions_dir, names, body.get("groups") or None, body.get("limit") or None,
                       body.get("case_ids") or None)
    if not cases:
        raise JobError("No questions match the selection.")
    features = {**(body.get("features") or {}), "answer_cache": False}
    return {"benchmarks": names, "modes": modes, "features": features, "groups": body.get("groups") or [],
            "limit": body.get("limit"), "compare_plain": bool(body.get("compare_plain")), "cases": cases}


def steps(job: dict) -> list[dict]:
    """The ordered steps of a job. Benchmark steps go question by question through all
    methods, so a stopped test has every method on the same questions."""
    p = job["params"]
    if job["kind"] == "compare":
        return [{"run": run} for run in p["runs"]]
    if job["kind"] == "benchmark":
        runs = [(m, p.get("features") or {}, m) for m in p["modes"]]
        if p.get("compare_plain"):
            runs += [(m, NONE_FEATURES, f"{m} (no improvements)") for m in p["modes"] if m != "llm_only"]
        return [{"case": case, "mode": mode, "features": feats, "label": label}
                for case in p["cases"] for mode, feats, label in runs]
    return []


def estimate(job_like: dict, seconds_per_mode: dict[str, float]) -> dict:
    todo = steps(job_like)
    total = 0.0
    for step in todo:
        mode = step.get("mode") or step.get("run", {}).get("mode", "baseline")
        total += seconds_per_mode.get(mode) or DEFAULT_SECONDS.get(mode, 45)
    return {"steps": len(todo), "seconds": round(total)}


class Runner:
    """Runs queued jobs one at a time in the background of the web client."""

    def __init__(self, db: Callable, query: Callable[[dict], Awaitable[dict]]):
        self.db = db                  # () -> AppDB
        self.query = query            # async (payload) -> RAG API response (raises on connection problems)
        self.current_id: int | None = None
        self._task: asyncio.Task | None = None
        self._stop: set[int] = set()
        self._terminate: set[int] = set()
        self._wake = asyncio.Event()

    def wake(self) -> None:
        self._wake.set()

    async def worker(self) -> None:
        while True:
            job = self.db().next_queued_job()
            if job is None:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=5)
                except asyncio.TimeoutError:
                    pass
                continue
            await self.run(job)

    async def run(self, job: dict) -> None:
        db = self.db()
        job_id = job["id"]
        self.current_id = job_id
        self._stop.discard(job_id)
        self._terminate.discard(job_id)
        db.update_job(job_id, status="running", started_at=job.get("started_at") or time.time(), error=None)
        self._task = asyncio.create_task(self._steps(job))
        try:
            status, error = await self._task
        except asyncio.CancelledError:
            if job_id not in self._terminate:
                raise
            status, error = "terminated", None
        finally:
            self._task = None
            self.current_id = None
        db.update_job(job_id, status=status, finished_at=time.time(), error=error)

    async def _steps(self, job: dict) -> tuple[str, str | None]:
        db = self.db()
        done = db.job_done_indices(job["id"])
        failures = 0
        for idx, step in enumerate(steps(job)):
            if idx in done:
                continue
            if job["id"] in self._stop:
                return "stopped", None
            started = time.perf_counter()
            try:
                response = await self.query(self._payload(job, step))
                failures = 0
            except Exception as e:  # the RAG API is down or timed out
                failures += 1
                if failures >= 3:
                    return "failed", f"The assistant API did not answer ({e}). Start it and press Resume."
                response = {"error": f"{type(e).__name__}: {e}", "answer": ""}
            seconds = time.perf_counter() - started
            db.add_job_result(job["id"], idx, self._result(job, step, response, seconds))
        return ("stopped" if job["id"] in self._stop else "done"), None

    @staticmethod
    def _payload(job: dict, step: dict) -> dict:
        if job["kind"] == "compare":
            run = step["run"]
            return {"query": job["params"]["query"], "retrieval_mode": run["mode"], "features": run.get("features"),
                    "history": job["params"].get("history") or [], "include_trace": True,
                    "session_id": f"job-{job['id']}"}
        case = step["case"]
        return {"query": case["question"], "retrieval_mode": step["mode"], "features": step["features"],
                "history": case.get("history") or [], "include_trace": True, "session_id": f"job-{job['id']}"}

    @staticmethod
    def _result(job: dict, step: dict, response: dict, seconds: float) -> dict:
        timings = response.get("timings") or {}
        if job["kind"] == "compare":
            return {**step["run"], "seconds": round(seconds, 2), "response": response}
        case = step["case"]
        graded = grading.grade(case, response, (timings.get("total_ms") or seconds * 1000) / 1000, step["label"])
        graded.update({
            "case_uid": f"{case['benchmark']}:{case['id']}", "benchmark": case["benchmark"], "base_mode": step["mode"],
            "sources": [s.get("source") for s in response.get("sources") or []],
            "fact_check": response.get("fact_check"), "clarify": bool(response.get("clarify")),
            "intent": response.get("intent"),
        })
        return graded

    # --- controls ---------------------------------------------------------------------------
    def stop(self, job_id: int) -> str:
        job = self.db().job(job_id)
        if not job:
            raise JobError("Test not found.")
        if job["status"] == "queued":
            self.db().update_job(job_id, status="stopped", finished_at=time.time())
            return "stopped"
        if job["status"] == "running":
            self._stop.add(job_id)
            self.db().update_job(job_id, status="stopping")
            return "stopping"
        return job["status"]

    def terminate(self, job_id: int) -> str:
        job = self.db().job(job_id)
        if not job:
            raise JobError("Test not found.")
        if self.current_id == job_id and self._task is not None:
            self._terminate.add(job_id)
            self._task.cancel()
            return "terminating"
        if job["status"] in ("queued", "stopping", "running"):
            self.db().update_job(job_id, status="terminated", finished_at=time.time())
            return "terminated"
        return job["status"]

    def resume(self, job_id: int) -> str:
        job = self.db().job(job_id)
        if not job:
            raise JobError("Test not found.")
        if job["status"] in ("stopped", "terminated", "failed", "interrupted"):
            self.db().update_job(job_id, status="queued", finished_at=None, error=None)
            self.wake()
            return "queued"
        return job["status"]
