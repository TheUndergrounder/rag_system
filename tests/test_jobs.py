"""Admin test jobs: run on the server, stop / terminate / resume, history, grading."""
import asyncio

import pytest

pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from tests.test_web_accounts import FakeAPI, new_client  # noqa: E402
from local_site import jobs, web_app  # noqa: E402
from local_site.app_db import AppDB  # noqa: E402

QDIR = web_app.QUESTIONS_DIR


def answer_for(payload):
    q = payload["query"].lower()
    if "fee" in q or "how much is it" in q:
        return {"answer": "The application fee is CNY 600 [1].", "intent": "ADMISSION", "timings": {"total_ms": 1000},
                "fact_check": {"checked": 1, "supported": 1, "weak": 0, "unsupported": 0}}
    return {"answer": "I couldn't find this in the official BIT admission documents", "refused": True,
            "intent": "ADMISSION", "timings": {"total_ms": 500}}


@pytest.fixture
def store(tmp_path):
    db = AppDB(tmp_path / "app.db")
    yield db
    db.close()


def make_job(store, modes=("baseline", "hyde"), limit=3, compare_plain=False):
    params = jobs.benchmark_params(QDIR, {"benchmarks": ["admissions_benchmark_v1"], "modes": list(modes),
                                          "limit": limit, "compare_plain": compare_plain})
    job_id = store.create_job("benchmark", "t", params, len(jobs.steps({"kind": "benchmark", "params": params})))
    return job_id


def test_benchmark_job_runs_every_question_with_every_method_and_grades_it(store):
    calls = []

    async def query(payload):
        calls.append((payload["query"], payload["retrieval_mode"]))
        return answer_for(payload)

    runner = jobs.Runner(lambda: store, query)
    job_id = make_job(store)
    asyncio.run(runner.run(store.job(job_id)))
    job = store.job(job_id)
    assert job["status"] == "done" and job["done"] == job["total"] == 6
    assert [m for _, m in calls[:2]] == ["baseline", "hyde"]  # question by question across methods
    rows = store.job_results(job_id)
    assert {r["mode"] for r in rows} == {"baseline", "hyde"} and all("correct" in r for r in rows)
    first = next(r for r in rows if r["id"] == "Q01")
    assert first["correct"] and first["facts_found"] == 1


def test_stop_finishes_the_current_question_then_resume_continues(store):
    holder = {}

    async def query(payload):
        if len(store.job_results(holder["id"])) == 1:
            holder["runner"].stop(holder["id"])
        return answer_for(payload)

    runner = jobs.Runner(lambda: store, query)
    holder.update(runner=runner, id=make_job(store))
    asyncio.run(runner.run(store.job(holder["id"])))
    assert store.job(holder["id"])["status"] == "stopped" and store.job(holder["id"])["done"] == 2
    assert runner.resume(holder["id"]) == "queued"

    async def plain(payload):
        return answer_for(payload)

    runner.query = plain
    asyncio.run(runner.run(store.job(holder["id"])))
    assert store.job(holder["id"])["status"] == "done" and store.job(holder["id"])["done"] == 6


def test_terminate_stops_at_once(store):
    async def scenario():
        started = asyncio.Event()

        async def slow(payload):
            started.set()
            await asyncio.sleep(30)
            return answer_for(payload)

        runner = jobs.Runner(lambda: store, slow)
        job_id = make_job(store)
        task = asyncio.create_task(runner.run(store.job(job_id)))
        await started.wait()
        assert runner.terminate(job_id) == "terminating"
        await asyncio.wait_for(task, 5)
        return job_id

    job_id = asyncio.run(scenario())
    assert store.job(job_id)["status"] == "terminated" and store.job(job_id)["done"] == 0


def test_api_down_fails_the_job_with_a_clear_message(store):
    async def down(payload):
        raise ConnectionError("connection refused")

    runner = jobs.Runner(lambda: store, down)
    job_id = make_job(store)
    asyncio.run(runner.run(store.job(job_id)))
    job = store.job(job_id)
    assert job["status"] == "failed" and "Resume" in job["error"]


def test_running_jobs_continue_after_a_restart(store):
    job_id = make_job(store)
    store.update_job(job_id, status="running")
    assert store.recover_jobs() == 1 and store.job(job_id)["status"] == "queued"


def test_ablation_adds_runs_without_improvements(store):
    job_id = make_job(store, modes=("baseline",), limit=2, compare_plain=True)
    assert [s["label"] for s in jobs.steps(store.job(job_id))] == ["baseline", "baseline (no improvements)"] * 2
    assert jobs.steps(store.job(job_id))[1]["features"]["fact_check"] is False


def test_mixed_benchmark_selection_by_group():
    cases = jobs.load_cases(QDIR, ["mixed_accuracy_v1"], groups=["messy", "stupid"])
    assert len(cases) == 35 and {c["group"] for c in cases} == {"messy", "stupid"}


# --- Through the web endpoints ----------------------------------------------------------------

@pytest.fixture
def admin(monkeypatch, tmp_path):
    monkeypatch.setattr(web_app, "_api_client", FakeAPI())
    db = AppDB(tmp_path / "app.db")
    db.ensure_admin(web_app.ADMIN_USERNAME, web_app.ADMIN_PASSWORD)
    monkeypatch.setattr(web_app, "db", db)
    web_app._failed_logins.clear()
    client = new_client()
    client.post("/api/auth/login", json={"email": web_app.ADMIN_USERNAME, "password": web_app.ADMIN_PASSWORD})
    yield client
    db.close()


def test_jobs_are_created_listed_estimated_and_reported(admin, monkeypatch):
    body = {"kind": "benchmark", "params": {"benchmarks": ["mixed_accuracy_v1"], "modes": ["baseline", "graph"], "limit": 4}}
    est = admin.post("/api/admin/jobs/estimate", json=body).json()
    assert est["steps"] == 8 and est["seconds"] == 4 * 40 + 4 * 45
    job_id = admin.post("/api/admin/jobs", json=body).json()["id"]
    assert admin.get("/api/admin/jobs").json()["active"] == [job_id]
    waiting = admin.get(f"/api/admin/jobs/{job_id}").json()
    assert waiting["remaining_seconds"] == 4 * 40 + 4 * 45 and waiting["job"]["status"] == "queued"

    async def query(payload):
        return answer_for(payload)

    web_app.runner.query = query
    asyncio.run(web_app.runner.run(web_app.store().job(job_id)))
    data = admin.get(f"/api/admin/jobs/{job_id}").json()
    assert data["job"]["status"] == "done" and len(data["results"]) == 8
    assert set(data["report"]["modes"]) == {"baseline", "graph"} and "cases" not in data["job"]["params"]
    assert admin.get(f"/api/admin/jobs/{job_id}?since=5").json()["results"][0]["idx"] == 6
    assert "correct" in admin.get(f"/api/admin/jobs/{job_id}/results.csv").text
    assert admin.delete(f"/api/admin/jobs/{job_id}").json() == {"ok": True}


def test_compare_and_inspect_runs_are_kept_in_the_history(admin):
    job = admin.post("/api/admin/jobs", json={"kind": "compare", "params": {"query": "fee?", "runs": [
        {"key": "baseline", "mode": "baseline"}, {"key": "plain", "mode": "baseline", "features": {"fact_check": False}}]}}).json()
    assert job["total"] == 2
    admin.post("/api/admin/retrieve", json={"query": "fee?"})
    kinds = [j["kind"] for j in admin.get("/api/admin/jobs").json()["jobs"]]
    assert kinds == ["inspect", "compare"]
    assert admin.post("/api/admin/jobs", json={"kind": "benchmark", "params": {"benchmarks": [], "modes": []}}).status_code == 400
    assert new_client().get("/api/admin/jobs").status_code == 403
