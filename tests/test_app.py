import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from app import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path)
    monkeypatch.setattr(main, "DB", tmp_path / "test.db")
    monkeypatch.setattr(main, "API_TOKEN", "test-token")
    # Tests use mocked providers only; no external API calls are made.
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "true")
    monkeypatch.setattr(main, "make_plan", fake_plan)
    monkeypatch.setattr(main, "STOP", __import__("threading").Event())
    monkeypatch.setattr(main, "POLL_SECONDS", 60)
    with TestClient(main.app) as test_client:
        yield test_client


def fake_plan(instruction):
    async def result():
        return {
            "summary": "Test plan",
            "deliverables": [{
                "name": "Prototype",
                "discipline": "game design",
                "task": "Create prototype",
                "acceptance_criteria": ["Runs"],
            }],
            "dependencies": [],
            "risks": [],
            "needs_user_approval": True,
        }
    return result()


HEADERS = {"X-Studio-Token": "test-token"}


def create_job(client, instruction="Make a small platform game"):
    return client.post(
        "/jobs", headers=HEADERS, json={"instruction": instruction}
    )


def test_health_and_rejection_flow(client):
    assert client.get("/health").json()["ok"] is True
    response = create_job(client)
    assert response.status_code == 200
    job_id = response.json()["id"]
    assert response.json()["status"] == "awaiting_approval"
    rejected = client.post(
        f"/jobs/{job_id}/approval", headers=HEADERS,
        json={"approved": False},
    )
    assert rejected.json()["status"] == "rejected"
    assert client.get("/jobs", headers={"X-Studio-Token": "wrong"}).status_code == 401


def test_missing_job(client):
    assert client.get("/jobs/not-real", headers=HEADERS).status_code == 404


def test_approval_cannot_be_replayed(client):
    job_id = create_job(client).json()["id"]
    first = client.post(
        f"/jobs/{job_id}/approval", headers=HEADERS,
        json={"approved": False},
    )
    second = client.post(
        f"/jobs/{job_id}/approval", headers=HEADERS,
        json={"approved": True},
    )
    assert first.status_code == 200
    assert second.status_code == 409


def test_auth_fails_closed_without_configured_token(client, monkeypatch):
    monkeypatch.setattr(main, "API_TOKEN", "")
    assert client.get("/jobs").status_code == 503


def test_provider_error_redacts_credentials(monkeypatch):
    monkeypatch.setattr(main.provider, "openai_key", "sk-test-secret-value")
    monkeypatch.setattr(main.provider, "anthropic_key", "")
    monkeypatch.setattr(main, "API_TOKEN", "studio-test-secret")
    message = main.safe_error(RuntimeError(
        "request failed with sk-test-secret-value and studio-test-secret"
    ))
    assert "sk-test-secret-value" not in message
    assert "studio-test-secret" not in message
    assert "[REDACTED]" in message


def test_invalid_header_error_is_generic():
    class InvalidHeader(Exception):
        pass
    message = main.safe_error(InvalidHeader("sensitive header value"))
    assert "sensitive header value" not in message
    assert "invalid characters" in message


def test_provider_rejects_embedded_whitespace(monkeypatch):
    import asyncio
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test\nsecret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "true")
    configured = main.Provider()
    with pytest.raises(RuntimeError, match="invalid"):
        asyncio.run(configured.ask("system", "user"))


@pytest.mark.parametrize("payload", [{}, {"instruction": "ab"}, {"instruction": "x" * 12001}])
def test_create_job_validates_instruction(client, payload):
    response = client.post("/jobs", headers=HEADERS, json=payload)
    assert response.status_code == 422


def test_provider_failure_returns_sanitised_503(client, monkeypatch):
    async def fail(_instruction):
        raise RuntimeError("provider temporarily unavailable")
    monkeypatch.setattr(main, "make_plan", fail)
    response = create_job(client)
    assert response.status_code == 503
    assert response.json()["detail"] == "provider temporarily unavailable"


def test_list_and_get_job(client):
    created = create_job(client).json()
    listed = client.get("/jobs", headers=HEADERS)
    fetched = client.get(f"/jobs/{created['id']}", headers=HEADERS)
    assert listed.status_code == fetched.status_code == 200
    assert any(item["id"] == created["id"] for item in listed.json())
    assert fetched.json()["plan"]["summary"] == "Test plan"


def test_approved_job_is_claimed_only_once(client):
    main.init_db()
    with sqlite3.connect(main.DB) as connection:
        connection.execute(
            "INSERT INTO jobs(id,prompt,status,plan,created_at,updated_at,approved) "
            "VALUES(?,?,?,?,?,?,1)",
            ("claim-test", "test prompt", "approved",
             json.dumps({"deliverables": []}), main.now(), main.now()),
        )
    first = main.claim_next_job()
    second = main.claim_next_job()
    assert first == ("claim-test", {"deliverables": []})
    assert second is None
    with sqlite3.connect(main.DB) as connection:
        status = connection.execute(
            "SELECT status FROM jobs WHERE id='claim-test'"
        ).fetchone()[0]
    assert status == "running"



def test_concurrent_workers_claim_an_approved_job_only_once(client):
    main.init_db()
    plan = {
        "summary": "Concurrency test",
        "deliverables": [{
            "name": "Prototype",
            "discipline": "design",
            "task": "Build it",
            "acceptance_criteria": ["Works"],
        }],
        "dependencies": [],
        "risks": [],
        "needs_user_approval": True,
    }
    with sqlite3.connect(main.DB) as connection:
        connection.execute(
            "INSERT INTO jobs(id,prompt,status,plan,created_at,updated_at,approved) "
            "VALUES(?,?,?,?,?,?,1)",
            ("concurrent-claim", "test prompt", "approved",
             json.dumps(plan), main.now(), main.now()),
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        claims = list(pool.map(lambda _index: main.claim_next_job(), range(8)))

    successful = [claim for claim in claims if claim is not None]
    assert successful == [("concurrent-claim", plan)]
    with sqlite3.connect(main.DB) as connection:
        status = connection.execute(
            "SELECT status FROM jobs WHERE id='concurrent-claim'"
        ).fetchone()[0]
    assert status == "running"


def test_startup_recovery_leaves_unstarted_approved_jobs_untouched(client):
    plan = {
        "summary": "Pending plan",
        "deliverables": [{
            "name": "Prototype",
            "discipline": "design",
            "task": "Build it",
            "acceptance_criteria": ["Works"],
        }],
        "dependencies": [],
        "risks": [],
        "needs_user_approval": True,
    }
    with sqlite3.connect(main.DB) as connection:
        connection.execute(
            "INSERT INTO jobs(id,prompt,status,plan,created_at,updated_at,approved) "
            "VALUES(?,?,?,?,?,?,1)",
            ("approved-pending", "test prompt", "approved",
             json.dumps(plan), main.now(), main.now()),
        )

    main.recover_interrupted_jobs()

    with sqlite3.connect(main.DB) as connection:
        status = connection.execute(
            "SELECT status FROM jobs WHERE id='approved-pending'"
        ).fetchone()[0]
    assert status == "approved"



def insert_running_job():
    with sqlite3.connect(main.DB) as connection:
        connection.execute(
            "INSERT INTO jobs(id,prompt,status,plan,created_at,updated_at,approved) "
            "VALUES(?,?,?,?,?,?,1)",
            ("worker-test", "test prompt", "running",
             json.dumps({"deliverables": [{"name": "Prototype", "discipline": "design", "task": "Build it", "acceptance_criteria": ["Works"]}]}), main.now(), main.now()),
        )


def test_execute_plan_preserves_success_when_one_specialist_fails(monkeypatch):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "true")
    async def specialist(_system, user):
        item = json.loads(user)
        if item["name"] == "Broken":
            raise RuntimeError("specialist unavailable")
        return "Completed work package"
    monkeypatch.setattr(main.provider, "ask", specialist)
    plan = {"deliverables": [
        {"name": "Working", "discipline": "design"},
        {"name": "Broken", "discipline": "engineering"},
    ]}

    result = __import__("asyncio").run(main.execute_plan(plan))

    assert result["failed_count"] == 1
    assert result["deliverables"][0]["status"] == "completed"
    assert result["deliverables"][0]["work_package"] == "Completed work package"
    assert result["deliverables"][1]["status"] == "failed"
    assert result["deliverables"][1]["error"] == "specialist unavailable"


def test_process_claimed_job_marks_partial_results_completed_with_errors(client, monkeypatch):
    async def partial(_plan):
        return {
            "deliverables": [
                {"deliverable": "Working", "status": "completed"},
                {"deliverable": "Broken", "status": "failed", "error": "unavailable"},
            ],
            "failed_count": 1,
        }
    monkeypatch.setattr(main, "execute_plan", partial)
    insert_running_job()

    main.process_claimed_job("worker-test", {"summary": "Test plan", "deliverables": [{"name": "Prototype", "discipline": "design", "task": "Build it", "acceptance_criteria": ["Works"]}], "dependencies": [], "risks": [], "needs_user_approval": True})

    with sqlite3.connect(main.DB) as connection:
        row = connection.execute(
            "SELECT status,result FROM jobs WHERE id='worker-test'"
        ).fetchone()
    assert row[0] == "completed_with_errors"
    assert json.loads(row[1])["deliverables"][0]["status"] == "completed"
    assert json.loads(row[1])["deliverables"][1]["status"] == "failed"


def test_process_claimed_job_rejects_missing_or_invalid_stored_plan(client):
    insert_running_job()

    main.process_claimed_job("worker-test", None)

    with sqlite3.connect(main.DB) as connection:
        row = connection.execute(
            "SELECT status,error,result FROM jobs WHERE id='worker-test'"
        ).fetchone()
    assert row[0] == "failed"
    assert "Plan must be an object" in row[1]
    assert row[2] is None



def test_process_claimed_job_rejects_malformed_stored_deliverable(client):
    insert_running_job()
    malformed = {
        "summary": "Test plan",
        "deliverables": [{"name": "Prototype", "discipline": "design", "task": "Build it", "acceptance_criteria": []}],
        "dependencies": [],
        "risks": [],
        "needs_user_approval": True,
    }

    main.process_claimed_job("worker-test", malformed)

    with sqlite3.connect(main.DB) as connection:
        row = connection.execute(
            "SELECT status,error FROM jobs WHERE id='worker-test'"
        ).fetchone()
    assert row[0] == "failed"
    assert "acceptance criteria" in row[1]



def test_process_claimed_job_does_not_claim_success_when_result_save_fails(client, monkeypatch):
    async def succeed(_plan):
        return {"deliverables": [{"deliverable": "Prototype"}]}
    monkeypatch.setattr(main, "execute_plan", succeed)
    insert_running_job()

    def broken_connect():
        raise sqlite3.OperationalError("simulated database outage")
    monkeypatch.setattr(main, "connect", broken_connect)
    test_db = main.DB

    main.process_claimed_job("worker-test", {"summary": "Test plan", "deliverables": [{"name": "Prototype", "discipline": "design", "task": "Build it", "acceptance_criteria": ["Works"]}], "dependencies": [], "risks": [], "needs_user_approval": True})

    monkeypatch.undo()
    with sqlite3.connect(test_db) as connection:
        row = connection.execute(
            "SELECT status,result FROM jobs WHERE id='worker-test'"
        ).fetchone()
    assert row[0] == "running"
    assert row[1] is None

def test_process_claimed_job_persists_success(client, monkeypatch):
    async def succeed(_plan):
        return {"deliverables": [{"deliverable": "Prototype"}]}
    monkeypatch.setattr(main, "execute_plan", succeed)
    insert_running_job()

    main.process_claimed_job("worker-test", {"summary": "Test plan", "deliverables": [{"name": "Prototype", "discipline": "design", "task": "Build it", "acceptance_criteria": ["Works"]}], "dependencies": [], "risks": [], "needs_user_approval": True})

    with sqlite3.connect(main.DB) as connection:
        row = connection.execute(
            "SELECT status,result,error FROM jobs WHERE id='worker-test'"
        ).fetchone()
    assert row[0] == "completed"
    assert json.loads(row[1]) == {"deliverables": [{"deliverable": "Prototype"}]}
    assert row[2] is None


def test_process_claimed_job_persists_sanitised_failure(client, monkeypatch):
    async def fail(_plan):
        raise RuntimeError("specialist provider failed")
    monkeypatch.setattr(main, "execute_plan", fail)
    insert_running_job()

    main.process_claimed_job("worker-test", {"summary": "Test plan", "deliverables": [{"name": "Prototype", "discipline": "design", "task": "Build it", "acceptance_criteria": ["Works"]}], "dependencies": [], "risks": [], "needs_user_approval": True})

    with sqlite3.connect(main.DB) as connection:
        row = connection.execute(
            "SELECT status,error FROM jobs WHERE id='worker-test'"
        ).fetchone()
    assert row[0] == "failed"
    assert row[1] == "specialist provider failed"


def test_startup_recovery_marks_interrupted_jobs_failed(client):
    with sqlite3.connect(main.DB) as connection:
        connection.execute(
            "INSERT INTO jobs(id,prompt,status,plan,created_at,updated_at,approved) "
            "VALUES(?,?,?,?,?,?,1)",
            ("interrupted-test", "test prompt", "running",
             json.dumps({"deliverables": []}), main.now(), main.now()),
        )

    recovered = main.recover_interrupted_jobs()

    with sqlite3.connect(main.DB) as connection:
        row = connection.execute(
            "SELECT status,error FROM jobs WHERE id='interrupted-test'"
        ).fetchone()
    assert recovered == 1
    assert row[0] == "failed"
    assert "Submit a new job to retry" in row[1]


def test_full_job_lifecycle_without_external_provider_calls(client, monkeypatch):
    async def fake_execution(plan):
        return {
            "deliverables": [
                {"deliverable": item["name"], "work_package": "Mocked output"}
                for item in plan["deliverables"]
            ]
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)

    created = create_job(client)
    assert created.status_code == 200
    job_id = created.json()["id"]
    assert created.json()["status"] == "awaiting_approval"

    approved = client.post(
        f"/jobs/{job_id}/approval",
        headers=HEADERS,
        json={"approved": True},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"

    claimed = main.claim_next_job()
    assert claimed is not None
    assert claimed[0] == job_id
    main.process_claimed_job(*claimed)

    completed = client.get(f"/jobs/{job_id}", headers=HEADERS)
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"
    assert completed.json()["result"]["deliverables"][0]["work_package"] == "Mocked output"


def test_dashboard_loads_jobs_when_access_token_changes(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "tokenInput.addEventListener('change',load)" in response.text


def test_dashboard_uses_session_storage_not_local_storage(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "sessionStorage" in response.text
    assert "localStorage" not in response.text


def test_security_headers_are_applied(client):
    response = client.get("/")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


def test_plan_rejects_more_than_eight_deliverables(monkeypatch):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "true")
    async def oversized(_system, _user):
        return json.dumps({"deliverables": [{} for _ in range(9)]})
    monkeypatch.setattr(main.provider, "ask", oversized)
    with pytest.raises(RuntimeError, match="invalid plan format"):
        import asyncio
        asyncio.run(main.make_plan("Build a game"))


def test_plan_rejects_non_object_deliverables(monkeypatch):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "true")
    async def malformed(_system, _user):
        return json.dumps({"deliverables": ["not an object"]})
    monkeypatch.setattr(main.provider, "ask", malformed)
    with pytest.raises(RuntimeError, match="invalid plan format"):
        import asyncio
        asyncio.run(main.make_plan("Build a game"))


@pytest.mark.parametrize("plan", [
    {"summary": "", "deliverables": [{}], "dependencies": [], "risks": [], "needs_user_approval": True},
    {"summary": "Plan", "deliverables": [{"name": "A", "discipline": "B", "task": "C", "acceptance_criteria": []}], "dependencies": [], "risks": [], "needs_user_approval": True},
    {"summary": "Plan", "deliverables": [{"name": "A", "discipline": "B", "task": "C", "acceptance_criteria": ["ok"]}], "dependencies": [], "risks": [], "needs_user_approval": "yes"},
    {"summary": "Plan", "deliverables": [{"name": "A", "discipline": "B", "task": "C", "acceptance_criteria": ["ok"]}], "dependencies": "none", "risks": [], "needs_user_approval": True},
])
def test_plan_rejects_incomplete_or_malformed_structure(monkeypatch, plan):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "true")
    async def malformed(_system, _user):
        return json.dumps(plan)
    monkeypatch.setattr(main.provider, "ask", malformed)
    with pytest.raises(RuntimeError, match="invalid plan format"):
        import asyncio
        asyncio.run(main.make_plan("Build a game"))


def test_plan_accepts_complete_bounded_structure(monkeypatch):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "true")
    valid = {
        "summary": "A small playable prototype",
        "deliverables": [{
            "name": "Prototype",
            "discipline": "game design",
            "task": "Define the core loop",
            "acceptance_criteria": ["Core loop is documented"],
        }],
        "dependencies": [],
        "risks": ["Scope may expand"],
        "needs_user_approval": True,
    }
    async def response(_system, _user):
        return json.dumps(valid)
    monkeypatch.setattr(main.provider, "ask", response)
    import asyncio
    generated = asyncio.run(main.make_plan("Build a game"))
    assert generated["summary"] == valid["summary"]
    assert generated["deliverables"][0]["name"] == "Prototype"
    assert generated["deliverables"][0]["id"] == "task-01"
    assert generated["deliverables"][0]["role"] == "game-design"
    assert generated["deliverables"][0]["depends_on"] == []
    assert generated["risks"] == valid["risks"]


def test_provider_calls_are_disabled_by_default(monkeypatch):
    import asyncio
    monkeypatch.delenv("ALLOW_BILLABLE_AI", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    configured = main.Provider()
    with pytest.raises(RuntimeError, match="No provider request was sent"):
        asyncio.run(configured.ask("system", "user"))


def test_every_job_endpoint_requires_authentication(client):
    created = create_job(client).json()
    job_id = created["id"]
    assert client.post("/jobs", json={"instruction": "Make a game"}).status_code == 401
    assert client.get("/jobs").status_code == 401
    assert client.get(f"/jobs/{job_id}").status_code == 401
    assert client.post(
        f"/jobs/{job_id}/approval", json={"approved": True}
    ).status_code == 401

def test_dashboard_script_csp_uses_unique_per_response_nonce(client):
    import re
    first = client.get("/")
    second = client.get("/")
    csp = first.headers["content-security-policy"]
    match = re.search(r"script-src 'nonce-([^']+)'", csp)
    assert match
    nonce = match.group(1)
    assert re.search(r'<script nonce="' + re.escape(nonce) + r'">', first.text)
    script_policy = csp.split("script-src", 1)[1].split(";", 1)[0]
    assert "'unsafe-inline'" not in script_policy
    second_nonce = re.search(r"script-src 'nonce-([^']+)'", second.headers["content-security-policy"]).group(1)
    assert nonce != second_nonce


def test_dashboard_has_no_inline_event_handlers(client):
    response = client.get("/")
    assert "onchange=" not in response.text
    assert "onclick=" not in response.text


def test_approval_after_job_is_running_returns_conflict(client):
    job_id = create_job(client).json()["id"]
    approved = client.post(
        f"/jobs/{job_id}/approval", headers=HEADERS,
        json={"approved": True},
    )
    assert approved.status_code == 200
    claimed = main.claim_next_job()
    assert claimed is not None and claimed[0] == job_id

    replay = client.post(
        f"/jobs/{job_id}/approval", headers=HEADERS,
        json={"approved": False},
    )
    assert replay.status_code == 409


def test_approval_of_unknown_job_returns_not_found(client):
    response = client.post(
        "/jobs/does-not-exist/approval", headers=HEADERS,
        json={"approved": True},
    )
    assert response.status_code == 404


def test_approval_requires_boolean_value(client):
    job_id = create_job(client).json()["id"]
    for payload in ({}, {"approved": "yes"}, {"approved": 1}):
        response = client.post(
            f"/jobs/{job_id}/approval", headers=HEADERS, json=payload
        )
        assert response.status_code == 422


def test_wrong_token_cannot_read_or_change_job(client):
    job_id = create_job(client).json()["id"]
    wrong = {"X-Studio-Token": "not-the-token"}
    assert client.get("/jobs", headers=wrong).status_code == 401
    assert client.get(f"/jobs/{job_id}", headers=wrong).status_code == 401
    assert client.post(
        f"/jobs/{job_id}/approval", headers=wrong,
        json={"approved": True},
    ).status_code == 401


def test_dashboard_escapes_all_dynamic_job_content(client):
    response = client.get("/")
    assert response.status_code == 200
    page = response.text
    # The dashboard builds HTML from API data; every dynamic field must pass
    # through esc() before being inserted into innerHTML.
    assert "esc(j.status.toUpperCase())" in page
    assert "esc(j.id.slice(0,8))" in page
    assert "esc(j.prompt)" in page
    assert "esc(JSON.stringify(j.plan,null,2))" in page
    assert "esc(JSON.stringify(j.result,null,2))" in page
    assert "esc(j.error)" in page
    assert "function esc(s)" in page


def test_provider_disabled_request_fails_closed_without_creating_job(client, monkeypatch):
    async def disabled(_instruction):
        raise RuntimeError(
            "External AI calls are disabled to prevent charges. "
            "No provider request was sent."
        )
    monkeypatch.setattr(main, "make_plan", disabled)

    response = create_job(client)

    assert response.status_code == 503
    assert "No provider request was sent" in response.json()["detail"]
    assert client.get("/jobs", headers=HEADERS).json() == []


def test_rejected_job_is_never_claimed_by_worker(client):
    job_id = create_job(client).json()["id"]
    rejected = client.post(
        f"/jobs/{job_id}/approval", headers=HEADERS,
        json={"approved": False},
    )
    assert rejected.status_code == 200

    assert main.claim_next_job() is None
    job = client.get(f"/jobs/{job_id}", headers=HEADERS).json()
    assert job["status"] == "rejected"


def test_job_list_is_bounded_to_latest_100(client):
    with sqlite3.connect(main.DB) as connection:
        for index in range(105):
            timestamp = f"2026-01-01T00:00:{index:02d}+00:00"
            connection.execute(
                "INSERT INTO jobs(id,prompt,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?)",
                (f"job-{index:03d}", "test", "rejected", timestamp, timestamp),
            )

    jobs = client.get("/jobs", headers=HEADERS)
    assert jobs.status_code == 200
    assert len(jobs.json()) == 100


def test_provider_never_constructs_http_client_when_billing_is_disabled(monkeypatch):
    import asyncio

    monkeypatch.setenv("ALLOW_BILLABLE_AI", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    configured = main.Provider()

    def forbidden_client(*_args, **_kwargs):
        pytest.fail("HTTP client must not be created while billable AI is disabled")

    monkeypatch.setattr(main.httpx, "AsyncClient", forbidden_client)
    with pytest.raises(RuntimeError, match="disabled to prevent charges"):
        asyncio.run(configured.ask("system", "user"))


def test_full_lifecycle_runs_real_specialist_orchestration_with_mock_provider(client, monkeypatch):
    async def fake_provider(_system, user):
        item = json.loads(user)
        return f"Mock specialist output for {item['name']}"

    monkeypatch.setattr(main.provider, "ask", fake_provider)

    created = create_job(client)
    assert created.status_code == 200
    job_id = created.json()["id"]
    plan = created.json()["plan"]
    assert plan["deliverables"][0]["name"] == "Prototype"

    approved = client.post(
        f"/jobs/{job_id}/approval",
        headers=HEADERS,
        json={"approved": True},
    )
    assert approved.status_code == 200

    claimed = main.claim_next_job()
    assert claimed is not None and claimed[0] == job_id
    main.process_claimed_job(*claimed)

    completed = client.get(f"/jobs/{job_id}", headers=HEADERS)
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"
    result = completed.json()["result"]
    assert result["execution_mode"] == "dependency_aware_supervised_specialists"
    assert result["failed_count"] == 0
    assert result["deliverables"][0]["status"] == "completed"
    assert result["deliverables"][0]["work_package"] == (
        "Mock specialist output for Prototype"
    )


def test_approval_uses_free_local_execution_when_billable_ai_is_disabled(client, monkeypatch):
    job_id = create_job(client).json()["id"]
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "false")

    response = client.post(
        f"/jobs/{job_id}/approval",
        headers=HEADERS,
        json={"approved": True},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "approved"
    claimed = main.claim_next_job()
    assert claimed is not None and claimed[0] == job_id
    main.process_claimed_job(*claimed)
    job = client.get(f"/jobs/{job_id}", headers=HEADERS).json()
    assert job["status"] == "completed"
    assert job["result"]["execution_mode"] == "offline_local_templates"


def test_rejection_remains_available_when_billable_ai_is_disabled(client, monkeypatch):
    job_id = create_job(client).json()["id"]
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "false")

    response = client.post(
        f"/jobs/{job_id}/approval",
        headers=HEADERS,
        json={"approved": False},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "rejected"


def test_unknown_job_returns_not_found_when_billable_ai_is_disabled(client, monkeypatch):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "false")
    response = client.post(
        "/jobs/not-real/approval",
        headers=HEADERS,
        json={"approved": True},
    )
    assert response.status_code == 404


def test_running_job_returns_conflict_when_billable_ai_is_disabled(client, monkeypatch):
    job_id = create_job(client).json()["id"]
    with sqlite3.connect(main.DB) as connection:
        connection.execute(
            "UPDATE jobs SET status='running' WHERE id=?", (job_id,)
        )
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "false")

    response = client.post(
        f"/jobs/{job_id}/approval",
        headers=HEADERS,
        json={"approved": True},
    )
    assert response.status_code == 409


def test_health_returns_service_unavailable_when_database_is_down(client, monkeypatch):
    def unavailable():
        raise sqlite3.OperationalError("simulated database outage")
    monkeypatch.setattr(main, "connect", unavailable)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "Studio database is unavailable."


def test_health_returns_service_unavailable_when_database_path_fails(client, monkeypatch):
    def unavailable():
        raise OSError("simulated filesystem failure")
    monkeypatch.setattr(main, "connect", unavailable)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "Studio database is unavailable."


def test_health_returns_service_unavailable_when_worker_is_down(client, monkeypatch):
    monkeypatch.setattr(main, "worker_thread", None)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "Studio background worker is unavailable."


def test_health_returns_success_when_database_and_worker_are_healthy(client):
    assert main.worker_thread is not None
    assert main.worker_thread.is_alive()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_artifact_pack_requires_auth_and_completed_job(client):
    created = create_job(client).json()
    job_id = created["id"]
    assert client.get(f"/jobs/{job_id}/artifacts.zip").status_code == 401
    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    assert response.status_code == 409
    assert "only after specialist work has finished" in response.json()["detail"]


def test_artifact_pack_contains_brief_plan_deliverables_and_acceptance_checklist(client, monkeypatch):
    import io
    import zipfile

    async def fake_execution(plan):
        return {
            "deliverables": [{
                "deliverable": "Prototype / unsafe name",
                "discipline": "game design",
                "status": "completed",
                "work_package": "Create the core loop and test it.",
            }],
            "failed_count": 0,
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)
    created = create_job(client).json()
    job_id = created["id"]
    approved = client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    assert approved.status_code == 200
    claimed = main.claim_next_job()
    assert claimed is not None
    main.process_claimed_job(*claimed)

    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = archive.namelist()
        assert "brief.md" in names
        assert "production-plan.json" in names
        assert "acceptance-checklist.md" in names
        assert "deliverables/01-Prototype-unsafe-name.md" in names
        assert "Create the core loop and test it." in archive.read(
            "deliverables/01-Prototype-unsafe-name.md"
        ).decode()


def test_artifact_pack_rejects_unknown_job(client):
    response = client.get("/jobs/missing/artifacts.zip", headers=HEADERS)
    assert response.status_code == 404


def test_dashboard_offers_download_for_completed_work(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Download production pack (.zip)" in response.text
    assert "data-download" in response.text
    assert "downloadPack" in response.text


def test_local_plan_is_available_without_provider_calls(monkeypatch):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "false")
    async def forbidden(*_args, **_kwargs):
        pytest.fail("Offline planning must not call a provider")
    monkeypatch.setattr(main.provider, "ask", forbidden)
    import asyncio
    plan = asyncio.run(main.make_plan("Build a simple family budget app"))
    assert plan["planning_mode"] == "offline_rule_based"
    assert len(plan["deliverables"]) == 3
    assert "family budget app" in plan["deliverables"][0]["task"]


def test_local_execution_creates_work_packages_without_provider(monkeypatch):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "false")
    async def forbidden(*_args, **_kwargs):
        pytest.fail("Offline execution must not call a provider")
    monkeypatch.setattr(main.provider, "ask", forbidden)
    import asyncio
    result = asyncio.run(main.execute_plan(main.make_local_plan("Make a game")))
    assert result["execution_mode"] == "offline_local_templates"
    assert result["failed_count"] == 0
    assert len(result["deliverables"]) == 3
    assert "No external AI" in result["deliverables"][0]["work_package"]


def test_offline_web_brief_generates_safe_starter_files():
    plan = main.make_local_plan("Build a task tracker web app for <script>alert('x')</script>")
    result = main.execute_local_plan(plan)
    files = {item["path"]: item["content"] for item in result["project_files"]}
    assert set(files) == {"index.html", "styles.css", "app.js", "README.md"}
    assert "&lt;script&gt;" in files["index.html"]
    assert "<script>alert('x')</script>" not in files["index.html"]
    assert "addEventListener" in files["app.js"]


def test_non_web_offline_brief_does_not_get_web_scaffold():
    plan = main.make_local_plan("Write a tabletop campaign setting")
    result = main.execute_local_plan(plan)
    assert result["project_files"] == []


def test_artifact_pack_includes_generated_web_starter_files(client, monkeypatch):
    import io
    import zipfile

    async def fake_execution(plan):
        return {
            "deliverables": [{"deliverable": "Web app", "discipline": "development",
                              "status": "completed", "work_package": "Build it."}],
            "project_files": [{"path": "index.html", "content": "<h1>Starter</h1>"},
                              {"path": "app.js", "content": "console.log('ready')"}],
            "failed_count": 0,
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client, "Build a web app").json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    claimed = main.claim_next_job()
    assert claimed is not None
    main.process_claimed_job(*claimed)
    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.read("project/index.html").decode() == "<h1>Starter</h1>"
        assert archive.read("project/app.js").decode() == "console.log('ready')"


def test_task_tracker_brief_generates_functional_browser_app():
    result = main.execute_local_plan(main.make_local_plan("Build a task tracker web app"))
    files = {item["path"]: item["content"] for item in result["project_files"]}
    assert set(files) == {"index.html", "styles.css", "app.js", "README.md"}
    js = files["app.js"]
    for feature in ("localStorage", "addEventListener", "filter", "task.done", "tasks.filter"):
        assert feature in js
    assert "textContent=task.title" in js
    assert "innerHTML" not in js
    assert "not synchronised across devices" in files["README.md"]


def test_generic_web_brief_does_not_claim_website_implementation():
    result = main.execute_local_plan(main.make_local_plan("Build a website"))
    assert result["project_files"] == []


def test_project_brief_generates_editable_markdown_and_static_qa():
    request = "Create a project brief for a family budgeting app"
    result = main.execute_local_plan(main.make_local_plan(request))
    files = {item["path"]: item["content"] for item in result["project_files"]}
    assert set(files) == {"project-brief.md", "README.md"}
    assert request in files["project-brief.md"]
    assert "## 8. Acceptance criteria" in files["project-brief.md"]
    assert "To confirm" in files["project-brief.md"]
    assert result["qa_report"]["status"] == "passed"
    assert result["qa_report"]["scope"] == "static_source_checks_only"


def test_project_brief_does_not_trigger_on_generic_project_word():
    assert main.make_project_brief("Build a project") is None


def test_project_brief_qa_fails_when_required_sections_are_missing():
    report = main.qa_generated_project([
        {"path": "project-brief.md", "content": "# Incomplete"},
        {"path": "README.md", "content": "Draft"},
    ])
    assert report["status"] == "needs_review"
    assert not next(c for c in report["checks"] if c["name"] == "required_sections")["passed"]


def test_business_landing_page_brief_generates_editable_static_site():
    result = main.execute_local_plan(main.make_local_plan("Build a website for my bakery"))
    files = {item["path"]: item["content"] for item in result["project_files"]}
    assert set(files) == {"index.html", "styles.css", "README.md"}
    assert "Replace this placeholder" in files["index.html"]
    assert "hello@example.com" in files["index.html"]
    assert "Business landing page starter" in files["README.md"]
    assert result["qa_report"]["status"] == "passed"
    assert result["qa_report"]["scope"] == "static_source_checks_only"


def test_task_tracker_brief_is_escaped_in_generated_html():
    result = main.execute_local_plan(main.make_local_plan("Build a task tracker for <script>alert(1)</script>"))
    html = next(item["content"] for item in result["project_files"] if item["path"] == "index.html")
    assert "&lt;script&gt;" in html
    assert "<script>alert(1)</script>" not in html


def test_task_tracker_qa_report_passes_static_checks_and_states_limits():
    result = main.execute_local_plan(main.make_local_plan("Build a task tracker web app"))
    report = result["qa_report"]
    assert report["status"] == "passed"
    assert report["scope"] == "static_source_checks_only"
    assert len(report["checks"]) == 8
    assert all(item["passed"] for item in report["checks"])
    assert any("No real browser" in item for item in report["not_tested"])


def test_non_app_brief_has_no_fake_qa_report():
    result = main.execute_local_plan(main.make_local_plan("Write a tabletop campaign setting"))
    assert result["qa_report"] is None


def test_artifact_pack_includes_qa_report(client, monkeypatch):
    import io
    import json
    import zipfile

    async def fake_execution(plan):
        return {
            "deliverables": [{"deliverable": "Taskboard", "discipline": "development",
                              "status": "completed", "work_package": "Build it."}],
            "project_files": [{"path": "index.html", "content": "<h1>Taskboard</h1>"}],
            "qa_report": {"status": "passed", "scope": "static_source_checks_only", "checks": []},
            "failed_count": 0,
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client, "Build a task tracker").json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    claimed = main.claim_next_job()
    assert claimed is not None
    main.process_claimed_job(*claimed)
    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        report = json.loads(archive.read("qa-report.json"))
        assert report["status"] == "needs_review"
        assert report["scope"] == "static_source_checks_only"
        assert any(not item["passed"] for item in report["checks"])


def test_offline_outputs_distinguish_prepared_handoffs_from_generated_app():
    result = main.execute_local_plan(main.make_local_plan("Build a task tracker web app"))
    handoffs = [item for item in result["deliverables"] if item["generated_by"] == "local_template" and item["status"] == "prepared"]
    generated = [item for item in result["deliverables"] if item["status"] == "generated"]
    assert len(handoffs) == 3
    assert len(generated) == 1
    assert generated[0]["deliverable"] == "Taskboard browser application"
    assert "static source checks" in result["execution_summary"]


def test_unsupported_offline_brief_says_no_finished_deliverable_was_generated():
    result = main.execute_local_plan(main.make_local_plan("Build a mobile game"))
    assert all(item["status"] == "prepared" for item in result["deliverables"])
    assert "No finished application" in result["execution_summary"]


def test_dashboard_explains_offline_execution_and_static_qa_scope(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Static QA:" in response.text
    assert "Browser testing not included." in response.text
    assert "Technical result data" in response.text


def test_local_plan_has_explicit_specialist_roles_and_dependency_chain():
    plan = main.make_local_plan("Make a game")
    layers = main.workflow_layers(plan)
    assert [[item["id"] for item in layer] for layer in layers] == [
        ["production-spec"], ["implementation-plan"], ["quality-plan"]
    ]
    result = main.execute_local_plan(plan)
    assert [item["work_package_id"] for item in result["deliverables"][:3]] == [
        "production-spec", "implementation-plan", "quality-plan"
    ]
    assert result["deliverables"][1]["depends_on"] == ["production-spec"]
    assert result["deliverables"][2]["specialist_role"] == "quality-and-release"


def test_workflow_graph_rejects_unknown_dependency_and_cycle():
    unknown = {
        "deliverables": [
            {"id": "a", "role": "producer", "depends_on": ["missing"]},
        ]
    }
    with pytest.raises(ValueError, match="Unknown dependency"):
        main.workflow_layers(unknown)
    cyclic = {
        "deliverables": [
            {"id": "a", "role": "producer", "depends_on": ["b"]},
            {"id": "b", "role": "builder", "depends_on": ["a"]},
        ]
    }
    with pytest.raises(ValueError, match="cycle"):
        main.workflow_layers(cyclic)


def test_dependency_failure_blocks_downstream_specialist_but_not_independent_work(monkeypatch):
    monkeypatch.setenv("ALLOW_BILLABLE_AI", "true")
    calls = []
    async def specialist(_system, user):
        item = json.loads(user)
        calls.append(item["id"])
        if item["id"] == "design":
            raise RuntimeError("design failed")
        return "done: " + item["id"]
    monkeypatch.setattr(main.provider, "ask", specialist)
    plan = {
        "summary": "Dependency test",
        "deliverables": [
            {"id": "design", "role": "designer", "name": "Design", "discipline": "design",
             "task": "Design", "acceptance_criteria": ["Ready"], "depends_on": []},
            {"id": "build", "role": "builder", "name": "Build", "discipline": "engineering",
             "task": "Build", "acceptance_criteria": ["Built"], "depends_on": ["design"]},
            {"id": "docs", "role": "writer", "name": "Docs", "discipline": "writing",
             "task": "Document", "acceptance_criteria": ["Written"], "depends_on": []},
        ],
        "dependencies": [], "risks": [], "needs_user_approval": True,
    }
    result = __import__("asyncio").run(main.execute_plan(plan))
    by_id = {item["work_package_id"]: item for item in result["deliverables"]}
    assert by_id["design"]["status"] == "failed"
    assert by_id["build"]["status"] == "blocked"
    assert by_id["build"]["blocked_by"] == ["design"]
    assert by_id["docs"]["status"] == "completed"
    assert set(calls) == {"design", "docs"}
    assert result["failed_count"] == 1
    assert result["blocked_count"] == 1


def test_dependency_workflow_is_visible_in_dashboard_result(client, monkeypatch):
    async def fake_execution(_plan):
        return {
            "deliverables": [{
                "deliverable": "Implementation", "work_package_id": "build",
                "specialist_role": "builder", "depends_on": ["design"], "status": "blocked",
                "blocked_by": ["design"],
            }],
            "workflow": {"layers": [["design"], ["build"]], "dependency_edges": [{"from": "design", "to": "build"}]},
            "failed_count": 1,
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client).json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    claimed = main.claim_next_job()
    main.process_claimed_job(*claimed)
    page = client.get("/")
    assert "Workflow order:" in page.text
    # The dashboard JS renders roles, dependency edges and blocked reasons from result data.
    assert "specialist_role" in page.text
    assert "blocked_by" in page.text


def test_artifact_pack_exports_dependency_graph_and_role_metadata(client, monkeypatch):
    import io
    import zipfile

    async def fake_execution(_plan):
        return {
            "deliverables": [{
                "deliverable": "Build", "work_package_id": "build",
                "specialist_role": "builder", "depends_on": ["design"],
                "status": "completed", "work_package": "Build notes",
            }],
            "workflow": {"layers": [["design"], ["build"]], "dependency_edges": [{"from": "design", "to": "build"}]},
            "failed_count": 0,
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client).json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    claimed = main.claim_next_job()
    main.process_claimed_job(*claimed)
    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        graph = json.loads(archive.read("workflow.json"))
        assert graph["layers"] == [["design"], ["build"]]
        handoff = archive.read("deliverables/01-Build.md").decode()
        assert "Specialist role:** builder" in handoff
        assert "Dependencies:** design" in handoff


def test_landing_page_qa_report_checks_navigation_and_placeholders():
    files = main.make_landing_page("Build a business website")
    report = main.qa_generated_project(files)
    assert report["status"] == "passed"
    assert len(report["checks"]) == 6
    assert any(check["name"] == "contact_placeholder_disclosed" for check in report["checks"])


def test_landing_page_project_files_are_included_in_production_zip(client, monkeypatch):
    import io
    import zipfile

    async def fake_execution(_plan):
        files = main.make_landing_page("Build a landing page")
        return {
            "deliverables": [],
            "project_files": files,
            "qa_report": main.qa_generated_project(files),
            "failed_count": 0,
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client, "Build a landing page").json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    claimed = main.claim_next_job()
    main.process_claimed_job(*claimed)
    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert "project/index.html" in archive.namelist()
        assert "project/styles.css" in archive.namelist()
        assert "project/README.md" in archive.namelist()
        assert "project/app.js" not in archive.namelist()



def test_project_brief_is_included_in_downloadable_pack(client, monkeypatch):
    import io
    import zipfile

    async def fake_execution(_plan):
        files = main.make_project_brief("Create a project brief")
        return {
            "deliverables": [],
            "project_files": files,
            "qa_report": main.qa_generated_project(files),
            "failed_count": 0,
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client, "Create a project brief").json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    claimed = main.claim_next_job()
    main.process_claimed_job(*claimed)
    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert "project/project-brief.md" in archive.namelist()
        assert "project/README.md" in archive.namelist()



def completed_workspace_job(client, monkeypatch):
    async def fake_execution(_plan):
        files = main.make_web_starter("Build a task tracker")
        return {
            "deliverables": [],
            "project_files": files,
            "qa_report": main.qa_generated_project(files),
            "failed_count": 0,
            "execution_mode": "offline_local_templates",
        }
    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client, "Build a task tracker").json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    main.process_claimed_job(*main.claim_next_job())
    return job_id


def test_workspace_lists_previewable_files_and_initial_qa(client, monkeypatch):
    job_id = completed_workspace_job(client, monkeypatch)
    response = client.get(f"/jobs/{job_id}/workspace", headers=HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert {item["path"] for item in data["files"]} == {"index.html", "styles.css", "app.js", "README.md"}
    assert all(item["revision"] == 0 for item in data["files"])
    assert data["qa_report"]["status"] == "passed"
    assert "does not execute" in data["execution_policy"]


def test_workspace_saves_append_only_revisions_and_rejects_stale_writes(client, monkeypatch):
    job_id = completed_workspace_job(client, monkeypatch)
    body = {"path": "README.md", "content": "# Revised README\n", "expected_revision": 0}
    saved = client.post(f"/jobs/{job_id}/workspace/revisions", headers=HEADERS, json=body)
    assert saved.status_code == 200
    assert saved.json()["revision"] == 1
    stale = client.post(f"/jobs/{job_id}/workspace/revisions", headers=HEADERS, json=body)
    assert stale.status_code == 409
    workspace = client.get(f"/jobs/{job_id}/workspace", headers=HEADERS).json()
    readme = next(item for item in workspace["files"] if item["path"] == "README.md")
    assert readme["content"] == "# Revised README\n"
    assert [entry["revision"] for entry in readme["history"]] == [1]


def test_workspace_rejects_unknown_paths_and_unauthorized_access(client, monkeypatch):
    job_id = completed_workspace_job(client, monkeypatch)
    denied = client.get(f"/jobs/{job_id}/workspace")
    assert denied.status_code == 401
    invalid = client.post(
        f"/jobs/{job_id}/workspace/revisions", headers=HEADERS,
        json={"path": "../outside.txt", "content": "bad", "expected_revision": 0},
    )
    assert invalid.status_code == 400


def test_workspace_revision_is_included_in_downloaded_project_pack(client, monkeypatch):
    import io
    import zipfile

    job_id = completed_workspace_job(client, monkeypatch)
    saved = client.post(
        f"/jobs/{job_id}/workspace/revisions", headers=HEADERS,
        json={"path": "README.md", "content": "# Latest workspace version\n", "expected_revision": 0},
    )
    assert saved.status_code == 200
    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.read("project/README.md").decode() == "# Latest workspace version\n"
        report = json.loads(archive.read("qa-report.json").decode())
        assert report["status"] == "passed"
        assert report["scope"] == "static_source_checks_only"



def test_workspace_manifest_hashes_and_sizes_match_exact_file_content(client, monkeypatch):
    import hashlib

    job_id = completed_workspace_job(client, monkeypatch)
    response = client.get(f"/jobs/{job_id}/workspace", headers=HEADERS)
    assert response.status_code == 200
    data = response.json()
    by_path = {item["path"]: item for item in data["files"]}
    manifest = {item["path"]: item for item in data["manifest"]}
    assert set(manifest) == set(by_path)
    for path, item in by_path.items():
        encoded = item["content"].encode("utf-8")
        assert manifest[path]["sha256"] == hashlib.sha256(encoded).hexdigest()
        assert manifest[path]["size_bytes"] == len(encoded)
        assert manifest[path]["revision"] == item["revision"]
        assert manifest[path]["media_type"].startswith("text/")


def test_workspace_revision_writes_are_serialized_and_stale_writer_gets_conflict(client, monkeypatch):
    job_id = completed_workspace_job(client, monkeypatch)
    body = {"path": "README.md", "content": "# Competing edit\n", "expected_revision": 0}
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(
            lambda _i: client.post(
                f"/jobs/{job_id}/workspace/revisions", headers=HEADERS, json=body
            ), range(2)
        ))
    assert sorted(response.status_code for response in responses) == [200, 409]
    workspace = client.get(f"/jobs/{job_id}/workspace", headers=HEADERS).json()
    readme = next(item for item in workspace["files"] if item["path"] == "README.md")
    assert readme["revision"] == 1
    assert len(readme["history"]) == 1


def test_zip_exports_manifest_for_latest_saved_revision(client, monkeypatch):
    import io
    import zipfile
    import hashlib

    job_id = completed_workspace_job(client, monkeypatch)
    content = "# Exported revision Ω\n"
    saved = client.post(
        f"/jobs/{job_id}/workspace/revisions", headers=HEADERS,
        json={"path": "README.md", "content": content, "expected_revision": 0},
    )
    assert saved.status_code == 200
    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        manifest = json.loads(archive.read("artifact-manifest.json"))
        readme = next(item for item in manifest if item["path"] == "README.md")
        encoded = content.encode("utf-8")
        assert readme["revision"] == 1
        assert readme["size_bytes"] == len(encoded)
        assert readme["sha256"] == hashlib.sha256(encoded).hexdigest()
        assert archive.read("project/README.md") == encoded



def test_production_capability_registry_is_ordered_and_inspectable():
    catalog = main.capability_catalog()
    assert [item["id"] for item in catalog] == [
        "task_tracker", "business_landing_page", "project_brief"
    ]
    for capability in catalog:
        assert capability["name"]
        assert capability["description"]
        assert capability["trigger"]
        assert capability["outputs"]
        assert capability["validation"]
        assert capability["limitations"]
        assert "detector" not in capability
        assert "generator" not in capability


def test_capability_resolver_routes_explicit_briefs_and_leaves_unknowns_unsupported():
    capability, files = main.resolve_capability("Build a task tracker for my team")
    assert capability["id"] == "task_tracker"
    assert {item["path"] for item in files} == {
        "index.html", "styles.css", "app.js", "README.md"
    }

    capability, files = main.resolve_capability("Create a technical specification")
    assert capability["id"] == "project_brief"
    assert {item["path"] for item in files} == {"project-brief.md", "README.md"}

    capability, files = main.resolve_capability("Make me a 3D action game with online co-op")
    assert capability is None
    assert files == []


def test_capabilities_endpoint_requires_token_and_reports_no_billing(client):
    denied = client.get("/capabilities")
    assert denied.status_code == 401
    response = client.get("/capabilities", headers=HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "offline_local_templates"
    assert isinstance(data["billing_enabled"], bool)
    assert len(data["capabilities"]) == 3
    assert "planning handoffs only" in data["unsupported_request_policy"]



def test_specialist_contracts_define_distinct_responsibilities_and_aliases():
    producer = main.specialist_contract("production")
    builder = main.specialist_contract("Builder")
    qa = main.specialist_contract("quality assurance")
    unknown = main.specialist_contract("audio designer")

    assert producer["id"] == "producer"
    assert "scope" in " ".join(producer["responsibilities"]).lower()
    assert builder["id"] == "implementation-specialist"
    assert "implementation" in builder["purpose"].lower()
    assert qa["id"] == "quality-and-release"
    assert "acceptance" in " ".join(qa["responsibilities"]).lower()
    assert unknown["id"] == "general"


def test_offline_work_packages_include_role_contract_and_handoff_requirements():
    plan = main.make_local_plan("Prepare a project delivery plan")
    result = main.execute_local_plan(plan)
    packages = {
        item["specialist_role"]: item
        for item in result["deliverables"]
    }
    assert packages["producer"]["specialist_contract"] == "producer"
    assert packages["implementation-specialist"]["specialist_contract"] == "implementation-specialist"
    assert packages["quality-and-release"]["specialist_contract"] == "quality-and-release"
    for item in packages.values():
        assert item["handoff_requirements"]
        assert "SPECIALIST CONTRACT:" in item["work_package"]
        assert "PURPOSE:" in item["work_package"]



@pytest.mark.parametrize(
    "files, expected_detail",
    [
        (
            [
                {"path": "index.html", "content": "<!doctype html>"},
                {"path": "index.html", "content": "<!doctype html>"},
            ],
            "Duplicate artifact path",
        ),
        (
            [{"path": "../outside.txt", "content": "not a project artifact"}],
            "Unsupported artifact path",
        ),
        (
            [{"path": "index.html", "content": "<!doctype html>"}, {"path": "styles.css"}],
            "non-text content",
        ),
        ([], "empty or is not a file list"),
    ],
)
def test_static_qa_rejects_malformed_artifact_bundles(files, expected_detail):
    report = main.qa_generated_project(files)
    assert report["status"] == "needs_review"
    assert report["scope"] == "static_source_checks_only"
    structure = next(
        check for check in report["checks"]
        if check["name"] == "artifact_bundle_structure"
    )
    assert structure["passed"] is False
    assert expected_detail in structure["detail"]
    assert any("Content checks were not run" in item for item in report["not_tested"])


def test_static_qa_accepts_a_valid_generated_landing_page_bundle():
    files = main.make_landing_page("Build a business website")
    report = main.qa_generated_project(files)
    assert report["status"] == "passed"
    structure = next(
        check for check in report["checks"]
        if check["name"] == "artifact_bundle_structure"
    )
    assert structure["passed"] is True


def test_dashboard_uses_responsive_professional_visual_system(client):
    response = client.get("/")
    assert response.status_code == 200
    page = response.text
    for design_token in (
        "--surface-raised", "--border", "--accent", "PRODUCTION WORKSPACE",
        "radial-gradient", "focus-visible", "prefers-reduced-motion",
        "@media(max-width:640px)",
    ):
        assert design_token in page
    assert "max-width:1040px" in page
    assert "font-size:clamp(" in page


def test_zip_export_rejects_duplicate_project_paths_as_one_invalid_bundle(client, monkeypatch):
    import io
    import zipfile

    async def fake_execution(_plan):
        files = [
            {"path": "index.html", "content": "<!doctype html><title>First</title>"},
            {"path": "index.html", "content": "<!doctype html><title>Second</title>"},
            {"path": "styles.css", "content": "body{color:black}"},
        ]
        return {
            "deliverables": [],
            "project_files": files,
            "qa_report": main.qa_generated_project(files),
            "failed_count": 0,
        }

    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client, "Build a landing page").json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    main.process_claimed_job(*main.claim_next_job())

    response = client.get(f"/jobs/{job_id}/artifacts.zip", headers=HEADERS)
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = archive.namelist()
        assert not any(name.startswith("project/") for name in names)
        assert names.count("artifact-manifest.json") == 1
        assert json.loads(archive.read("artifact-manifest.json")) == []
        report = json.loads(archive.read("qa-report.json"))
        assert report["status"] == "needs_review"
        assert any(
            "Duplicate artifact path" in check["detail"]
            for check in report["checks"]
        )


def test_workspace_withholds_malformed_duplicate_bundle_instead_of_reporting_false_pass(client, monkeypatch):
    async def fake_execution(_plan):
        files = [
            {"path": "index.html", "content": "<!doctype html><title>First</title>"},
            {"path": "index.html", "content": "<!doctype html><title>Second</title>"},
            {"path": "styles.css", "content": "body{color:black}"},
        ]
        return {
            "deliverables": [],
            "project_files": files,
            "qa_report": main.qa_generated_project(files),
            "failed_count": 0,
            "execution_mode": "offline_local_templates",
        }

    monkeypatch.setattr(main, "execute_plan", fake_execution)
    job_id = create_job(client, "Build a landing page").json()["id"]
    client.post(f"/jobs/{job_id}/approval", headers=HEADERS, json={"approved": True})
    main.process_claimed_job(*main.claim_next_job())

    response = client.get(f"/jobs/{job_id}/workspace", headers=HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["workspace_available"] is False
    assert data["files"] == []
    assert data["manifest"] == []
    assert data["qa_report"]["status"] == "needs_review"
    assert "structure is invalid" in data["workspace_message"]
    assert any(
        "Duplicate artifact path" in check["detail"]
        for check in data["qa_report"]["checks"]
    )
