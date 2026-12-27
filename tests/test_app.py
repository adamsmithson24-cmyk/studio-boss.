import tempfile
from pathlib import Path
from fastapi.testclient import TestClient
from app import main

_tmp = tempfile.mkdtemp()
main.DATA = Path(_tmp)
main.DB = main.DATA / 'test.db'
main.API_TOKEN = 'test-token'

async def fake_plan(instruction):
    return {
        'summary': 'Test plan',
        'deliverables': [{
            'name': 'Prototype',
            'discipline': 'game design',
            'task': 'Create prototype',
            'acceptance_criteria': ['Runs'],
        }],
        'dependencies': [],
        'risks': [],
        'needs_user_approval': True,
    }

main.make_plan = fake_plan

def test_health_and_approval_flow():
    with TestClient(main.app) as client:
        assert client.get('/health').json()['ok'] is True
        response = client.post(
            '/jobs',
            headers={'X-Studio-Token': 'test-token'},
            json={'instruction': 'Make a small platform game'},
        )
        assert response.status_code == 200
        job_id = response.json()['id']
        assert response.json()['status'] == 'awaiting_approval'
        rejected = client.post(
            f'/jobs/{job_id}/approval',
            headers={'X-Studio-Token': 'test-token'},
            json={'approved': False},
        )
        assert rejected.json()['status'] == 'rejected'
        assert client.get('/jobs', headers={'X-Studio-Token': 'wrong'}).status_code == 401

def test_missing_job():
    with TestClient(main.app) as client:
        assert client.get(
            '/jobs/not-real', headers={'X-Studio-Token': 'test-token'}
        ).status_code == 404

def test_approval_cannot_be_replayed():
    with TestClient(main.app) as client:
        headers = {'X-Studio-Token': 'test-token'}
        response = client.post(
            '/jobs', headers=headers,
            json={'instruction': 'Design a short anime opening'},
        )
        job_id = response.json()['id']
        assert client.post(
            f'/jobs/{job_id}/approval', headers=headers,
            json={'approved': False},
        ).status_code == 200
        assert client.post(
            f'/jobs/{job_id}/approval', headers=headers,
            json={'approved': True},
        ).status_code == 409

def test_auth_fails_closed_without_configured_token():
    original = main.API_TOKEN
    main.API_TOKEN = ''
    try:
        with TestClient(main.app) as client:
            assert client.get('/jobs').status_code == 503
    finally:
        main.API_TOKEN = original


def test_provider_error_redacts_credentials():
    main.provider.openai_key = "sk-test-secret-value"
    main.provider.anthropic_key = ""
    main.API_TOKEN = "studio-test-secret"
    try:
        message = main.safe_error(RuntimeError(
            "request failed with sk-test-secret-value and studio-test-secret"
        ))
        assert "sk-test-secret-value" not in message
        assert "studio-test-secret" not in message
        assert "[REDACTED]" in message
    finally:
        main.provider.openai_key = ""
        main.API_TOKEN = "test-token"


def test_invalid_header_error_is_generic():
    class InvalidHeader(Exception):
        pass
    message = main.safe_error(InvalidHeader("sensitive header value"))
    assert "sensitive header value" not in message
    assert "invalid characters" in message


def test_provider_rejects_embedded_whitespace(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test\nsecret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    configured = main.Provider()
    try:
        import asyncio
        asyncio.run(configured.ask("system", "user"))
        assert False, "Expected invalid provider key to be rejected"
    except RuntimeError as exc:
        assert "invalid" in str(exc).lower()
        assert "sk-test" not in str(exc)
