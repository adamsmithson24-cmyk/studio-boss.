undefined
def test_security_headers_are_applied(client):
    response = client.get("/")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]

def test_plan_rejects_more_than_eight_deliverables(monkeypatch):
    async def oversized(_system, _user):
        return json.dumps({"deliverables": [{} for _ in range(9)]})
    monkeypatch.setattr(main.provider, "ask", oversized)
    with pytest.raises(RuntimeError, match="invalid plan format"):
        import asyncio
        asyncio.run(main.make_plan("Build a game"))


def test_plan_rejects_non_object_deliverables(monkeypatch):
    async def malformed(_system, _user):
        return json.dumps({"deliverables": ["not an object"]})
    monkeypatch.setattr(main.provider, "ask", malformed)
    with pytest.raises(RuntimeError, match="invalid plan format"):
        import asyncio
        asyncio.run(main.make_plan("Build a game"))
