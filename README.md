# Studio Boss — first working foundation

A supervised AI production coordinator. The dashboard accepts plain-language briefs, asks one configured AI model to turn them into a structured production plan, lets you approve or reject that plan, then generates specialist work packages. It stores jobs in SQLite and runs a background worker.

## Current scope

This is an MVP foundation, not yet the complete autonomous art/game/anime studio. It does not launch external agents, execute generated code, or create image, video, audio or 3D assets. Those capabilities require separately configured provider credentials, tool adapters, isolated worker environments and per-tool permissions.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Windows: copy .env.example .env
# Add OPENAI_API_KEY or ANTHROPIC_API_KEY and a strong STUDIO_API_TOKEN to .env
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Enter the Studio access token in the dashboard. API docs: `/docs`; health: `/health`.

## Docker

```bash
docker build -t studio-boss .
docker run --rm -p 8000:8000 -e OPENAI_API_KEY=... -e STUDIO_API_TOKEN=... -v studio-data:/data studio-boss
```

## Security and deployment

- Never commit API keys. Use the hosting provider's secret manager.
- Set a long random `STUDIO_API_TOKEN` for any public deployment.
- SQLite is suitable for a single-instance MVP only when its data directory is persistent. Do not scale multiple worker replicas against this SQLite database.
- Add managed Postgres and a durable queue before horizontal scaling.
- Set provider spending limits. Human approval is required before specialist work packages run.

## Tests

Run `python -m pytest -q`.
