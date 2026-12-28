# Studio Boss — first working foundation

A supervised AI production coordinator. The dashboard accepts plain-language briefs, asks one configured AI model to turn them into a structured production plan, lets you approve or reject that plan, then generates specialist work packages. It stores jobs in SQLite and runs a background worker.

## Current scope

This is an MVP foundation, not yet the complete autonomous art/game/anime studio. It does not launch external agents, execute generated code, or create image, video, audio or 3D assets. Those capabilities require separately configured provider credentials, tool adapters, isolated worker environments and per-tool permissions.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Windows: copy .env.example .env
# macOS/Linux: cp .env.example .env
# Edit .env and set a strong STUDIO_API_TOKEN.
# Add a provider key only if you intend to use that provider.
# ALLOW_BILLABLE_AI defaults to false. Model requests may incur API charges.
uvicorn app.main:app --reload --env-file .env
```

Open http://127.0.0.1:8000 and enter the Studio access token. API docs: `/docs`; health: `/health`.

**Billing safety:** `ALLOW_BILLABLE_AI=false` prevents external model requests. To use the AI workflow, you must deliberately change it to `true` in your local `.env` file. This opts into potentially billable provider calls. Do not enable it unless you accept those charges.

## Docker

Build the image:

```bash
docker build -t studio-boss .
```

Run with a configured environment file:

```bash
docker run --rm -p 8000:8000 --env-file .env -v studio-data:/data studio-boss
```

The `.env` file is not copied into the image. Keep it private and never commit real credentials.

## Security and deployment

- Never commit API keys. Use the hosting provider's secret manager.
- Set a long random `STUDIO_API_TOKEN` for any public deployment.
- Keep `ALLOW_BILLABLE_AI=false` until you explicitly approve provider usage and understand that API requests can incur charges.
- SQLite is suitable for a single-instance MVP only when its data directory is persistent. Do not scale multiple worker replicas against this SQLite database.
- Add managed Postgres and a durable queue before horizontal scaling.
- Human approval is required before specialist work packages run.

## Tests

Run `python -m pytest -q`.
