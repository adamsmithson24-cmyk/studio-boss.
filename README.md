# Studio Boss — supervised production workspace

Studio Boss turns a plain-language brief into a reviewed production plan, waits for human approval, orchestrates specialist work packages through a validated dependency graph, and exports a downloadable handoff pack.

## Free offline mode (default)

With \`ALLOW_BILLABLE_AI=false\` (the default), Studio Boss makes no external model requests. It uses deterministic templates to create:
- a production specification;
- an implementation work package;
- a quality and release plan;
- a working Taskboard browser app for explicitly supported task-tracker briefs;
- an editable static business landing page for explicitly supported landing-page/business-website briefs;
- a ZIP handoff containing the brief, plan, specialist documents, generated project files, QA report and acceptance checklist.

This mode is deliberately bounded: it is not an AI model or general-purpose code generator. It creates two specific website templates and an editable Markdown project brief, not arbitrary applications, games, images, video, audio or 3D assets. These outputs are generated locally at no API cost. Static source checks are included; real-browser acceptance checks run separately in GitHub Actions for the two website templates.


## Supervised specialist workflow engine

Each planned deliverable has a stable work-package ID, a specialist role and an explicit depends_on list. The workflow engine validates IDs and references, rejects self-dependencies and cycles, and builds deterministic execution layers.

- Specialists in the same layer can run concurrently (maximum three in provider mode).
- A later layer starts only after its prerequisites have completed.
- Failed prerequisites block dependent work; independent work can still complete.
- Results retain the work-package ID, role, dependencies and status (completed, failed or blocked).
- The dashboard shows the stage order and each specialist's outcome. The ZIP includes workflow.json and per-specialist metadata.

In free offline mode, the same graph is validated and used to order the prepared handoff documents. These are planning handoffs, not completed specialist production. In provider mode, roles are separate prompts to the configured provider; they are supervised work-package calls, not independent autonomous agents. External production tools, arbitrary code execution and media generation are not connected.

## Optional provider-powered mode

If you deliberately set \`ALLOW_BILLABLE_AI=true\` and configure a supported provider key, the Boss uses that provider to create the plan and specialist work packages. API requests can incur charges independently of any ChatGPT subscription. Keep this disabled unless you explicitly accept those costs.

## Run locally

\`\`\`bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Windows: copy .env.example .env
# macOS/Linux: cp .env.example .env
# Set a strong STUDIO_API_TOKEN. A provider key is optional in offline mode.
uvicorn app.main:app --reload --env-file .env
\`\`\`

Open http://127.0.0.1:8000 and enter the Studio access token. API docs: \`/docs\`; health: \`/health\`.

## Docker

\`\`\`bash
docker build -t studio-boss .
docker run --rm -p 8000:8000 --env-file .env -v studio-data:/data studio-boss
\`\`\`

The \`.env\` file is not copied into the image. Keep it private and never commit real credentials.

## Security and deployment

- Never commit API keys. Use the hosting provider's secret manager.
- Set a long random \`STUDIO_API_TOKEN\` for any public deployment.
- Keep \`ALLOW_BILLABLE_AI=false\` to prevent external model requests.
- SQLite is suitable for a single-instance MVP only when its data directory is persistent. Render Free web services do not provide persistent storage by default, so job history can be lost after restarts or redeploys.
- Do not scale multiple worker replicas against this SQLite database.
- Human approval is required before specialist work begins.

## Current limitations

Studio Boss currently produces plans and work-package documents. It does not yet operate real specialist production tools, execute generated code, or create finished media assets. The next build stages are real artifact generation, isolated tool execution, automated QA and revision workflows. These must be added with explicit permissions and safe execution boundaries.

## Tests

Run \`python -m pytest -q\`.
