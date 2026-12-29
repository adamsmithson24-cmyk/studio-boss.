from __future__ import annotations

import asyncio
import json
import hashlib
import os
import io
import re
import zipfile
from html import escape as html_escape
import secrets
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

DATA = Path(os.getenv("STUDIO_DATA_DIR", "./data"))
DB = DATA / "studio.db"
DATA.mkdir(parents=True, exist_ok=True)
API_TOKEN = os.getenv("STUDIO_API_TOKEN", "")
POLL_SECONDS = float(os.getenv("WORKER_POLL_SECONDS", "2"))

SCHEMA = """CREATE TABLE IF NOT EXISTS jobs (
 id TEXT PRIMARY KEY, prompt TEXT NOT NULL, status TEXT NOT NULL,
 plan TEXT, result TEXT, error TEXT, created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL, approved INTEGER NOT NULL DEFAULT 0
);"""
REVISION_SCHEMA = """CREATE TABLE IF NOT EXISTS artifact_revisions (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
 path TEXT NOT NULL,
 revision INTEGER NOT NULL,
 content TEXT NOT NULL,
 content_sha256 TEXT NOT NULL,
 created_at TEXT NOT NULL,
 UNIQUE(job_id, path, revision)
);"""


def connect():
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA busy_timeout=30000")
    return c


def init_db():
    with connect() as c:
        # Journal mode is a database-level setting: configure it once at
        # startup, not on every connection where it can contend with writers.
        c.execute("PRAGMA journal_mode=WAL")
        c.execute(SCHEMA)
        c.execute(REVISION_SCHEMA)


def recover_interrupted_jobs():
    """Fail jobs left running by a process restart; never silently re-bill them."""
    with connect() as connection:
        return connection.execute(
            "UPDATE jobs SET status='failed',"
            "error='Worker stopped before this job completed. Submit a new job to retry.',"
            "updated_at=? WHERE status='running'",
            (now(),),
        ).rowcount


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_json(value):
    try:
        return json.loads(value) if value else None
    except (TypeError, json.JSONDecodeError):
        return None


def workflow_layers(plan: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Validate the specialist dependency graph and return deterministic runnable layers."""
    deliverables = plan.get("deliverables")
    if not isinstance(deliverables, list) or not 1 <= len(deliverables) <= 8:
        raise ValueError("Workflow must contain between 1 and 8 deliverables")
    seen = set()
    for index, item in enumerate(deliverables, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Deliverable {index} must be an object")
        identifier = item.get("id") or f"task-{index:02d}"
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", identifier):
            raise ValueError(f"Deliverable {index} has an invalid id")
        if identifier in seen:
            raise ValueError(f"Duplicate deliverable id: {identifier}")
        seen.add(identifier)
        item["id"] = identifier
        item["role"] = item.get("role") or str(item.get("discipline", "general")).strip().lower().replace(" ", "-")
        if not isinstance(item["role"], str) or not item["role"].strip() or len(item["role"]) > 80:
            raise ValueError(f"Deliverable {index} has an invalid specialist role")
        dependencies = item.get("depends_on", [])
        if not isinstance(dependencies, list) or len(dependencies) > 8:
            raise ValueError(f"Deliverable {index} has invalid dependencies")
        if any(not isinstance(dep, str) or not dep.strip() for dep in dependencies):
            raise ValueError(f"Deliverable {index} has invalid dependency identifiers")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError(f"Deliverable {index} repeats a dependency")
        item["depends_on"] = dependencies
    by_id = {item["id"]: item for item in deliverables}
    for item in deliverables:
        for dependency in item["depends_on"]:
            if dependency not in by_id:
                raise ValueError(f"Unknown dependency '{dependency}' for '{item['id']}'")
            if dependency == item["id"]:
                raise ValueError(f"Deliverable '{item['id']}' cannot depend on itself")
    remaining = set(by_id)
    completed = set()
    layers = []
    while remaining:
        ready = [item for item in deliverables
                 if item["id"] in remaining and set(item["depends_on"]).issubset(completed)]
        if not ready:
            raise ValueError("Specialist dependency graph contains a cycle")
        layers.append(ready)
        completed.update(item["id"] for item in ready)
        remaining.difference_update(item["id"] for item in ready)
    return layers


def validate_stored_plan(plan: Any) -> dict[str, Any]:
    """Validate persisted plan data before handing it to specialist workers."""
    if not isinstance(plan, dict):
        raise ValueError("Plan must be an object")
    summary = plan.get("summary")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 2000:
        raise ValueError("Plan summary is invalid")
    deliverables = plan.get("deliverables")
    if not isinstance(deliverables, list) or not 1 <= len(deliverables) <= 8:
        raise ValueError("Plan must contain between 1 and 8 deliverables")
    for index, item in enumerate(deliverables):
        if not isinstance(item, dict):
            raise ValueError(f"Deliverable {index + 1} must be an object")
        for field in ("name", "discipline", "task"):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > 2000:
                raise ValueError(f"Deliverable {index + 1} has an invalid {field}")
        criteria = item.get("acceptance_criteria")
        if not isinstance(criteria, list) or not 1 <= len(criteria) <= 12:
            raise ValueError(f"Deliverable {index + 1} has invalid acceptance criteria")
        if any(not isinstance(value, str) or not value.strip() or len(value) > 1000 for value in criteria):
            raise ValueError(f"Deliverable {index + 1} has invalid acceptance criteria")
    for field in ("dependencies", "risks"):
        values = plan.get(field)
        if not isinstance(values, list) or len(values) > 20:
            raise ValueError(f"Plan {field} must be an array of at most 20 strings")
        if any(not isinstance(value, str) or len(value) > 1000 for value in values):
            raise ValueError(f"Plan {field} contains an invalid entry")
    if not isinstance(plan.get("needs_user_approval"), bool):
        raise ValueError("Plan needs_user_approval must be a boolean")
    workflow_layers(plan)
    return plan


class JobIn(BaseModel):
    instruction: str = Field(min_length=3, max_length=12000)


class ApprovalIn(BaseModel):
    approved: bool = Field(strict=True)


class ArtifactRevisionIn(BaseModel):
    path: str = Field(min_length=1, max_length=120)
    content: str = Field(max_length=1000000)
    expected_revision: int = Field(ge=0)


class Provider:
    """HTTP adapter for one configured model provider."""

    def __init__(self):
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    async def ask(self, system: str, user: str) -> str:
        # External model calls can incur charges. They remain disabled unless
        # the operator deliberately opts in through the hosting environment.
        if os.getenv("ALLOW_BILLABLE_AI", "false").strip().lower() not in {"1", "true", "yes"}:
            raise RuntimeError(
                "External AI calls are disabled to prevent charges. "
                "No provider request was sent."
            )
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in self.openai_key):
            raise RuntimeError("OpenAI API key configuration is invalid. Re-enter it in the hosting dashboard.")
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in self.anthropic_key):
            raise RuntimeError("Anthropic API key configuration is invalid. Re-enter it in the hosting dashboard.")
        if self.openai_key:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self.openai_key}"},
                    json={
                        "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "max_tokens": 4000,
                    },
                )
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]

        if self.anthropic_key:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self.anthropic_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": os.getenv(
                            "ANTHROPIC_MODEL", "claude-3-7-sonnet-latest"
                        ),
                        "max_tokens": 4000,
                        "system": system,
                        "messages": [{"role": "user", "content": user}],
                    },
                )
                response.raise_for_status()
                return "".join(
                    part.get("text", "")
                    for part in response.json()["content"]
                    if part.get("type") == "text"
                )

        raise RuntimeError(
            "No model provider configured. Set OPENAI_API_KEY or ANTHROPIC_API_KEY."
        )


provider = Provider()
STOP = threading.Event()
worker_thread = None



def billing_enabled() -> bool:
    return os.getenv("ALLOW_BILLABLE_AI", "false").strip().lower() in {"1", "true", "yes"}


def make_local_plan(instruction: str) -> dict[str, Any]:
    """Create a deterministic plan without external model calls."""
    return {
        "summary": "Offline production plan generated from your brief. Fixed templates are used, not an AI model.",
        "planning_mode": "offline_rule_based",
        "original_brief": instruction,
        "deliverables": [
            {"id": "production-spec", "role": "producer", "depends_on": [],
             "name": "Production specification", "discipline": "production",
             "task": f"Translate this brief into a bounded specification: {instruction}",
             "acceptance_criteria": ["The requested outcome is restated clearly.", "Scope and exclusions are explicit; unknowns are marked as assumptions.", "Supplied platform and user constraints are recorded."]},
            {"id": "implementation-plan", "role": "implementation-specialist", "depends_on": ["production-spec"],
             "name": "Implementation work package", "discipline": "implementation",
             "task": f"Prepare an actionable implementation breakdown for: {instruction}",
             "acceptance_criteria": ["Work is divided into small, ordered tasks.", "Inputs, dependencies and expected outputs are listed.", "No unverified implementation or tool execution is claimed."]},
            {"id": "quality-plan", "role": "quality-and-release", "depends_on": ["implementation-plan"],
             "name": "Quality and release plan", "discipline": "quality assurance",
             "task": f"Define how to verify and hand off the requested outcome: {instruction}",
             "acceptance_criteria": ["Acceptance checks are testable.", "Important failure cases and risks are recorded.", "A human review and release checklist is included."]},
        ],
        "dependencies": [],
        "risks": ["Offline mode is deterministic and cannot infer unstated requirements like a language model.",
                  "Generated work packages are planning documents, not completed application code or media assets."],
        "needs_user_approval": True,
    }



def make_web_starter(instruction: str) -> list[dict[str, str]] | None:
    """Generate a working task-tracker app for explicitly matching briefs."""
    if not re.search(r"\b(task tracker|task-tracker|task manager|to.do list|todo app|to-do app)\b", instruction, re.I):
        return None
    brief = html_escape(instruction[:2000])
    return [
        {"path": "index.html", "content": (
            "<!doctype html>\n<html lang=\"en\">\n<head>\n"
            "  <meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "  <meta name=\"description\" content=\"A private task tracker that saves in this browser\">\n"
            "  <title>Taskboard</title><link rel=\"stylesheet\" href=\"styles.css\">\n"
            "</head>\n<body><main class=\"app\">\n"
            "  <header><p class=\"eyebrow\">STUDIO BOSS · GENERATED APP</p><h1>Taskboard</h1>"
            "<p class=\"intro\">A simple task tracker. Your tasks stay in this browser.</p>"
            "<p class=\"brief\"><strong>Requested brief:</strong> " + brief + "</p></header>\n"
            "  <section class=\"composer\" aria-label=\"Add a task\"><label for=\"taskInput\">New task</label>"
            "<form id=\"taskForm\"><input id=\"taskInput\" maxlength=\"180\" required placeholder=\"What needs doing?\">"
            "<button type=\"submit\">Add task</button></form></section>\n"
            "  <section class=\"toolbar\"><div class=\"filters\" role=\"group\" aria-label=\"Filter tasks\">"
            "<button type=\"button\" data-filter=\"all\" aria-pressed=\"true\">All</button>"
            "<button type=\"button\" data-filter=\"active\" aria-pressed=\"false\">Active</button>"
            "<button type=\"button\" data-filter=\"done\" aria-pressed=\"false\">Completed</button>"
            "</div><p id=\"count\" aria-live=\"polite\">0 tasks</p></section>\n"
            "  <ul id=\"taskList\" class=\"tasks\" aria-label=\"Tasks\"></ul>"
            "  <p id=\"empty\" class=\"empty\">No tasks yet. Add one above.</p>"
            "  <p id=\"status\" class=\"status\" role=\"status\" aria-live=\"polite\"></p>\n"
            "  <footer><button id=\"clearDone\" class=\"quiet\" type=\"button\">Clear completed</button>"
            "<span>Saved locally · No account required</span></footer>\n"
            "</main><script src=\"app.js\" defer></script></body></html>\n"
        )},
        {"path": "styles.css", "content": (
            ":root{font-family:Inter,system-ui,sans-serif;color:#182235;background:#eef1f5}"
            "*{box-sizing:border-box}body{margin:0;padding:28px 16px}.app{max-width:720px;margin:5vh auto;"
            "background:#fff;border:1px solid #e1e6ed;border-radius:18px;padding:clamp(20px,5vw,42px);"
            "box-shadow:0 18px 55px #17203312}.eyebrow{font-size:11px;letter-spacing:.14em;font-weight:800;color:#68758a}"
            "h1{font-size:clamp(36px,7vw,54px);letter-spacing:-.05em;margin:8px 0}.intro{color:#68758a;margin-top:0}"
            "label{display:block;font-weight:700;margin-bottom:8px}form{display:flex;gap:8px}"
            "input{min-width:0;flex:1;border:1px solid #cbd3df;border-radius:9px;padding:12px;font:inherit}"
            "button{border:0;border-radius:9px;padding:11px 14px;background:#243a5b;color:white;font:inherit;cursor:pointer}"
            "button:focus-visible,input:focus-visible{outline:3px solid #e6a04a;outline-offset:2px}"
            ".toolbar,footer{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:24px}"
            ".filters{display:flex;gap:6px}.filters button,.quiet{background:#edf1f6;color:#34445d}"
            ".filters button[aria-pressed=true]{background:#243a5b;color:white}#count,footer span,.empty{color:#748096;font-size:13px}"
            ".tasks{list-style:none;padding:0;margin:12px 0}.task{display:flex;align-items:center;gap:12px;"
            "padding:13px 2px;border-bottom:1px solid #edf0f4}.task label{flex:1;margin:0;font-weight:500;overflow-wrap:anywhere}"
            ".task.done label{text-decoration:line-through;color:#8792a3}.task input{flex:0 0 18px;width:18px;height:18px}"
            ".delete{background:transparent;color:#8a4350;padding:7px}.empty{text-align:center;padding:25px}"
            ".status{min-height:1.4em;color:#52627b;font-size:13px}footer{border-top:1px solid #edf0f4;padding-top:16px}"
            "@media(max-width:480px){form{flex-direction:column}.toolbar{align-items:flex-start;flex-direction:column}}"
        )},
        {"path": "app.js", "content": (
            "const STORAGE_KEY='studio-boss-taskboard-v1';\n"
            "const form=document.querySelector('#taskForm');\n"
            "const input=document.querySelector('#taskInput');\n"
            "const list=document.querySelector('#taskList');\n"
            "const count=document.querySelector('#count');\n"
            "const empty=document.querySelector('#empty');\n"
            "const status=document.querySelector('#status');\n"
            "let filter='all';\n"
            "let tasks=loadTasks();\n"
            "function loadTasks(){try{const value=JSON.parse(localStorage.getItem(STORAGE_KEY)||'[]');"
            "return Array.isArray(value)?value.filter(t=>t&&typeof t.id==='string'&&typeof t.title==='string'&&typeof t.done==='boolean'):[];"
            "}catch{return [];}}\n"
            "function save(){try{localStorage.setItem(STORAGE_KEY,JSON.stringify(tasks));return true;}"
            "catch{status.textContent='Could not save tasks. Check this browser storage setting.';return false;}}\n"
            "function render(){list.replaceChildren();const visible=tasks.filter(t=>filter==='all'||(filter==='done'?t.done:!t.done));"
            "for(const task of visible){const row=document.createElement('li');row.className='task'+(task.done?' done':'');"
            "const checkbox=document.createElement('input');checkbox.type='checkbox';checkbox.checked=task.done;"
            "checkbox.setAttribute('aria-label','Mark '+task.title+' complete');"
            "checkbox.addEventListener('change',()=>{task.done=checkbox.checked;save();render();});"
            "const label=document.createElement('label');label.textContent=task.title;"
            "const remove=document.createElement('button');remove.type='button';remove.className='delete';remove.textContent='Delete';"
            "remove.setAttribute('aria-label','Delete '+task.title);remove.addEventListener('click',()=>{tasks=tasks.filter(t=>t.id!==task.id);save();render();status.textContent='Task deleted.';});"
            "row.append(checkbox,label,remove);list.append(row);}"
            "const remaining=tasks.filter(t=>!t.done).length;count.textContent=remaining+' remaining · '+tasks.length+' total';"
            "empty.hidden=visible.length>0;empty.textContent=tasks.length?'No tasks in this filter.':'No tasks yet. Add one above.';"
            "document.querySelector('#clearDone').disabled=!tasks.some(t=>t.done);}"
            "form.addEventListener('submit',event=>{event.preventDefault();const title=input.value.trim();if(!title)return;"
            "tasks.unshift({id:crypto.randomUUID?crypto.randomUUID():String(Date.now())+Math.random(),title,done:false});"
            "save();input.value='';render();status.textContent='Task added.';input.focus();});"
            "document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{"
            "filter=button.dataset.filter;document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));render();}));"
            "document.querySelector('#clearDone').addEventListener('click',()=>{tasks=tasks.filter(t=>!t.done);save();render();status.textContent='Completed tasks cleared.';});"
            "render();\n"
        )},
        {"path": "README.md", "content": (
            "# Taskboard\n\nA dependency-free task tracker generated locally by Studio Boss.\n\n"
            "## Run\n\nOpen index.html in a modern browser. Add tasks, mark them complete, filter the list, "
            "delete individual tasks or clear completed tasks. Data is stored in this browser's local storage "
            "and is not uploaded to a server.\n\n## Limitations\n\nTasks are local to this browser and are not synchronised across devices. "
            "Clearing browser storage removes them. This app was generated from a bounded offline template; "
            "review and adapt it before production use.\n"
        )},
    ]


def make_landing_page(instruction: str) -> list[dict[str, str]] | None:
    """Generate a transparent, editable static landing-page starter for explicit briefs."""
    if not re.search(
        r"\b(landing page|business website|marketing website|portfolio website|website for (?:my|a|an)\b)",
        instruction, re.I
    ):
        return None
    brief = html_escape(instruction[:2000])
    return [
        {"path": "index.html", "content": (
            "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            "<meta name=\"description\" content=\"An editable business landing page starter\">"
            "<title>Your business | Welcome</title><link rel=\"stylesheet\" href=\"styles.css\">"
            "</head><body><header class=\"site-header\"><a class=\"brand\" href=\"#top\">YOUR BRAND</a>"
            "<nav aria-label=\"Main navigation\"><a href=\"#offer\">What we do</a>"
            "<a href=\"#approach\">Our approach</a><a href=\"#contact\">Contact</a></nav></header>"
            "<main id=\"top\"><section class=\"hero\"><p class=\"eyebrow\">A PLACEHOLDER FOR YOUR PROMISE</p>"
            "<h1>Make your next move with confidence.</h1>"
            "<p class=\"lead\">A clear, concise introduction to your product or service. Replace this text with the real value you provide.</p>"
            "<a class=\"button\" href=\"#contact\">Start a conversation</a></section>"
            "<section id=\"offer\" class=\"section\"><p class=\"eyebrow\">WHAT WE DO</p><h2>Make the value obvious.</h2>"
            "<div class=\"cards\"><article><h3>Your offer</h3><p>Describe the main product or service in plain language.</p></article>"
            "<article><h3>Why it matters</h3><p>Explain the customer problem you solve. Use specific, verifiable benefits.</p></article>"
            "<article><h3>What happens next</h3><p>Set out the first step so visitors know how to get started.</p></article></div></section>"
            "<section id=\"approach\" class=\"section approach\"><p class=\"eyebrow\">OUR APPROACH</p>"
            "<h2>Good work starts with clarity.</h2><p>Use this section to explain your process, experience and what customers can expect. Add only claims you can substantiate.</p></section>"
            "<section id=\"contact\" class=\"section contact\"><p class=\"eyebrow\">GET IN TOUCH</p>"
            "<h2>Tell us what you need.</h2><p>Replace this placeholder with your preferred contact method and business details.</p>"
            "<a class=\"button\" href=\"mailto:hello@example.com\">Email us</a>"
            "<p class=\"placeholder\">Placeholder address: hello@example.com — replace before publishing.</p></section>"
            "</main><footer>© YOUR BRAND · Replace with your business name and details.</footer>"
            "<!-- Original brief: " + brief + " -->\n</body></html>\n"
        )},
        {"path": "styles.css", "content": (
            ":root{font-family:Inter,system-ui,sans-serif;color:#172235;background:#f5f7fa;"
            "--ink:#172235;--muted:#64748b;--accent:#d97736;--panel:#fff}"
            "*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0}"
            ".site-header{max-width:1120px;margin:auto;padding:22px 28px;display:flex;justify-content:space-between;align-items:center;gap:20px}"
            ".brand{font-weight:850;letter-spacing:.08em;color:var(--ink);text-decoration:none}"
            "nav{display:flex;gap:24px;flex-wrap:wrap}nav a{color:var(--ink);text-decoration:none;font-size:14px}"
            "a:focus-visible{outline:3px solid var(--accent);outline-offset:4px}"
            ".hero{max-width:1120px;margin:44px auto 28px;padding:clamp(34px,8vw,100px) 28px;background:#e8edf4;border-radius:24px}"
            ".eyebrow{font-size:11px;font-weight:800;letter-spacing:.16em;color:var(--accent)}"
            "h1{font-size:clamp(42px,7vw,76px);line-height:1.02;letter-spacing:-.055em;max-width:780px;margin:18px 0}"
            "h2{font-size:clamp(30px,4vw,46px);letter-spacing:-.04em;margin:12px 0 24px}"
            ".lead{font-size:clamp(17px,2vw,21px);line-height:1.65;color:var(--muted);max-width:650px;margin-bottom:28px}"
            ".button{display:inline-block;background:var(--ink);color:white;padding:14px 20px;border-radius:8px;text-decoration:none;font-weight:700}"
            ".section{max-width:1120px;margin:0 auto;padding:70px 28px}.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}"
            ".cards article{background:var(--panel);padding:24px;border:1px solid #e2e8f0;border-radius:14px}"
            "h3{font-size:20px}.cards p,.approach>p:not(.eyebrow),.contact>p:not(.eyebrow){color:var(--muted);line-height:1.7}"
            ".approach{background:#e8edf4;border-radius:20px}.approach>p:not(.eyebrow){max-width:720px;font-size:18px}"
            ".contact{padding-bottom:90px}.placeholder{font-size:12px}footer{padding:26px;text-align:center;color:var(--muted);border-top:1px solid #e2e8f0}"
            "@media(max-width:700px){.site-header{align-items:flex-start;flex-direction:column}nav{gap:14px}.cards{grid-template-columns:1fr}.hero{margin:20px 12px 0}.section{padding:52px 22px}}"
        )},
        {"path": "README.md", "content": (
            "# Business landing page starter\n\n"
            "A dependency-free static website generated locally by Studio Boss.\n\n"
            "## Before publishing\n\n"
            "Replace YOUR BRAND, the generic section copy, the example email address and footer details. "
            "Add only accurate business claims, contact details and approved assets. Review the page on desktop "
            "and mobile, check every link, and configure your own domain and hosting.\n\n"
            "This is an editable starter template, not a finished branded website. No business facts were inferred "
            "from the brief and no external services are connected.\n"
        )},
    ]


def make_project_brief(instruction: str) -> list[dict[str, str]] | None:
    """Create an editable project brief from explicit brief/PRD requests, without inventing facts."""
    if not re.search(
        r"\b(project brief|product requirements document|requirements document|\bprd\b|project proposal|technical specification)\b",
        instruction, re.I
    ):
        return None
    brief = instruction.strip()[:12000]
    content = (
        "# Project brief\n\n"
        "> Draft generated locally by Studio Boss. This is a structured starting point, not validated requirements. "
        "Items not supplied in the original request are marked for confirmation.\n\n"
        "## 1. Original request\n\n"
        + brief + "\n\n"
        "## 2. Objective\n\n"
        "Describe the measurable outcome this project must achieve. **To confirm:** the primary objective and how success will be measured.\n\n"
        "## 3. Intended users\n\n"
        "Identify the primary users, their needs, accessibility requirements and operating context. **To confirm:** user groups and priority.\n\n"
        "## 4. Scope\n\n"
        "### Included\n\n"
        "- Translate the original request into specific, testable outcomes.\n"
        "- Define the smallest useful first release.\n\n"
        "### Excluded until approved\n\n"
        "- Features, integrations, platforms or commitments not explicitly requested.\n"
        "- Production deployment, ongoing support, and third-party costs.\n\n"
        "## 5. Functional requirements\n\n"
        "Convert each requested capability into a numbered requirement with a clear trigger, expected behaviour and observable result. **To confirm:** detailed feature list and priorities.\n\n"
        "## 6. Non-functional requirements\n\n"
        "Confirm performance, security, privacy, accessibility, reliability, compatibility and data-retention expectations before implementation. **To confirm:** measurable thresholds and applicable standards.\n\n"
        "## 7. Constraints and assumptions\n\n"
        "- Only facts explicitly present in the original request are treated as confirmed.\n"
        "- Budget, delivery date, platform, ownership and external dependencies are **not specified** unless stated in the request.\n"
        "- Any assumption must be approved before it becomes a delivery commitment.\n\n"
        "## 8. Acceptance criteria\n\n"
        "- Each requirement has a reproducible pass/fail test.\n"
        "- Critical user journeys are tested in the target environment.\n"
        "- Security, privacy and accessibility risks are reviewed at an appropriate level.\n"
        "- Outstanding defects and limitations are documented before release.\n\n"
        "## 9. Delivery stages\n\n"
        "1. Confirm users, scope, constraints and success measures.\n"
        "2. Produce and review a solution design.\n"
        "3. Implement the agreed minimum release.\n"
        "4. Run functional, security and acceptance checks appropriate to the product.\n"
        "5. Obtain approval and prepare the release handoff.\n\n"
        "## 10. Open decisions\n\n"
        "- Who is the decision-maker and final approver?\n"
        "- What is the target platform and operating environment?\n"
        "- What budget and deadline, if any, are approved?\n"
        "- What data is handled, and what privacy or retention rules apply?\n"
        "- Which integrations, services and recurring costs are permitted?\n\n"
        "## 11. Approval\n\n"
        "- Project owner: **To confirm**\n"
        "- Approved scope/version: **To confirm**\n"
        "- Approval date: **To confirm**\n"
    )
    return [
        {"path": "project-brief.md", "content": content},
        {"path": "README.md", "content": (
            "# Project brief\n\n"
            "This editable Markdown document was generated locally from the supplied request. "
            "It deliberately marks unknown information for confirmation rather than inventing project facts. "
            "Review, edit and approve the requirements before treating them as a delivery specification.\n"
        )},
    ]


# Ordered capability registry: every offline production path has a visible contract.
PRODUCTION_CAPABILITIES: tuple[dict[str, Any], ...] = (
    {
        "id": "task_tracker",
        "name": "Task tracker application",
        "category": "web_application",
        "description": "Browser-based task tracker with creation, completion, filtering, deletion and local persistence.",
        "trigger": "Explicit task tracker, task manager or to-do app request.",
        "outputs": ["index.html", "styles.css", "app.js", "README.md"],
        "validation": ["Static source checks", "Separate Chromium acceptance workflow"],
        "limitations": ["Browser-local storage only", "No accounts or cross-device sync", "Template content requires review"],
        "detector": lambda instruction: bool(re.search(
            r"\b(task tracker|task-tracker|task manager|to.do list|todo app|to-do app)\b",
            instruction, re.I
        )),
        "generator": make_web_starter,
    },
    {
        "id": "business_landing_page",
        "name": "Business landing page",
        "category": "web_application",
        "description": "Editable responsive static landing page starter with navigation, offer, approach and contact sections.",
        "trigger": "Explicit landing page, business website, marketing website or portfolio website request.",
        "outputs": ["index.html", "styles.css", "README.md"],
        "validation": ["Static source checks"],
        "limitations": ["Generic placeholder copy", "No verified business details or assets", "Not deployed or domain-connected"],
        "detector": lambda instruction: bool(re.search(
            r"\b(landing page|business website|marketing website|portfolio website|website for (?:my|a|an)\b)",
            instruction, re.I
        )),
        "generator": make_landing_page,
    },
    {
        "id": "project_brief",
        "name": "Project brief / requirements document",
        "category": "documentation",
        "description": "Editable Markdown brief with scope, requirements, acceptance criteria, delivery stages and open decisions.",
        "trigger": "Explicit project brief, PRD, project proposal or technical specification request.",
        "outputs": ["project-brief.md", "README.md"],
        "validation": ["Required-section checks", "Unknown-fact disclosure checks"],
        "limitations": ["Draft only", "Stakeholder validation and project-specific fact checking remain outstanding"],
        "detector": lambda instruction: bool(re.search(
            r"\b(project brief|product requirements document|requirements document|prd|project proposal|technical specification)\b",
            instruction, re.I
        )),
        "generator": make_project_brief,
    },
)


def capability_catalog() -> list[dict[str, Any]]:
    """Expose capability contracts without executable detector/generator objects."""
    return [
        {key: value for key, value in capability.items()
         if key not in {"detector", "generator"}}
        for capability in PRODUCTION_CAPABILITIES
    ]


def resolve_capability(instruction: str) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    """Select the first matching registered capability and run its bounded generator."""
    for capability in PRODUCTION_CAPABILITIES:
        if capability["detector"](instruction):
            files = capability["generator"](instruction)
            if files:
                return capability, files
    return None, []


def make_project_files(instruction: str) -> tuple[list[dict[str, str]], str | None]:
    capability, files = resolve_capability(instruction)
    return files, capability["id"] if capability else None


def qa_generated_project(files: list[dict[str, str]]) -> dict[str, Any]:
    """Run bounded static checks; never imply a browser/runtime test occurred."""
    checks = []
    def check(name: str, passed: bool, detail: str):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # Validate the bundle before mapping paths to content. A dict comprehension
    # silently overwrites duplicate paths, which can hide malformed generator output.
    allowed_paths = {"index.html", "styles.css", "app.js", "README.md", "project-brief.md"}
    structure_errors = []
    by_path = {}
    if not isinstance(files, list) or not files:
        structure_errors.append("The artifact bundle is empty or is not a file list.")
    else:
        for index, item in enumerate(files, 1):
            if not isinstance(item, dict):
                structure_errors.append(f"File entry {index} is not an object.")
                continue
            path, content = item.get("path"), item.get("content")
            if not isinstance(path, str) or not path:
                structure_errors.append(f"File entry {index} has no valid path.")
                continue
            if path not in allowed_paths:
                structure_errors.append(f"Unsupported artifact path: {path[:120]}.")
                continue
            if path in by_path:
                structure_errors.append(f"Duplicate artifact path: {path}.")
                continue
            if not isinstance(content, str):
                structure_errors.append(f"Artifact {path} has non-text content.")
                continue
            by_path[path] = content
    if structure_errors:
        check(
            "artifact_bundle_structure", False,
            "Artifact QA stopped before content checks: " + " ".join(structure_errors[:8]),
        )
        return {
            "status": "needs_review",
            "scope": "static_source_checks_only",
            "checks": checks,
            "not_tested": [
                "Content checks were not run because the artifact bundle structure is invalid.",
                "No browser, runtime, accessibility or security test was run.",
            ],
        }
    check("artifact_bundle_structure", True, "Artifact paths are supported, unique and contain text.")
    if "project-brief.md" in by_path:
        brief = by_path["project-brief.md"]
        check("expected_files", set(by_path) == {"project-brief.md", "README.md"},
              "The expected Markdown project-brief bundle is present.")
        check("required_sections", all(section in brief for section in (
            "## 1. Original request", "## 2. Objective", "## 3. Intended users",
            "## 4. Scope", "## 5. Functional requirements",
            "## 6. Non-functional requirements", "## 7. Constraints and assumptions",
            "## 8. Acceptance criteria", "## 9. Delivery stages",
            "## 10. Open decisions", "## 11. Approval"
        )), "The brief contains all required planning and approval sections.")
        check("unknowns_not_invented", "To confirm" in brief and "not specified" in brief,
              "Unspecified facts are explicitly marked for confirmation.")
        original_section = brief.split("## 1. Original request", 1)[-1].split("## 2. Objective", 1)[0]
        check("original_request_preserved", bool(original_section.strip()),
              "The original request section contains the supplied brief.")
        return {
            "status": "passed" if all(item["passed"] for item in checks) else "needs_review",
            "scope": "static_source_checks_only",
            "checks": checks,
            "not_tested": [
                "No stakeholder validation or requirements workshop was performed.",
                "No legal, security, privacy or regulatory review was performed.",
                "No project-specific facts beyond the supplied request were independently verified.",
            ],
        }
    if "app.js" not in by_path:
        html = by_path.get("index.html", "")
        css = by_path.get("styles.css", "")
        check("expected_files", set(by_path) == {"index.html", "styles.css", "README.md"},
              "The expected three-file static landing-page bundle is present.")
        check("html_document", html.startswith("<!doctype html>") and 'lang="en"' in html,
              "HTML document declaration and language are present.")
        check("navigation_and_sections", all(token in html for token in (
            'aria-label="Main navigation"', 'href="#offer"', 'id="offer"',
            'id="approach"', 'id="contact"'
        )), "Navigation links point to the included content sections.")
        check("contact_placeholder_disclosed", "hello@example.com" in html and "Placeholder" in html,
              "The example contact address is explicitly labelled as a placeholder.")
        check("responsive_styles", "@media" in css and "focus-visible" in css,
              "Responsive layout and keyboard-focus styling are present.")
        return {
            "status": "passed" if all(item["passed"] for item in checks) else "needs_review",
            "scope": "static_source_checks_only",
            "checks": checks,
            "not_tested": [
                "No real browser was launched by the server.",
                "No business details, brand assets, contact destination or legal copy were verified.",
                "No accessibility automation, cross-browser test or security penetration test was run.",
            ],
        }
    check("expected_files", set(by_path) == {"index.html", "styles.css", "app.js", "README.md"},
          "The expected four-file task-tracker bundle is present.")
    html = by_path.get("index.html", "")
    js = by_path.get("app.js", "")
    css = by_path.get("styles.css", "")
    check("html_document", html.startswith("<!doctype html>") and 'lang="en"' in html,
          "HTML document declaration and language are present.")
    check("asset_links", 'href="styles.css"' in html and 'src="app.js"' in html,
          "HTML references the bundled stylesheet and script.")
    check("task_crud_and_filters", all(token in js for token in (
        "addEventListener", "tasks.unshift", "tasks.filter", "task.done", "remove"
    )), "Generated JavaScript contains add, complete, delete and filter handlers.")
    check("local_persistence", "localStorage" in js and "STORAGE_KEY" in js,
          "Task state is stored in browser local storage.")
    check("safe_user_text_rendering", "textContent=task.title" in js and "innerHTML" not in js,
          "Task titles are inserted as text; dynamic HTML insertion is not used.")
    check("responsive_styles", "@media" in css and "focus-visible" in css,
          "Responsive and keyboard-focus styling is present.")
    passed = all(item["passed"] for item in checks)
    return {
        "status": "passed" if passed else "needs_review",
        "scope": "static_source_checks_only",
        "checks": checks,
        "not_tested": [
            "No real browser was launched by the server.",
            "No cross-browser, accessibility automation, persistence recovery or user acceptance test was run.",
            "No security penetration test was performed.",
        ],
    }




SPECIALIST_ROLE_CONTRACTS: dict[str, dict[str, Any]] = {
    "producer": {
        "id": "producer",
        "purpose": "Turn the approved brief into a coherent, bounded production outcome.",
        "responsibilities": [
            "Preserve the user's requested outcome and distinguish facts from assumptions.",
            "Define scope, exclusions, dependencies, risks and measurable success criteria.",
            "Keep the workflow deliverable-focused and avoid unapproved costs or commitments.",
        ],
        "handoff_requirements": [
            "Scope and assumptions",
            "Dependencies and risks",
            "Definition of done",
        ],
    },
    "implementation-specialist": {
        "id": "implementation-specialist",
        "purpose": "Specify or create the implementation assigned by the approved plan.",
        "responsibilities": [
            "Produce concrete, ordered implementation steps and identify required inputs.",
            "Respect platform, compatibility, security and maintainability constraints.",
            "Identify files, assets, integrations and tools required; never claim an action that did not run.",
        ],
        "handoff_requirements": [
            "Implementation approach",
            "Expected files or assets",
            "Reproducible verification steps",
        ],
    },
    "quality-and-release": {
        "id": "quality-and-release",
        "purpose": "Independently challenge the proposed output and define release evidence.",
        "responsibilities": [
            "Check every acceptance criterion against observable evidence.",
            "Identify negative cases, regressions, security and accessibility risks.",
            "Separate passed checks, failed checks, untested areas and human sign-off.",
        ],
        "handoff_requirements": [
            "Pass/fail acceptance matrix",
            "Risk and regression checks",
            "Release blockers and sign-off requirements",
        ],
    },
    "general": {
        "id": "general",
        "purpose": "Complete the assigned specialist task within its approved scope.",
        "responsibilities": [
            "State inputs, assumptions, dependencies and expected outputs.",
            "Give concrete steps and testable acceptance evidence.",
            "Report blockers and untested work honestly.",
        ],
        "handoff_requirements": [
            "Work product or actionable handoff",
            "Acceptance evidence",
            "Open risks and blockers",
        ],
    },
}


def specialist_contract(role: str) -> dict[str, Any]:
    normalized = re.sub(r"[^a-z0-9]+", "-", role.strip().lower()).strip("-")
    aliases = {
        "production": "producer",
        "project-manager": "producer",
        "project-management": "producer",
        "developer": "implementation-specialist",
        "builder": "implementation-specialist",
        "engineering": "implementation-specialist",
        "implementation": "implementation-specialist",
        "qa": "quality-and-release",
        "quality-assurance": "quality-and-release",
        "tester": "quality-and-release",
        "release": "quality-and-release",
    }
    key = aliases.get(normalized, normalized)
    return SPECIALIST_ROLE_CONTRACTS.get(key, SPECIALIST_ROLE_CONTRACTS["general"])


def execute_local_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Produce handoff documents locally, with no network or model usage."""
    results = []
    layers = workflow_layers(plan)
    for layer in layers:
      for item in layer:
        contract = specialist_contract(item["role"])
        steps = [
            "Confirm the brief and resolve assumptions before implementation.",
            *contract["responsibilities"],
            "Check each acceptance criterion and attach evidence.",
            "Record blockers rather than silently treating incomplete work as done.",
        ]
        document = [
            f"WORK PACKAGE: {item.get('name', 'Deliverable')}",
            f"SPECIALIST CONTRACT: {contract['id']}",
            f"PURPOSE: {contract['purpose']}",
            f"WORK PACKAGE ID: {item['id']}",
            f"SPECIALIST ROLE: {item['role']}",
            f"DISCIPLINE: {item.get('discipline', 'General')}",
            f"DEPENDENCIES: {', '.join(item['depends_on']) or 'None'}", "",
            "TASK", str(item.get("task", "")), "",
            "EXECUTION CHECKLIST",
            *[f"{index}. {step}" for index, step in enumerate(steps, 1)], "",
            "ACCEPTANCE CRITERIA",
            *[f"- [ ] {criterion}" for criterion in item.get("acceptance_criteria", [])], "",
            "HANDOFF",
            "Locally generated planning document. No external AI, code execution, or production tool was used.",
        ]
        results.append({
            "deliverable": item.get("name", "Untitled"),
            "work_package_id": item["id"],
            "specialist_role": item["role"],
            "specialist_contract": contract["id"],
            "handoff_requirements": contract["handoff_requirements"],
            "depends_on": item["depends_on"],
            "discipline": item.get("discipline", "general"),
            "status": "prepared",
            "work_package": "\n".join(document),
            "generated_by": "local_template",
        })
    project_files, project_kind = make_project_files(str(plan.get("original_brief", "")))
    qa_report = qa_generated_project(project_files) if project_files else None
    if project_files:
        if project_kind == "project_brief":
            project_name = "Editable project brief"
            project_description = "Generated a structured Markdown project brief with scope, requirements, acceptance criteria, delivery stages and open decisions."
            project_summary = "Generated an editable project brief"
        elif project_kind == "task_tracker":
            project_name = "Taskboard browser application"
            project_description = "Generated a dependency-free task tracker with add, complete, delete, filtering and browser-local persistence."
            project_summary = "Generated a working task-tracker application"
        else:
            project_name = "Business landing page starter"
            project_description = "Generated an editable, responsive static landing page with navigation, offer, approach and contact sections."
            project_summary = "Generated an editable business landing-page starter"
        results.append({
            "deliverable": project_name,
            "discipline": "development",
            "status": "generated",
            "generated_by": "local_template",
            "work_package": project_description,
        })
        execution_summary = (
            project_summary + " and ran "
            + str(len(qa_report["checks"])) + " static source checks. "
            "Review placeholders and complete browser/user-acceptance checks before publishing."
        )
    else:
        execution_summary = (
            "Prepared planning handoffs only. No finished application, document or media "
            "deliverable was generated for this brief in offline mode."
        )
    return {
        "deliverables": results, "project_files": project_files or [],
        "qa_report": qa_report, "execution_summary": execution_summary,
        "workflow": {
            "layers": [[item["id"] for item in layer] for layer in layers],
            "dependency_edges": [
                {"from": dependency, "to": item["id"]}
                for item in plan["deliverables"] for dependency in item["depends_on"]
            ],
            "execution_order": [item["id"] for layer in layers for item in layer],
        },
        "execution_mode": "offline_local_templates",
        "parallel_limit": 1, "failed_count": 0,
        "note": "No external AI or production tools were used. Explicit task-tracker, business landing-page and project-brief requests receive bounded local templates; other briefs receive planning handoffs only.",
    }


async def make_plan(instruction: str) -> dict[str, Any]:
    if not billing_enabled():
        return make_local_plan(instruction)
    system = (
        "You are the production director for a multi-discipline AI studio. "
        "Convert the user's natural-language request into a practical, testable "
        "production plan. Return ONLY valid JSON with keys: summary (string), "
        "deliverables (array of {id, role, name, discipline, task, acceptance_criteria, depends_on}), "
        "dependencies (array of strings), risks (array of strings), "
        "needs_user_approval (boolean). Give every deliverable a unique short id and a distinct "
        "specialist role. Use depends_on to reference prerequisite deliverable ids. "
        "Keep tasks small and explicit. Do not claim external tools ran. Never expose secrets. "
        "If unclear, state assumptions in risks."
    )
    raw = await provider.ask(system, instruction)
    try:
        plan = json.loads(raw)
        if not isinstance(plan, dict):
            raise ValueError("Plan must be a JSON object")
        summary = plan.get("summary")
        if not isinstance(summary, str) or not summary.strip() or len(summary) > 2000:
            raise ValueError("Plan summary must be a non-empty string of at most 2000 characters")
        deliverables = plan.get("deliverables")
        if not isinstance(deliverables, list) or not 1 <= len(deliverables) <= 8:
            raise ValueError("Plan must contain between 1 and 8 deliverables")
        for index, item in enumerate(deliverables):
            if not isinstance(item, dict):
                raise ValueError("Every deliverable must be an object")
            for field in ("name", "discipline", "task"):
                value = item.get(field)
                if not isinstance(value, str) or not value.strip() or len(value) > 2000:
                    raise ValueError(f"Deliverable {index + 1} has an invalid {field}")
            criteria = item.get("acceptance_criteria")
            if not isinstance(criteria, list) or not 1 <= len(criteria) <= 12:
                raise ValueError(f"Deliverable {index + 1} must have 1 to 12 acceptance criteria")
            if any(not isinstance(value, str) or not value.strip() or len(value) > 1000 for value in criteria):
                raise ValueError(f"Deliverable {index + 1} has invalid acceptance criteria")
        for field in ("dependencies", "risks"):
            values = plan.get(field)
            if not isinstance(values, list) or len(values) > 20:
                raise ValueError(f"Plan {field} must be an array of at most 20 strings")
            if any(not isinstance(value, str) or len(value) > 1000 for value in values):
                raise ValueError(f"Plan {field} contains an invalid entry")
        if not isinstance(plan.get("needs_user_approval"), bool):
            raise ValueError("Plan needs_user_approval must be a boolean")
        workflow_layers(plan)
        return plan
    except (json.JSONDecodeError, ValueError):
        raise RuntimeError("Boss returned an invalid plan format. Please retry.") from None


async def execute_plan(plan: dict[str, Any]) -> dict[str, Any]:
    layers = workflow_layers(plan)
    if not billing_enabled():
        return execute_local_plan(plan)
    semaphore = asyncio.Semaphore(3)
    outcomes_by_id = {}

    async def run_specialist(item):
        async with semaphore:
            role = item["role"]
            discipline = item.get("discipline", "general")
            contract = specialist_contract(role)
            system = (
                f"You are the {role} specialist in a supervised AI production studio. "
                f"Your specialist contract is {contract['id']}: {contract['purpose']} "
                f"Your discipline is {discipline}. Responsibilities: "
                f"{json.dumps(contract['responsibilities'], ensure_ascii=False)}. "
                f"Required handoff sections: {json.dumps(contract['handoff_requirements'], ensure_ascii=False)}. "
                "Produce only the assigned work package. Respect prerequisite outputs. "
                "Include concrete steps, expected files/assets, validation evidence, assumptions "
                "and handoff notes. Do not claim to have created files or run tools. Do not execute code."
            )
            brief = {
                **item,
                "completed_prerequisites": [
                    outcomes_by_id[dependency]
                    for dependency in item["depends_on"]
                ],
            }
            content = await provider.ask(system, json.dumps(brief, ensure_ascii=False))
            return {
                "work_package_id": item["id"],
                "specialist_role": role,
                "specialist_contract": contract["id"],
                "handoff_requirements": contract["handoff_requirements"],
                "depends_on": item["depends_on"],
                "deliverable": item.get("name", "Untitled"),
                "discipline": discipline,
                "work_package": content,
                "status": "completed",
            }

    results = []
    for layer in layers:
        runnable, blocked = [], []
        for item in layer:
            failed_dependencies = [
                dependency for dependency in item["depends_on"]
                if outcomes_by_id.get(dependency, {}).get("status") != "completed"
            ]
            if failed_dependencies:
                blocked.append((item, failed_dependencies))
            else:
                runnable.append(item)
        for item, failed_dependencies in blocked:
            outcome = {
                "work_package_id": item["id"],
                "specialist_role": item["role"],
                "depends_on": item["depends_on"],
                "deliverable": item.get("name", "Untitled"),
                "discipline": item.get("discipline", "general"),
                "status": "blocked",
                "blocked_by": failed_dependencies,
            }
            outcomes_by_id[item["id"]] = outcome
            results.append(outcome)
        completed = await asyncio.gather(
            *(run_specialist(item) for item in runnable),
            return_exceptions=True,
        )
        for item, outcome in zip(runnable, completed):
            if isinstance(outcome, Exception):
                result = {
                    "work_package_id": item["id"],
                    "specialist_role": item["role"],
                    "depends_on": item["depends_on"],
                    "deliverable": item.get("name", "Untitled"),
                    "discipline": item.get("discipline", "general"),
                    "status": "failed",
                    "error": safe_error(outcome),
                }
            else:
                result = outcome
            outcomes_by_id[item["id"]] = result
            results.append(result)
    failed_count = sum(item["status"] == "failed" for item in results)
    blocked_count = sum(item["status"] == "blocked" for item in results)
    return {
        "deliverables": results,
        "workflow": {
            "layers": [[item["id"] for item in layer] for layer in layers],
            "dependency_edges": [
                {"from": dependency, "to": item["id"]}
                for item in plan["deliverables"] for dependency in item["depends_on"]
            ],
            "execution_order": [item["id"] for layer in layers for item in layer],
        },
        "execution_mode": "dependency_aware_supervised_specialists",
        "parallel_limit": 3,
        "failed_count": failed_count,
        "blocked_count": blocked_count,
        "note": (
            "Specialists run in dependency-ordered layers; independent tasks may run "
            "concurrently. Failed prerequisites block downstream work. External production "
            "tools and autonomous code execution remain gated until connected."
        ),
    }


def claim_next_job():
    """Atomically claim one approved job; return its ID and parsed plan."""
    with connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT id, plan FROM jobs WHERE status='approved' AND approved=1 "
            "ORDER BY created_at, id LIMIT 1"
        ).fetchone()
        if not row:
            connection.commit()
            return None
        changed = connection.execute(
            "UPDATE jobs SET status='running',updated_at=? "
            "WHERE id=? AND status='approved' AND approved=1",
            (now(), row["id"]),
        ).rowcount
        connection.commit()
        if changed != 1:
            return None
        return row["id"], safe_json(row["plan"])


def process_claimed_job(job_id: str, plan: dict[str, Any] | None) -> None:
    """Execute one claimed job and persist its outcome without hiding DB failures."""
    import logging

    logger = logging.getLogger("studio_boss.worker")
    try:
        plan = validate_stored_plan(plan)
        result = asyncio.run(execute_plan(plan))
    except Exception as exc:
        try:
            with connect() as connection:
                connection.execute(
                    "UPDATE jobs SET status='failed',error=?,updated_at=? "
                    "WHERE id=? AND status='running'",
                    (safe_error(exc)[:500], now(), job_id),
                )
        except Exception:
            logger.exception("Could not persist failed state for job %s", job_id)
        return

    failed_count = result.get("failed_count", 0) if isinstance(result, dict) else 0
    final_status = "completed_with_errors" if failed_count else "completed"
    try:
        with connect() as connection:
            changed = connection.execute(
                "UPDATE jobs SET status=?,result=?,error=NULL,updated_at=? "
                "WHERE id=? AND status='running'",
                (final_status, json.dumps(result), now(), job_id),
            ).rowcount
            if changed != 1:
                logger.error("Job %s was not in running state when saving its result", job_id)
    except Exception:
        # Do not report success when the result could not be committed. Leave the
        # job running so startup recovery marks it failed rather than re-running it.
        logger.exception("Could not persist result for job %s", job_id)


def worker_loop():
    while not STOP.is_set():
        try:
            claimed = claim_next_job()
            if claimed:
                process_claimed_job(*claimed)
            else:
                STOP.wait(POLL_SECONDS)
        except Exception:
            # Keep the worker alive, but make infrastructure/DB failures observable.
            import logging
            logging.getLogger("studio_boss.worker").exception(
                "Worker loop iteration failed"
            )
            STOP.wait(POLL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global worker_thread
    init_db()
    recover_interrupted_jobs()
    STOP.clear()
    worker_thread = threading.Thread(target=worker_loop, daemon=True)
    worker_thread.start()
    yield
    STOP.set()
    if worker_thread:
        worker_thread.join(timeout=3)


app = FastAPI(title="Studio Boss", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    # A fresh nonce allows only this response's dashboard script to execute.
    csp_nonce = secrets.token_urlsafe(18)
    request.state.csp_nonce = csp_nonce
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )
    response.headers["Cache-Control"] = "no-store"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = (
            f"default-src 'none'; script-src 'nonce-{csp_nonce}'; "
            "style-src 'unsafe-inline'; connect-src 'self'; "
            "img-src 'self' data:; base-uri 'none'; "
            "frame-ancestors 'none'; form-action 'none'"
        )
    return response


def safe_error(exc: Exception) -> str:
    if type(exc).__name__ in {"InvalidHeader", "LocalProtocolError"}:
        return "Provider API key contains invalid characters. Re-enter it in the hosting dashboard."
    detail = str(exc)
    for secret in (provider.openai_key, provider.anthropic_key, API_TOKEN):
        if secret:
            detail = detail.replace(secret, "[REDACTED]")
    return detail[:500] or "An unexpected provider error occurred."


def authorize(x_studio_token: str | None):
    if not API_TOKEN:
        raise HTTPException(503, "Studio access token is not configured.")
    if not x_studio_token or not secrets.compare_digest(x_studio_token, API_TOKEN):
        raise HTTPException(401, "Invalid studio token")


@app.get("/capabilities")
def get_capabilities(x_studio_token: str | None = Header(default=None)):
    authorize(x_studio_token)
    return {
        "mode": "offline_local_templates",
        "billing_enabled": billing_enabled(),
        "capabilities": capability_catalog(),
        "unsupported_request_policy": (
            "If no registered capability matches, Studio Boss prepares planning handoffs only "
            "and does not claim to have generated a finished deliverable."
        ),
    }


@app.get("/health")
def health():
    try:
        with connect() as connection:
            connection.execute("SELECT 1").fetchone()
    except (sqlite3.Error, OSError):
        # Filesystem-level failures (missing/unwritable data directory, disk
        # errors) are database availability failures too, not unhandled 500s.
        raise HTTPException(503, "Studio database is unavailable.") from None
    if worker_thread is None or not worker_thread.is_alive():
        raise HTTPException(503, "Studio background worker is unavailable.")
    return {"ok": True, "service": "studio-boss", "version": "0.1.0"}


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    page = """<!doctype html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Studio Boss</title><style>
:root{
 color-scheme:dark;
 --bg:#0b0e13;--surface:#131923;--surface-raised:#192231;--surface-soft:#101720;
 --border:#283447;--border-strong:#39485e;--text:#f2f5fa;--muted:#a1adbd;
 --accent:#f29a45;--accent-strong:#ffb366;--good:#54c69a;--warn:#e7bd70;
 --radius:16px;--shadow:0 18px 50px rgba(0,0,0,.24)
}
*{box-sizing:border-box}
html{min-height:100%;background:var(--bg);scroll-behavior:smooth}
body{
 position:relative;isolation:isolate;min-height:100vh;max-width:1040px;
 margin:0 auto;padding:58px 28px 80px;color:var(--text);
 background:transparent;font:15px/1.6 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
 letter-spacing:.005em
}
body:before{
 content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;
 background:radial-gradient(ellipse at 12% 0%,rgba(242,154,69,.10),transparent 34%),
 radial-gradient(ellipse at 100% 18%,rgba(78,111,157,.10),transparent 32%),
 linear-gradient(180deg,#0d1118 0%,#0b0e13 55%,#0e131b 100%)
}
h1,h2,h3{color:var(--text);line-height:1.2;letter-spacing:-.035em}
h1{font-size:clamp(2.2rem,5vw,3.1rem);font-weight:750;margin:0 0 12px}
h1:before{content:"PRODUCTION WORKSPACE";display:block;margin-bottom:14px;color:var(--accent);font-size:11px;font-weight:800;letter-spacing:.19em}
h2{font-size:1.25rem;font-weight:700;margin:38px 0 14px}
h3{font-size:1rem;font-weight:700;margin:0 0 6px}
p{color:var(--muted);margin:9px 0 16px}
body>p:first-of-type{max-width:690px;font-size:1.02rem;line-height:1.75;margin:0 0 28px}
label{color:#dce4ee;font-size:.88rem;font-weight:650}
#token{
 display:block;margin-top:8px;width:min(100%,460px);min-height:46px;padding:11px 14px;
 background:var(--surface);color:var(--text);border:1px solid var(--border-strong);
 border-radius:11px;font:inherit;outline:none;transition:border-color .18s,box-shadow .18s
}
textarea,select{
 width:100%;background:var(--surface);color:var(--text);border:1px solid var(--border);
 border-radius:13px;padding:14px 16px;font:inherit;line-height:1.55;outline:none;
 transition:border-color .18s,box-shadow .18s,background .18s
}
textarea{min-height:156px;resize:vertical}
#instruction{margin-top:8px;background:linear-gradient(145deg,#151d29,#111822)}
#artifactEditor{min-height:360px;font:13px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace;tab-size:2}
input:focus,textarea:focus,select:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(242,154,69,.14)}
button{
 appearance:none;display:inline-flex;align-items:center;justify-content:center;gap:8px;
 min-height:42px;padding:10px 17px;margin:12px 8px 12px 0;border:1px solid transparent;
 border-radius:10px;background:var(--accent);color:#20160d;font:inherit;font-size:.9rem;line-height:1.2;
 font-weight:750;cursor:pointer;transition:transform .16s,background .16s,border-color .16s,box-shadow .16s
}
button:hover{background:var(--accent-strong);box-shadow:0 7px 22px rgba(242,154,69,.17);transform:translateY(-1px)}
button:active{transform:translateY(0)}
button:focus-visible{outline:3px solid rgba(242,154,69,.48);outline-offset:2px}
button:disabled{opacity:.55;cursor:wait;transform:none;box-shadow:none}
#jobs>.job,#capabilities.job,#workspace.job{
 background:linear-gradient(155deg,rgba(25,34,49,.96),rgba(18,25,36,.98));
 border:1px solid var(--border);border-radius:var(--radius);padding:22px 24px;
 margin:14px 0;box-shadow:var(--shadow)
}
#workspace{scroll-margin-top:24px}
#workspace[hidden]{display:none}
#jobs>.job{position:relative}
#jobs>.job>b{
 display:inline-flex;align-items:center;padding:5px 9px;border-radius:999px;
 background:rgba(242,154,69,.12);color:var(--accent-strong);
 font-size:.72rem;letter-spacing:.09em;font-weight:800
}
#jobs>.job>p:first-of-type{color:#e1e7ef;font-size:.98rem;line-height:1.65;margin:13px 0}
#jobs ul{padding-left:20px;color:#d7e0eb}
#jobs li{padding:5px 0}
#jobs details{
 margin:12px 0;padding:12px 14px;border:1px solid var(--border);
 border-radius:10px;background:rgba(7,11,17,.25)
}
summary{color:#e8edf4;font-weight:650;cursor:pointer}
summary:hover{color:var(--accent-strong)}
pre{
 white-space:pre-wrap;overflow-wrap:anywhere;max-width:100%;overflow-x:auto;
 color:#cbd5e1;font:12px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace
}
.muted{color:var(--muted);font-size:.88rem}
#message{min-height:28px;margin:10px 0 18px;padding:8px 12px;border-left:2px solid var(--accent);background:rgba(242,154,69,.055);border-radius:0 8px 8px 0}
#capabilities section{padding:15px 0;border-top:1px solid var(--border)}
#capabilities section:first-of-type{margin-top:10px}
#capabilities section p{margin:5px 0}
#artifactSelect{width:auto;min-width:min(100%,260px);margin:8px 0 12px}
#artifactPreview{max-height:260px;padding:15px;border:1px solid var(--border);border-radius:11px;background:#0c1119}
#revisionHistory{padding-top:10px;border-top:1px solid var(--border)}
a{color:var(--accent-strong)}
::selection{background:rgba(242,154,69,.28);color:white}
@media(max-width:640px){
 body{padding:34px 16px 56px}
 h1{font-size:2.25rem}
 h2{margin-top:30px}
 #jobs>.job,#capabilities.job,#workspace.job{padding:17px;border-radius:13px}
 button{min-height:44px}
 #artifactSelect{width:100%}
 #artifactEditor{min-height:280px}
}
@media(prefers-reduced-motion:reduce){
 *,*:before,*:after{scroll-behavior:auto!important;transition:none!important;animation:none!important}
}
</style></head><body><h1>Studio Boss</h1>
<label>Studio access token <input id="token" type="password" placeholder="Paste your Studio access token"
style="background:#1b222d;color:white;border:1px solid #394456;border-radius:8px;padding:10px;width:min(420px,90%)"
></label>
<p>One brief in. A structured production plan out. Review and approve before specialist work packages are generated.</p>
<textarea id="instruction" placeholder="Describe what you want to make, in your own words..."></textarea>
<br><button id="askBoss" type="button">Ask the Boss</button><div id="message" class="muted" role="status" aria-live="polite"></div>
<h2>Available production capabilities</h2><div id="capabilities" class="job"><p class="muted">Enter your access token to load the available production capabilities.</p></div>
<h2>Studio jobs</h2><div id="jobs"></div><section id="workspace" class="job" hidden><h2>Production workspace</h2><p id="workspaceMeta" class="muted"></p><label for="artifactSelect">Artifact</label> <select id="artifactSelect"></select><p class="muted">Preview is shown as text. Edit below and save a new version; saving does not run or publish code.</p><pre id="artifactPreview"></pre><label for="artifactEditor">Editable content</label><textarea id="artifactEditor" spellcheck="false"></textarea><button id="saveRevision" type="button">Save new revision</button><p id="revisionHistory" class="muted"></p></section><script nonce="__CSP_NONCE__">
const tokenInput=document.getElementById('token');
const instructionInput=document.getElementById('instruction');
const askButton=document.getElementById('askBoss');
const message=document.getElementById('message');
const jobs=document.getElementById('jobs');
tokenInput.value=sessionStorage.getItem('studioToken')||'';
tokenInput.addEventListener('input',()=>sessionStorage.setItem('studioToken',tokenInput.value.trim()));
// Load existing work as soon as the user finishes entering their access token.
tokenInput.addEventListener('change',load);
async function api(path,opts={}){
 const token=tokenInput.value.trim();
 if(!token) throw new Error('Paste your Studio access token into the box above first.');
 return fetch(path,{...opts,headers:{'Content-Type':'application/json','X-Studio-Token':token,...(opts.headers||{})}});
}
async function submitJob(){
 const instruction=instructionInput.value.trim();
 if(instruction.length<3){message.textContent='Write a brief for the Boss first.';instructionInput.focus();return;}
 askButton.disabled=true;askButton.textContent='Boss is thinking...';message.textContent='Sending your brief to the Boss...';
 try{
  const r=await api('/jobs',{method:'POST',body:JSON.stringify({instruction})});
  const j=await r.json().catch(()=>({detail:'The server returned an unreadable response.'}));
  if(!r.ok) throw new Error(j.detail||'Request failed ('+r.status+').');
  message.textContent=j.plan.planning_mode==='offline_rule_based'?'Offline plan created at no API cost. Review it below, then approve the local handoff documents.':'AI plan created. Review it below, then approve the work packages.';
  instructionInput.value='';await load();
 }catch(e){message.textContent='Boss request failed: '+(e.message||'Unknown error');}
 finally{askButton.disabled=false;askButton.textContent='Ask the Boss';}
}
async function approve(id,approved){
 try{
  const r=await api('/jobs/'+id+'/approval',{method:'POST',body:JSON.stringify({approved})});
  const j=await r.json().catch(()=>({detail:'Unreadable server response'}));
  if(!r.ok) throw new Error(j.detail||'Request failed ('+r.status+').');
  message.textContent=approved?'Approved. Studio Boss is preparing the work packages.':'Plan rejected.';
  await load();
 }catch(e){message.textContent='Approval failed: '+e.message;}
}
async function downloadPack(id){
 try{
  message.textContent='Preparing your production pack...';
  const r=await api('/jobs/'+id+'/artifacts.zip');
  if(!r.ok){const j=await r.json().catch(()=>({detail:'Download failed'}));throw new Error(j.detail||'Download failed ('+r.status+').');}
  const blob=await r.blob();const url=URL.createObjectURL(blob);const link=document.createElement('a');
  link.href=url;link.download='studio-boss-'+id.slice(0,8)+'.zip';document.body.appendChild(link);link.click();link.remove();URL.revokeObjectURL(url);
  message.textContent='Production pack downloaded.';
 }catch(e){message.textContent='Download failed: '+e.message;}
}
let activeWorkspace=null;
let activeArtifact=null;
function selectedArtifact(){return activeWorkspace&&activeWorkspace.files.find(file=>file.path===activeArtifact);}
function renderArtifact(){
 const file=selectedArtifact();
 if(!file)return;
 document.getElementById('artifactPreview').textContent=file.content;
 document.getElementById('artifactEditor').value=file.content;
 document.getElementById('workspaceMeta').textContent='Job '+activeWorkspace.job_id.slice(0,8)+' · '+activeWorkspace.files.length+' artifact(s) · QA '+(activeWorkspace.qa_report?activeWorkspace.qa_report.status:'not applicable');
 document.getElementById('revisionHistory').textContent='Current revision: '+file.revision+'. History: '+(file.history.length?file.history.map(item=>'v'+item.revision+' · '+item.created_at).join(' | '):'Original generated file only.');
}
async function openWorkspace(id){
 try{
  const r=await api('/jobs/'+id+'/workspace');const data=await r.json();
  if(!r.ok)throw new Error(data.detail||'Workspace unavailable');
  activeWorkspace=data;activeArtifact=data.files.length?data.files[0].path:null;
  const panel=document.getElementById('workspace');panel.hidden=false;
  document.getElementById('workspaceMeta').textContent=data.workspace_message||'';
  const select=document.getElementById('artifactSelect');
  select.innerHTML=data.files.map(file=>'<option value="'+esc(file.path)+'">'+esc(file.path)+'</option>').join('');
  select.value=activeArtifact||'';
  renderArtifact();panel.scrollIntoView({behavior:'smooth',block:'start'});
 }catch(e){message.textContent='Workspace failed to load: '+e.message;}
}
document.getElementById('artifactSelect').addEventListener('change',event=>{
 activeArtifact=event.target.value;renderArtifact();
});
document.getElementById('saveRevision').addEventListener('click',async()=>{
 const file=selectedArtifact();if(!file)return;
 const button=document.getElementById('saveRevision');button.disabled=true;
 try{
  const r=await api('/jobs/'+activeWorkspace.job_id+'/workspace/revisions',{
   method:'POST',body:JSON.stringify({
    path:file.path,content:document.getElementById('artifactEditor').value,
    expected_revision:file.revision
   })
  });
  const data=await r.json();if(!r.ok)throw new Error(data.detail||'Save failed');
  const refreshed=await api('/jobs/'+activeWorkspace.job_id+'/workspace');
  const workspace=await refreshed.json();if(!refreshed.ok)throw new Error(workspace.detail||'Reload failed');
  activeWorkspace=workspace;activeArtifact=file.path;renderArtifact();
  document.getElementById('artifactSelect').value=activeArtifact;
  message.textContent='Saved '+file.path+' as revision '+data.revision+'. QA has been rerun on the saved project.';
 }catch(e){message.textContent='Revision not saved: '+e.message;}
 finally{button.disabled=false;}
});
async function load(){
 try{
  const capabilityResponse=await api('/capabilities');
  if(capabilityResponse.ok){
   const capabilityData=await capabilityResponse.json();
   const capabilityPanel=document.getElementById('capabilities');
   capabilityPanel.textContent='';
   const mode=document.createElement('p');
   mode.className='muted';
   mode.textContent='Mode: '+capabilityData.mode+' · External AI billing '+(capabilityData.billing_enabled?'enabled':'disabled');
   capabilityPanel.append(mode);
   for(const capability of capabilityData.capabilities){
    const item=document.createElement('section');
    const heading=document.createElement('h3');
    heading.textContent=capability.name;
    const description=document.createElement('p');
    description.textContent=capability.description;
    const outputs=document.createElement('p');
    outputs.className='muted';
    outputs.textContent='Outputs: '+capability.outputs.join(', ');
    const limits=document.createElement('p');
    limits.className='muted';
    limits.textContent='Limitations: '+capability.limitations.join('; ');
    item.append(heading,description,outputs,limits);
    capabilityPanel.append(item);
   }
  }
  const r=await api('/jobs');
  if(!r.ok){jobs.textContent=r.status===401?'Token not recognised. Check the access token.':'Enter your access token to view jobs.';return;}
  const data=await r.json();
  jobs.innerHTML=data.map(j=>{
   const controls=j.status==='awaiting_approval'
    ? '<button type="button" data-approve="'+esc(j.id)+'">Approve work packages</button> <button type="button" data-reject="'+esc(j.id)+'">Reject</button>'
    : (j.result ? '<button type="button" data-workspace="'+esc(j.id)+'">Open production workspace</button> <button type="button" data-download="'+esc(j.id)+'">Download production pack (.zip)</button>' : '');
   const offline=j.result&&j.result.execution_mode==='offline_local_templates';
   const outputSummary=offline?'<p class="muted">'+esc(j.result.execution_summary||j.result.note||'Offline output prepared.')+'</p>':'';
   const outputList=j.result&&Array.isArray(j.result.deliverables)
    ? '<ul>'+j.result.deliverables.map(d=>'<li><b>'+esc(d.specialist_role||d.discipline||'Specialist')+'</b>: '+esc(d.deliverable||'Output')+' — '+esc(d.status||'unknown')+(d.depends_on&&d.depends_on.length?' <span class="muted">(after '+esc(d.depends_on.join(', '))+')</span>':'')+(d.blocked_by&&d.blocked_by.length?' <span class="muted">(blocked by '+esc(d.blocked_by.join(', '))+')</span>':'')+'</li>').join('')+'</ul>' : '';
   const graph=j.result&&j.result.workflow
    ? '<p class="muted">Workflow order: '+esc((j.result.workflow.layers||[]).map((layer,i)=>'Stage '+(i+1)+': '+layer.join(', ')).join(' → '))+'</p>' : '';
   const qa=j.result&&j.result.qa_report
    ? '<p class="muted">Static QA: '+esc(j.result.qa_report.status)+' ('+esc(String((j.result.qa_report.checks||[]).filter(c=>c.passed).length))+'/'+esc(String((j.result.qa_report.checks||[]).length))+' checks passed). Browser testing not included.</p>' : '';
   return '<div class="job"><b>'+esc(j.status.toUpperCase())+'</b> · '+esc(j.id.slice(0,8))+'<p>'+esc(j.prompt)+'</p>'+
    (j.plan?'<details><summary>Approved production plan</summary><pre>'+esc(JSON.stringify(j.plan,null,2))+'</pre></details>':'')+
    outputSummary+graph+outputList+qa+
    (j.result?'<details><summary>Technical result data</summary><pre>'+esc(JSON.stringify(j.result,null,2))+'</pre></details>':'')+
    (j.error?'<pre>'+esc(j.error)+'</pre>':'')+controls+'</div>';
  }).join('')||'<p class="muted">No jobs yet.</p>';
  jobs.querySelectorAll('[data-approve]').forEach(button=>button.addEventListener('click',()=>approve(button.dataset.approve,true)));
  jobs.querySelectorAll('[data-reject]').forEach(button=>button.addEventListener('click',()=>approve(button.dataset.reject,false)));
  jobs.querySelectorAll('[data-download]').forEach(button=>button.addEventListener('click',()=>downloadPack(button.dataset.download)));
  jobs.querySelectorAll('[data-workspace]').forEach(button=>button.addEventListener('click',()=>openWorkspace(button.dataset.workspace)));
 }catch(e){jobs.textContent='Dashboard connection error: '+e.message;}
}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
askButton.addEventListener('click',submitJob);
load();setInterval(load,5000);
</script></body></html>"""
    return HTMLResponse(page.replace("__CSP_NONCE__", request.state.csp_nonce))


@app.post("/jobs")
async def create_job(
    body: JobIn, x_studio_token: str | None = Header(default=None)
):
    authorize(x_studio_token)
    job_id, timestamp = str(uuid.uuid4()), now()
    try:
        plan = await make_plan(body.instruction)
    except Exception as exc:
        raise HTTPException(503, safe_error(exc)) from None
    with connect() as connection:
        connection.execute(
            "INSERT INTO jobs(id,prompt,status,plan,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?)",
            (
                job_id,
                body.instruction,
                "awaiting_approval",
                json.dumps(plan),
                timestamp,
                timestamp,
            ),
        )
    return {"id": job_id, "status": "awaiting_approval", "plan": plan, "planning_mode": plan.get("planning_mode", "provider_ai")}


@app.get("/jobs")
def list_jobs(x_studio_token: str | None = Header(default=None)):
    authorize(x_studio_token)
    with connect() as connection:
        rows = connection.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT 100"
        ).fetchall()
    return [
        {
            "id": row["id"],
            "prompt": row["prompt"],
            "status": row["status"],
            "plan": safe_json(row["plan"]),
            "result": safe_json(row["result"]),
            "error": row["error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


@app.post("/jobs/{job_id}/approval")
def approval(
    job_id: str,
    body: ApprovalIn,
    x_studio_token: str | None = Header(default=None),
):
    authorize(x_studio_token)
    status = "approved" if body.approved else "rejected"
    with connect() as connection:
        current = connection.execute(
            "SELECT status FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not current:
            raise HTTPException(404, "Job not found")
        if current["status"] != "awaiting_approval":
            raise HTTPException(409, "Job is not awaiting approval")
        changed = connection.execute(
            "UPDATE jobs SET status=?,approved=?,updated_at=? "
            "WHERE id=? AND status='awaiting_approval'",
            (status, int(body.approved), now(), job_id),
        ).rowcount
        if changed != 1:
            exists = connection.execute(
                "SELECT 1 FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if not exists:
                raise HTTPException(404, "Job not found")
            raise HTTPException(409, "Job is not awaiting approval")
    return {"id": job_id, "status": status}


def safe_filename(value: str, fallback: str) -> str:
    """Create a portable filename from untrusted deliverable names."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip(".-_")
    return (name[:70] or fallback)


@app.get("/jobs/{job_id}/artifacts.zip")
def download_artifacts(job_id: str, x_studio_token: str | None = Header(default=None)):
    """Build a downloadable production handoff pack from a completed job."""
    authorize(x_studio_token)
    with connect() as connection:
        row = connection.execute(
            "SELECT id,prompt,status,plan,result,error FROM jobs WHERE id=?",
            (job_id,),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Job not found")
    if row["status"] not in {"completed", "completed_with_errors"} or not row["result"]:
        raise HTTPException(409, "Production pack is available only after specialist work has finished.")

    plan = safe_json(row["plan"]) or {}
    result = safe_json(row["result"]) or {}
    deliverables = result.get("deliverables", [])
    with connect() as connection:
        saved_revisions = connection.execute(
            "SELECT path,revision,content FROM artifact_revisions WHERE job_id=? ORDER BY revision",
            (job_id,),
        ).fetchall()
    latest_revisions = {}
    for revision in saved_revisions:
        latest_revisions[revision["path"]] = revision["content"]
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.md", (
            "# Studio Boss production handoff\\n\\n"
            "This pack contains the original brief, approved production plan, "
            "specialist work packages and a handoff checklist. Review all outputs "
            "against the acceptance criteria before treating them as production-ready.\\n"
        ))
        archive.writestr("brief.md", "# Original brief\\n\\n" + row["prompt"])
        archive.writestr("production-plan.json", json.dumps(plan, indent=2, ensure_ascii=False))
        archive.writestr("specialist-results.json", json.dumps(result, indent=2, ensure_ascii=False))
        if isinstance(result.get("workflow"), dict):
            archive.writestr("workflow.json", json.dumps(result["workflow"], indent=2, ensure_ascii=False))
        project_files_for_qa = result.get("project_files", [])
        exported_files = []
        if "project_files" in result:
            # Preserve malformed entries for preflight: filtering them first can
            # hide duplicate paths or unsupported files from the QA report.
            current_project_files = []
            if isinstance(project_files_for_qa, list):
                for project_file in project_files_for_qa:
                    if isinstance(project_file, dict):
                        candidate = dict(project_file)
                        path = candidate.get("path")
                        if isinstance(path, str) and path in latest_revisions:
                            candidate["content"] = latest_revisions[path]
                        current_project_files.append(candidate)
                    else:
                        current_project_files.append(project_file)
                qa_input = current_project_files
            else:
                qa_input = project_files_for_qa
            current_qa_report = qa_generated_project(qa_input)
            archive.writestr("qa-report.json", json.dumps(current_qa_report, indent=2, ensure_ascii=False))
            # Export the project as one validated bundle or not at all. This
            # prevents duplicate ZIP members and keeps the manifest truthful.
            structure_check = next(
                (check for check in current_qa_report["checks"]
                 if check["name"] == "artifact_bundle_structure"),
                None,
            )
            if structure_check and structure_check["passed"]:
                for project_file in current_project_files:
                    path, content = project_file["path"], project_file["content"]
                    revision = max(
                        (item["revision"] for item in saved_revisions if item["path"] == path),
                        default=0,
                    )
                    exported_files.append({
                        "path": path, "content": content, "revision": revision,
                    })
                    archive.writestr(f"project/{path}", content)
        elif isinstance(result.get("qa_report"), dict):
            archive.writestr("qa-report.json", json.dumps(result["qa_report"], indent=2, ensure_ascii=False))
        checklist = ["# Handoff and acceptance checklist", ""]
        for index, item in enumerate(plan.get("deliverables", []), 1):
            checklist.extend([f"## {index}. {item.get('name', 'Deliverable')}", ""])
            for criterion in item.get("acceptance_criteria", []):
                checklist.append(f"- [ ] {criterion}")
            checklist.append("")
        checklist.extend([
            "## Production verification",
            "",
            "- [ ] Open and inspect every supplied deliverable.",
            "- [ ] Run the required application or asset-specific checks.",
            "- [ ] Confirm dependencies and licensing.",
            "- [ ] Resolve failed specialist tasks before release.",
            "- [ ] Obtain human sign-off.",
        ])
        archive.writestr("acceptance-checklist.md", "\n".join(checklist))
        for index, item in enumerate(deliverables, 1):
            name = safe_filename(str(item.get("deliverable", "deliverable")), f"deliverable-{index}")
            body = [
                f"# {item.get('deliverable', 'Deliverable')}",
                "",
                f"**Discipline:** {item.get('discipline', 'General')}",
                f"**Specialist role:** {item.get('specialist_role', 'Not specified')}",
                f"**Work package ID:** {item.get('work_package_id', 'Not specified')}",
                f"**Dependencies:** {', '.join(item.get('depends_on', [])) or 'None'}",
                f"**Status:** {item.get('status', 'unknown')}",
                "",
            ]
            if item.get("work_package"):
                body.extend(["## Specialist work package", "", str(item["work_package"]), ""])
            if item.get("error"):
                body.extend(["## Error", "", str(item["error"]), ""])
            archive.writestr(f"deliverables/{index:02d}-{name}.md", "\n".join(body))
        archive.writestr(
            "artifact-manifest.json",
            json.dumps(artifact_manifest(exported_files), indent=2, ensure_ascii=False),
        )
    memory.seek(0)
    return StreamingResponse(
        memory,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="studio-boss-{job_id[:8]}.zip"'},
    )


def workspace_files(job_id: str, row: sqlite3.Row, connection: sqlite3.Connection):
    result = safe_json(row["result"]) or {}
    originals = result.get("project_files", [])
    if not isinstance(originals, list):
        originals = []
    files = {}
    for item in originals:
        if not isinstance(item, dict):
            continue
        path, content = item.get("path"), item.get("content")
        if (path in {"index.html", "styles.css", "app.js", "README.md", "project-brief.md"}
                and isinstance(content, str)):
            files[path] = {"path": path, "content": content, "revision": 0, "history": []}
    revisions = connection.execute(
        "SELECT path,revision,content,content_sha256,created_at FROM artifact_revisions "
        "WHERE job_id=? ORDER BY path,revision", (job_id,)
    ).fetchall()
    for revision in revisions:
        item = files.get(revision["path"])
        if item is None:
            continue
        item["history"].append({
            "revision": revision["revision"],
            "sha256": revision["content_sha256"],
            "created_at": revision["created_at"],
        })
        if revision["revision"] > item["revision"]:
            item["content"] = revision["content"]
            item["revision"] = revision["revision"]
    return [files[path] for path in sorted(files)]


def artifact_manifest(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Describe the exact workspace bytes without trusting client-supplied metadata."""
    media_types = {
        "index.html": "text/html; charset=utf-8",
        "styles.css": "text/css; charset=utf-8",
        "app.js": "text/javascript; charset=utf-8",
        "README.md": "text/markdown; charset=utf-8",
        "project-brief.md": "text/markdown; charset=utf-8",
    }
    manifest = []
    for item in files:
        path, content = item["path"], item["content"]
        encoded = content.encode("utf-8")
        manifest.append({
            "path": path,
            "media_type": media_types.get(path, "application/octet-stream"),
            "size_bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "revision": item["revision"],
        })
    return manifest


@app.get("/jobs/{job_id}/workspace")
def get_workspace(job_id: str, x_studio_token: str | None = Header(default=None)):
    authorize(x_studio_token)
    with connect() as connection:
        row = connection.execute(
            "SELECT id,status,result FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not row:
            raise HTTPException(404, "Job not found")
        if row["status"] not in {"completed", "completed_with_errors"}:
            raise HTTPException(409, "Workspace is available after production work finishes.")
        result = safe_json(row["result"]) or {}
    if "project_files" not in result:
        return {
            "job_id": job_id,
            "files": [],
            "manifest": [],
            "qa_report": None,
            "workspace_available": True,
            "revision_policy": "Append-only revisions. Original generated files remain revision 0.",
            "execution_policy": "Preview and edit only. Saving a revision does not execute or publish code.",
        }
    original_files = result.get("project_files")
    source_qa_report = qa_generated_project(original_files)
    structure_check = next(
        (check for check in source_qa_report["checks"]
         if check["name"] == "artifact_bundle_structure"),
        None,
    )
    if not structure_check or not structure_check["passed"]:
        return {
            "job_id": job_id,
            "files": [],
            "manifest": [],
            "qa_report": source_qa_report,
            "workspace_available": False,
            "workspace_message": (
                "Project files were withheld because the artifact bundle structure is invalid. "
                "Review the QA report before attempting a handoff."
            ),
            "revision_policy": "Append-only revisions. Original generated files remain revision 0.",
            "execution_policy": "Preview and edit only. Saving a revision does not execute or publish code.",
        }
    files = workspace_files(job_id, row, connection)
    project_files = [{"path": f["path"], "content": f["content"]} for f in files]
    qa_report = qa_generated_project(project_files) if project_files else source_qa_report
    return {
        "job_id": job_id,
        "files": files,
        "manifest": artifact_manifest(files),
        "qa_report": qa_report,
        "workspace_available": True,
        "revision_policy": "Append-only revisions. Original generated files remain revision 0.",
        "execution_policy": "Preview and edit only. Saving a revision does not execute or publish code.",
    }


@app.post("/jobs/{job_id}/workspace/revisions")
def save_workspace_revision(
    job_id: str,
    body: ArtifactRevisionIn,
    x_studio_token: str | None = Header(default=None),
):
    authorize(x_studio_token)
    if body.path not in {"index.html", "styles.css", "app.js", "README.md", "project-brief.md"}:
        raise HTTPException(400, "Unsupported artifact path.")
    with connect() as connection:
        row = connection.execute(
            "SELECT id,status,result FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not row:
            raise HTTPException(404, "Job not found")
        if row["status"] not in {"completed", "completed_with_errors"}:
            raise HTTPException(409, "Workspace is available after production work finishes.")
        files = workspace_files(job_id, row, connection)
        # Serialize the read/check/write sequence. The unique constraint remains
        # the final guard, while BEGIN IMMEDIATE prevents two stale writers from
        # both observing the same current revision.
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT id,status,result FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        if not row:
            raise HTTPException(404, "Job not found")
        if row["status"] not in {"completed", "completed_with_errors"}:
            raise HTTPException(409, "Workspace is available after production work finishes.")
        files = workspace_files(job_id, row, connection)
        current = next((item for item in files if item["path"] == body.path), None)
        if current is None:
            raise HTTPException(404, "Artifact not found")
        if current["revision"] != body.expected_revision:
            raise HTTPException(409, "This artifact changed since you opened it. Reload the workspace before saving.")
        revision = current["revision"] + 1
        digest = hashlib.sha256(body.content.encode("utf-8")).hexdigest()
        connection.execute(
            "INSERT INTO artifact_revisions(job_id,path,revision,content,content_sha256,created_at) "
            "VALUES(?,?,?,?,?,?)",
            (job_id, body.path, revision, body.content, digest, now()),
        )
    return {
        "job_id": job_id, "path": body.path, "revision": revision,
        "sha256": digest, "status": "saved",
    }


@app.get("/jobs/{job_id}")
def get_job(job_id: str, x_studio_token: str | None = Header(default=None)):
    authorize(x_studio_token)
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
    if not row:
        raise HTTPException(404, "Job not found")
    return {
        "id": row["id"],
        "prompt": row["prompt"],
        "status": row["status"],
        "plan": safe_json(row["plan"]),
        "result": safe_json(row["result"]),
        "error": row["error"],
    }
