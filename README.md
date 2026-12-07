# Gen AI Customer Service Bot (Nullclass E-Learning Support Platform)

Production-hardened Gen AI Customer Service Bot built on Streamlit, LangChain, Google Gemini (`langchain-google-genai` / `google-genai`), and a versioned local vector index. Originally derived from the Nullclass FAQ Q&A project, it now implements end-to-end knowledge-base governance, multimodal evidence analysis, SLA-driven ticket routing, metadata-aware RAG, multilingual sentiment & escalation, and isolated conversation sessions.

## Implemented Capabilities (Tasks 1–6)

1. **Task 1 — Production KB Update & Monitoring Pipeline (`src/kb_pipeline.py`, `src/quality_eval.py`, `src/scheduler.py`, `src/monitoring.py`):**
   - Incremental SHA-256 ingestion, exact duplicate reporting, and invalid-file quarantine (`kb_quarantine/`).
   - Immutable KB version snapshots (`kb_versions/`), quality & regression evaluation (`dataset/eval_dataset.json`), `15/30/60`-minute retry backoff, maintenance-window activation, and 5-minute automatic background rollback.
2. **Task 2 — Multimodal Evidence & OCR Processing (`src/upload_manager.py`, `src/multimodal.py`, `src/evidence_analyzer.py`, `src/job_queue.py`):**
   - Secure upload validation (extension, size, MIME, magic-byte signature, PIL/PDF corruption, suspicious payload & path-traversal blocking) and `FILE_RETENTION_HOURS` automatic cleanup.
   - `pypdf` text extraction, scanned PDF/image OCR fallback, Gemini multimodal analysis, customer-vs-evidence conflict detection, and persistent `>30s` background job queue (`kb_state/background_jobs.json`).
3. **Task 3 — Support Ticket Management, SLA & Routing (`src/ticket_store.py`, `src/sla_engine.py`, `src/priority_engine.py`, `src/routing_engine.py`, `src/ticket_service.py`, `src/ticket_operations.py`):**
   - Transactional SQLite ticket/agent/audit store (`kb_state/tickets.db`) and runtime-reloadable SLA/calendar settings (`kb_state/ticket_settings.json`).
   - Weighted priority scoring, skill/workload/business-hours routing, weekend & holiday exclusion, 75% SLA warnings, breach auto-escalation, duplicate/idempotent ticket handling, multi-issue separation, and masked handoff summaries.
4. **Task 4 — Metadata-Aware, Versioned RAG Assistant (`src/rag_metadata.py`, `src/rag_assistant.py`):**
   - 14-field metadata validation, pre-LLM RBAC filtering, inclusive `effective_date <= target_date <= expiry_date` temporal selection (current & historical), conflict resolution, verified source citations, and unsupported-claim rejection.
5. **Task 5 — Multilingual Sentiment & Intelligent Escalation (`src/sentiment_analyzer.py`, `src/escalation_engine.py`):**
   - Independent `Positive`/`Neutral`/`Negative` and `Frustrated`/`Urgent`/`Sarcastic` classification across English, Tamil, and Tanglish, policy-preserving tone adjustment, high-risk escalation (`account_compromise`, `duplicate_payment`, `legal_threat`), timezone-aware after-hours queuing (`on_call_escalation_queue` / `normal_support_queue`), and 15-minute unresolved-negative auto-escalation.
6. **Task 6 — Multilingual Conversation & Session Isolation (`src/conversation_manager.py`):**
   - Supports English (`en`), Tamil (`ta`), Tanglish (`ta-latn`), Hindi (`hi`), Hinglish (`hi-latn`), Spanish (`es`), and French (`fr`) with code-switching and mid-conversation language switching.
   - Exact entity protection before typo normalization, `>= 10`-message context window + bounded summary, correction superseding, strict per-user session isolation, 30-minute inactivity expiry, and 24-hour summary restoration window.

## Project Structure

- `src/main.py` — Streamlit application (4 tabs: Customer Support Chat, Knowledge Assistant (RAG), Ticket Management & SLA, KB Operations & Monitoring)
- `src/config.py` — Centralized `AppConfig` loaded from `.env`
- `src/security.py` — `AccessControlManager` (PBKDF2 + HMAC-SHA256 RBAC), `PromptInjectionGuard`, and `SensitiveDataMasker`
- `src/vector_store.py` & `src/langchain_helper.py` — Local NumPy cosine-similarity index (`LocalVectorIndex`) and preserved `create_vector_db()` / `get_qa_chain()` entry points
- `dataset/dataset.csv` & `dataset/eval_dataset.json` — Nullclass FAQ dataset and quality evaluation cases
- `tests/` — Automated test suites (`test_task1_pipeline.py` through `test_task6_conversations.py`)
- `.env.example` — Placeholder environment template

## Windows Setup & Installation

1. Create and activate a Python virtual environment from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Create `.env` from `.env.example` and configure your secrets (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

Set at minimum:
- `GOOGLE_API_KEY` — Your Google AI Studio Gemini API key (used with `GEMINI_MODEL`, default `gemini-3.5-flash-lite`)
- `AUTH_SECRET_KEY` — Long random secret for HMAC-SHA256 session tokens
- RBAC user credentials (`ADMIN_USERNAME`/`ADMIN_PASSWORD`, `OPERATOR_USERNAME`/`OPERATOR_PASSWORD`, `CONTRIBUTOR_USERNAME`/`CONTRIBUTOR_PASSWORD`, `VIEWER_USERNAME`/`VIEWER_PASSWORD`)

## Running the Application

Start the Streamlit interface from the repository root:

```powershell
python -m streamlit run src/main.py
```

Sign in via the **Access Control** sidebar using your configured `.env` credentials to access RBAC-protected KB Operations, Ticket Management, Escalations, and authorized RAG views.

## Running Automated Tests

Run the complete test suite (uses isolated temporary directories, mocked model calls, and simulated clocks without modifying production data):

```powershell
python -m pytest -v
```

## Sample Questions

- Do you guys provide internship and also do you offer EMI payments?
- Do you have javascript course?
- Should I learn power bi or tableau?
- I've a MAC computer. Can I use powerbi on it?
- I don't see power pivot. how can I enable it?

## Current Limitations

- **Optional Tesseract OCR:** Local `tesseract.exe` is optional; if not installed on `PATH`, text PDFs are parsed with `pypdf` and scanned PDFs/images fall back to Gemini multimodal vision.
- **Internal Escalation Queues:** Escalations are persisted to internal SQLite queues (`on_call_escalation_queue`, `urgent_support_queue`, `normal_support_queue`); external PagerDuty/Slack/email webhooks are not configured.
- **Python 3.15 FAISS Compatibility:** `faiss-cpu` does not publish wheels for Python 3.15 (`Requires-Python >=3.9,<3.15`), so `LocalVectorIndex` uses exact NumPy cosine similarity (`vectors.npy` + `records.json`).
- **Browser Visual Testing:** UI rendering and tab structure are verified via `streamlit.testing.v1.AppTest`; automated Chrome DevTools visual inspection was not completed in an environment without Chrome remote debugging.
