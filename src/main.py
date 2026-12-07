"""Streamlit Customer Service Chatbot & Production KB Operations Dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
import streamlit as st

from src.config import AppConfig
from src.conversation_manager import MultilingualConversationManager
from src.evidence_analyzer import EvidenceAnalyzer
from src.job_queue import BackgroundJobQueue
from src.langchain_helper import get_qa_chain, resolve_active_index_path
from src.monitoring import MonitoringStore
from src.operations import KnowledgeBaseOperationsService
from src.rag_assistant import SecureRAGAssistant
from src.routing_engine import RoutingEngine
from src.security import AuthorizationError
from src.sentiment_analyzer import MultilingualSentimentAnalyzer, SentimentAnalysisResult
from src.ticket_operations import TicketOperationsService
from src.upload_manager import FileValidationError, SecureUploadManager

st.set_page_config(
    page_title="Nullclass AI Support & KB Operations",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #0B1020;
  --surface: #131B33;
  --surface-elevated: #182240;
  --surface-muted: #1E293B;
  --ink: #F1F5F9;
  --ink-muted: #CBD5E1;
  --border: rgba(148, 163, 184, 0.22);
  --accent: #3B82F6;
  --accent-hover: #60A5FA;
  --purple-accent: #7C3AED;
  --ok-bg: rgba(16, 185, 129, 0.16);
  --ok-ink: #6EE7B7;
  --warn-bg: rgba(245, 158, 11, 0.16);
  --warn-ink: #FCD34D;
  --err-bg: rgba(239, 68, 68, 0.16);
  --err-ink: #FCA5A5;
}

html, body, [class*="css"] {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(900px 420px at 12% -5%, rgba(124, 58, 237, 0.18), transparent 60%),
    radial-gradient(800px 420px at 88% 0%, rgba(59, 130, 246, 0.18), transparent 60%),
    var(--bg);
}

section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0E152B 0%, #121A36 100%);
  border-right: 1px solid var(--border);
}

.block-container {
  max-width: 1240px;
  padding-top: 2rem;
  padding-bottom: 3rem;
}

.hero-header {
  background: linear-gradient(135deg, rgba(22, 31, 62, 0.96), rgba(34, 24, 68, 0.94));
  border: 1px solid rgba(99, 102, 241, 0.34);
  border-radius: 14px;
  padding: 1.5rem 1.75rem;
  margin-bottom: 1.25rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  flex-wrap: wrap;
  box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
}

.hero-title {
  font-size: 1.65rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #F8FAFC;
  margin: 0;
}

.hero-sub {
  font-size: 0.95rem;
  color: var(--ink-muted);
  margin-top: 0.3rem;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.32rem 0.8rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  font-family: 'JetBrains Mono', monospace;
  letter-spacing: 0.01em;
}

.pill-healthy { background: var(--ok-bg); color: var(--ok-ink); border: 1px solid rgba(110, 231, 183, 0.35); }
.pill-warn { background: var(--warn-bg); color: var(--warn-ink); border: 1px solid rgba(252, 211, 77, 0.35); }
.pill-err { background: var(--err-bg); color: var(--err-ink); border: 1px solid rgba(252, 165, 165, 0.35); }
.pill-neutral { background: rgba(59, 130, 246, 0.14); color: #93C5FD; border: 1px solid rgba(59, 130, 246, 0.32); }

.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1rem 1.15rem;
  transition: transform 150ms ease, border-color 150ms ease;
}

.kpi-card:hover {
  transform: translateY(-2px);
  border-color: rgba(96, 165, 250, 0.55);
}

.kpi-label {
  font-size: 0.75rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #94A3B8;
  font-weight: 600;
}

.kpi-value {
  font-size: 1.3rem;
  font-weight: 700;
  color: #F8FAFC;
  margin-top: 0.25rem;
  font-family: 'JetBrains Mono', monospace;
}

.chat-card-user {
  background: linear-gradient(135deg, rgba(30, 58, 138, 0.35), rgba(49, 46, 129, 0.3));
  border: 1px solid rgba(96, 165, 250, 0.35);
  border-radius: 12px;
  padding: 0.95rem 1.15rem;
  margin-bottom: 0.75rem;
  color: #F8FAFC;
}

.chat-card-ai {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.05rem 1.25rem;
  margin-bottom: 1rem;
  color: var(--ink);
}

.chat-role {
  font-size: 0.75rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #60A5FA;
  margin-bottom: 0.35rem;
}

div[data-baseweb="input"],
div[data-baseweb="textarea"],
div[data-baseweb="select"] > div {
  background-color: var(--surface-elevated) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}

div[data-baseweb="base-input"],
.stTextInput input,
.stTextArea textarea {
  background-color: transparent !important;
  color: #F8FAFC !important;
  border: none !important;
  box-shadow: none !important;
}

div[data-testid="InputInstructions"] {
  display: none !important;
}

.stTextInput input::placeholder, .stTextArea textarea::placeholder {
  color: #94A3B8 !important;
}

section[data-testid="stFileUploaderDropzone"] {
  background-color: var(--surface) !important;
  border: 1px dashed rgba(96, 165, 250, 0.45) !important;
  border-radius: 12px !important;
}

.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #2563EB, #4F46E5) !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(96, 165, 250, 0.45) !important;
  border-radius: 10px !important;
}

.stButton > button[kind="secondary"], .stButton > button:not([kind="primary"]) {
  background-color: var(--surface-elevated) !important;
  color: #E2E8F0 !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}

.stButton > button:hover {
  border-color: #60A5FA !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
  color: #60A5FA !important;
  border-bottom-color: #3B82F6 !important;
}

div[data-testid="stAlert"] {
  border-radius: 10px !important;
}

.mono {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.85rem;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _sync_streamlit_secrets_to_env() -> int:
    """Copy top-level and 1-level nested secrets from st.secrets into os.environ."""
    synced = 0
    try:
        for key, val in st.secrets.items():
            if isinstance(val, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(val))
                synced += 1
            elif isinstance(val, dict):
                for sub_k, sub_v in val.items():
                    if isinstance(sub_v, (str, int, float, bool)):
                        os.environ.setdefault(str(sub_k), str(sub_v))
                        synced += 1
    except Exception:
        pass
    return synced


def _get_env_mtime() -> float:
    env_file = PROJECT_ROOT / ".env"
    return env_file.stat().st_mtime if env_file.exists() else 0.0


@st.cache_resource
def _get_service(_env_mtime: float, _secrets_count: int) -> KnowledgeBaseOperationsService:
    _sync_streamlit_secrets_to_env()
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return KnowledgeBaseOperationsService(config=AppConfig())


@st.cache_resource
def _get_task2_components():
    cfg = AppConfig()
    upload_mgr = SecureUploadManager(cfg)
    analyzer = EvidenceAnalyzer(cfg, upload_manager=upload_mgr)
    job_queue = BackgroundJobQueue(cfg)
    return upload_mgr, analyzer, job_queue


@st.cache_resource
def _get_task3_service(_access_control) -> TicketOperationsService:
    svc = TicketOperationsService(config=AppConfig(), access_control=_access_control)
    return svc


_secrets_count = _sync_streamlit_secrets_to_env()
service = _get_service(_get_env_mtime(), _secrets_count)
ticket_service = _get_task3_service(service.access)
rag_assistant = SecureRAGAssistant(config=service.config, access_control=service.access)
conv_manager = MultilingualConversationManager(
    config=service.config,
    store=ticket_service.store,
    access_control=service.access,
    escalation_engine=ticket_service.escalation_engine,
)
upload_manager, evidence_analyzer, job_queue = _get_task2_components()
upload_manager.cleanup_expired_files()
monitoring = service.monitoring
pipeline = service.pipeline
scheduler = service.scheduler

if "auth_token" not in st.session_state:
    st.session_state.auth_token = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = ""
if "active_bg_job_id" not in st.session_state:
    st.session_state.active_bg_job_id = None
if "last_evidence_report" not in st.session_state:
    st.session_state.last_evidence_report = None
if "conv_session_id" not in st.session_state:
    st.session_state.conv_session_id = None

active_ver = pipeline.get_active_version()
if active_ver and active_ver.get("monitor_until"):
    auto_hc = pipeline.run_post_activation_health_check()
    if auto_hc.get("rolled_back"):
        active_ver = pipeline.get_active_version()
active_id = active_ver["version_id"] if active_ver else "uninitialized"
has_index = resolve_active_index_path(service.config).exists()

# Sidebar: Authentication & Session Context
with st.sidebar:
    st.markdown("### Access Control")
    current_session = None
    if st.session_state.auth_token:
        try:
            current_session = service.current_session(st.session_state.auth_token)
        except AuthorizationError:
            st.session_state.auth_token = None

    if current_session:
        st.success(f"Signed in as **{current_session.username}** (`{current_session.role}`)")
        st.caption("Permissions: " + ", ".join(sorted(current_session.permissions)))
        if st.button("Sign out", use_container_width=True):
            st.session_state.auth_token = None
            st.rerun()
    else:
        if not service.access.has_users():
            st.info(
                "No RBAC credentials configured in `.env`. Set `ADMIN_USERNAME` / `ADMIN_PASSWORD` "
                "(and operator/contributor/viewer) to enable privileged KB operations."
            )
        with st.form("rbac_login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
            if submitted:
                try:
                    token = service.login(username.strip(), password)
                    st.session_state.auth_token = token
                    st.rerun()
                except AuthorizationError as exc:
                    st.error(str(exc))

    st.divider()
    st.markdown("### Sample Questions")
    samples = [
        "Is there any prerequisite for taking this bootcamp?",
        "Do we have an EMI option?",
        "Do you provide any virtual internship?",
        "What is the duration of this bootcamp?",
        "I have a MAC computer. Can I use Power BI on it?",
    ]
    for idx, sample in enumerate(samples):
        if st.button(sample, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_question = sample

# Top Hero Header
pill_cls = "pill-healthy" if has_index else "pill-warn"
pill_txt = f"ACTIVE KB: {active_id}" if has_index else "KB NOT INITIALIZED"
st.markdown(
    f"""
    <div class="hero-header">
      <div>
        <h1 class="hero-title">Nullclass Customer Support AI</h1>
        <div class="hero-sub">Source-grounded e-learning assistant with versioned knowledge-base governance</div>
      </div>
      <div>
        <span class="status-pill {pill_cls}">{pill_txt}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_rag, tab_tickets, tab_ops = st.tabs(
    ["Customer Support Chat", "Knowledge Assistant (RAG)", "Ticket Management & SLA", "KB Operations & Monitoring"]
)

# ---------------------------------------------------------------------------
# TAB 1: CUSTOMER SUPPORT CHAT
# ---------------------------------------------------------------------------
with tab_chat:
    if not has_index:
        st.warning(
            "No active knowledge base index is available yet. An authorized operator must run an "
            "update & activate a version in **KB Operations & Monitoring** (or run `create_vector_db()`)."
        )

    col_q, col_btn = st.columns([5, 1])
    with col_q:
        user_question = st.text_input(
            "Ask a question about courses, internships, prerequisites, or billing",
            value=st.session_state.pending_question,
            placeholder="e.g., Do you provide virtual internships?",
            label_visibility="collapsed",
        )
    with col_btn:
        ask_clicked = st.button("Ask Assistant", type="primary", use_container_width=True)

    if (ask_clicked or user_question) and user_question.strip():
        q_text = user_question.strip()
        st.session_state.pending_question = ""
        if not has_index:
            st.error("Cannot answer yet: knowledge base is not initialized.")
        else:
            with st.spinner("Retrieving verified knowledge base sources..."):
                chain = get_qa_chain(
                    config=service.config,
                    monitoring_callback=monitoring.record_chat_interaction,
                )
                response = chain({"query": q_text})
                cust_id = current_session.username if current_session else "web-guest"
                turn_res = conv_manager.process_turn(
                    customer_id=cust_id,
                    message=q_text,
                    session_id=st.session_state.conv_session_id,
                    token=st.session_state.auth_token,
                )
                st.session_state.conv_session_id = turn_res.session_id
                sent_info = turn_res.sentiment_result
                if service.config.sentiment_enabled and sent_info:
                    s_obj = SentimentAnalysisResult(
                        sentiment_label=sent_info["sentiment_label"],
                        emotion_labels=sent_info["emotion_labels"],
                        sentiment_confidence=sent_info["sentiment_confidence"],
                    )
                    response["result"] = MultilingualSentimentAnalyzer.adjust_response_tone(
                        response["result"], s_obj
                    )
                if turn_res.awaiting_clarification and turn_res.clarification_question:
                    response["result"] = f"{turn_res.clarification_question}\n\n{response['result']}"
                st.session_state.chat_history.insert(
                    0,
                    {
                        "question": response["query"],
                        "answer": response["result"],
                        "confidence": response["confidence"],
                        "latency_ms": response["latency_ms"],
                        "low_confidence": response["low_confidence"],
                        "escalated": response["escalated"],
                        "injection_detected": response["prompt_injection_detected"],
                        "sentiment_info": sent_info,
                        "turn_meta": turn_res.to_dict(),
                        "sources": [
                            {
                                "source": d.metadata.get("source", "dataset"),
                                "content": d.page_content,
                            }
                            for d in response.get("source_documents", [])
                        ],
                    },
                )

    if not st.session_state.chat_history:
        st.info("Enter a question above or select a sample question from the sidebar.")
    else:
        for idx, item in enumerate(st.session_state.chat_history):
            with st.container(border=True):
                st.markdown("<div class='chat-role'>Customer</div>", unsafe_allow_html=True)
                st.write(item["question"])

            conf_badge = (
                f"<span class='status-pill pill-healthy'>Confidence {item['confidence']:.2f}</span>"
                if not item["low_confidence"]
                else f"<span class='status-pill pill-warn'>Low Confidence {item['confidence']:.2f} &bull; Escalated</span>"
            )
            shield_badge = (
                "<span class='status-pill pill-err'>Untrusted Directive Filtered</span>"
                if item["injection_detected"]
                else ""
            )
            latency_badge = f"<span class='status-pill pill-neutral'>{item['latency_ms']} ms</span>"
            header_html = (
                "<div style='display:flex;justify-content:space-between;align-items:center;"
                "flex-wrap:wrap;gap:0.5rem;margin-bottom:0.5rem;'>"
                "<span class='chat-role' style='margin:0;'>Support Assistant</span>"
                f"<div style='display:flex;gap:0.4rem;flex-wrap:wrap;'>{conf_badge}{shield_badge}{latency_badge}</div>"
                "</div>"
            )
            with st.container(border=True):
                st.markdown(header_html, unsafe_allow_html=True)
                st.write(item["answer"])
            if item["escalated"]:
                st.caption("Escalation logged: confidence fell below threshold; human support review recommended.")
            if current_session and "view_tickets" in current_session.permissions and item.get("sentiment_info"):
                si = item["sentiment_info"]
                tm = item.get("turn_meta") or {}
                st.caption(
                    f"[Authorized Telemetry] Session: `{tm.get('session_id', '—')}` | "
                    f"Lang: {', '.join(tm.get('detected_languages', []))} ({tm.get('language_confidence')}) | "
                    f"Sentiment: **{si['sentiment_label']}** ({si['sentiment_confidence']}) | "
                    f"Entities: {tm.get('entities', {})} | "
                    f"Pending Intents: {len([i for i in tm.get('intents', []) if i.get('status') != 'answered'])}"
                )
            if item["sources"]:
                with st.expander(f"View retrieved sources ({len(item['sources'])})"):
                    for s_i, src in enumerate(item["sources"], start=1):
                        st.markdown(f"**Source {s_i}** (`{src['source']}`)")
                        st.code(src["content"], language="text")

    st.divider()
    st.subheader("Order & Evidence Verification (Screenshots, Invoices, PDFs)")
    st.caption(
        "Upload screenshots, invoices, product photos, or error logs alongside your message. "
        "Sensitive identifiers and payment details are masked automatically."
    )
    ev_msg = st.text_area(
        "Describe your order, invoice, or issue",
        placeholder="e.g., My order ORD-1001 was charged $99.00 instead of $49.00...",
        key="evidence_customer_msg",
    )
    ev_files = st.file_uploader(
        "Attach supporting evidence (.pdf, .png, .jpg, .jpeg, .webp, .txt, .csv)",
        type=["pdf", "png", "jpg", "jpeg", "webp", "txt", "csv"],
        accept_multiple_files=True,
        key="evidence_uploader",
    )

    if st.button("Analyze Message & Evidence", type="secondary"):
        if not ev_msg.strip() and not ev_files:
            st.warning("Please enter a message or upload at least one evidence file.")
        else:
            saved_ids = []
            validation_errors = []
            for f in ev_files or []:
                try:
                    stored = upload_manager.save_upload(f.name, f.getvalue(), declared_mime=f.type)
                    saved_ids.append(stored.file_id)
                except FileValidationError as exc:
                    validation_errors.append(f"{f.name}: {exc}")

            for err in validation_errors:
                st.error(err)

            if saved_ids:
                with st.spinner("Validating and analyzing uploaded evidence..."):
                    outcome = job_queue.submit_or_run(
                        customer_message=ev_msg.strip(),
                        file_ids=saved_ids,
                        worker_fn=lambda msg, fids: evidence_analyzer.analyze_uploads(msg, fids).to_dict(),
                    )
                if outcome.get("queued"):
                    st.session_state.active_bg_job_id = outcome["job_id"]
                    st.info(outcome["message"])
                elif outcome.get("status") == "completed":
                    st.session_state.active_bg_job_id = None
                    st.session_state.last_evidence_report = outcome.get("result")
                else:
                    st.error(outcome.get("error") or "Evidence analysis failed.")

    if st.session_state.active_bg_job_id:
        jid = st.session_state.active_bg_job_id
        job_state = job_queue.get_job(jid)
        if job_state:
            st.info(f"Background Job `{jid}` status: **{job_state['status'].upper()}**")
            if job_state["status"] == "completed":
                st.session_state.last_evidence_report = job_state.get("result")
                st.session_state.active_bg_job_id = None
            elif job_state["status"] == "failed":
                st.error(f"Job `{jid}` failed: {job_state.get('error')}")
                st.session_state.active_bg_job_id = None
            elif st.button("Refresh Background Job Status"):
                st.rerun()

    if st.session_state.last_evidence_report:
        rep = st.session_state.last_evidence_report
        with st.container(border=True):
            st.markdown("<div class='chat-role'>Evidence Analysis</div>", unsafe_allow_html=True)
            st.write(rep["response_text"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Matching Fields", len(rep.get("matching_fields", {})))
        c2.metric("Conflicts", len(rep.get("conflicting_fields", [])) + len(rep.get("cross_file_conflicts", [])))
        c3.metric("Missing/Uncertain", len(rep.get("missing_or_uncertain_fields", [])))
        with st.expander("View Structured Extraction & Comparison Details"):
            st.json(rep)

# ---------------------------------------------------------------------------
# TAB 2: KNOWLEDGE ASSISTANT (METADATA-AWARE RAG)
# ---------------------------------------------------------------------------
with tab_rag:
    st.subheader("Metadata-Aware Policy & Knowledge Assistant")
    st.caption(
        "Enforces RBAC authorization before retrieval, effective-date/expiry policy selection, "
        "conflict resolution, and verified source citations."
    )
    r_c1, r_c2, r_c3 = st.columns(3)
    rag_product = r_c1.text_input("Product (optional)", placeholder="e.g., bootcamp, power_bi")
    rag_region = r_c2.text_input("Region (optional)", value=service.config.rag_default_region)
    rag_hist_date = r_c3.text_input("Historical Policy Date (optional YYYY-MM-DD)", placeholder="Leave blank for current")
    rag_query = st.text_input("Ask a policy, product, manual, or troubleshooting question", key="rag_query_input")

    if st.button("Search Authorized Knowledge Base", type="primary"):
        if not rag_query.strip():
            st.warning("Please enter a question.")
        else:
            rag_res = rag_assistant.answer(
                query=rag_query.strip(),
                token=st.session_state.auth_token,
                product=rag_product.strip() or None,
                region=rag_region.strip() or None,
                as_of_date=rag_hist_date.strip() or None,
            )
            if rag_res.status == "grounded":
                with st.container(border=True):
                    st.markdown(
                        f"<div class='chat-role'>Verified RAG Answer ({rag_res.user_role})</div>",
                        unsafe_allow_html=True,
                    )
                    st.write(rag_res.answer)
                if rag_res.resolution_reason:
                    st.caption(rag_res.resolution_reason)
                if rag_res.injection_detected:
                    st.warning("Untrusted prompt-injection directives inside retrieved content were filtered.")
                if rag_res.rejected_claims:
                    st.info("Unsupported claims removed: " + "; ".join(rag_res.rejected_claims))
                st.markdown("#### Verified Source Citations")
                st.dataframe(rag_res.citations, use_container_width=True)
            elif rag_res.status == "refused_unauthorized":
                st.error(rag_res.answer)
            elif rag_res.status == "conflict_unresolved":
                st.warning(rag_res.answer)
                st.dataframe(rag_res.conflicts, use_container_width=True)
            else:
                st.info(rag_res.answer)

# ---------------------------------------------------------------------------
# TAB 2: TICKET MANAGEMENT & SLA
# ---------------------------------------------------------------------------
with tab_tickets:
    token_t3 = st.session_state.auth_token
    if not token_t3:
        st.info("Sign in via the sidebar to create, view, route, and manage support tickets and SLA policies.")
    else:
        st.subheader("Create Support Ticket from Conversation")
        with st.form("create_ticket_form"):
            t_conv_id = st.text_input("Conversation ID", value="conv-web-001")
            t_msg = st.text_area(
                "Customer Issue Description",
                placeholder="e.g., My order ORD-1001 was damaged on arrival. Contact: customer@example.com",
            )
            t_submit = st.form_submit_button("Create / Update Support Ticket")
            if t_submit and t_msg.strip():
                try:
                    t_res = ticket_service.create_ticket_from_conversation(
                        token=token_t3,
                        conversation_id=t_conv_id.strip() or "conv-web-001",
                        message=t_msg.strip(),
                        evidence_report=st.session_state.last_evidence_report,
                    )
                    if t_res["status"] == "awaiting_info":
                        st.warning(t_res["clarification_prompt"])
                    elif t_res["status"] == "duplicate_detected":
                        st.info(f"Linked to existing ticket: {t_res['duplicate_links']}")
                    else:
                        ids = ", ".join(t["ticket_id"] for t in t_res["tickets"])
                        st.success(f"Ticket(s) created: {ids}")
                except AuthorizationError as exc:
                    st.error(str(exc))

        st.divider()
        st.subheader("Ticket Queue & SLA Monitoring")
        try:
            all_tickets = ticket_service.list_tickets(token_t3)
            f1, f2, f3 = st.columns(3)
            f_status = f1.selectbox("Status", ["All", "open", "assigned", "queued", "queued_after_hours", "resolved", "closed"])
            f_prio = f2.selectbox("Priority", ["All", "Critical", "High", "Medium", "Low"])
            f_sla = f3.selectbox("SLA State", ["All", "Warning (75%+)", "Breached"])

            filtered_tickets = [
                t for t in all_tickets
                if (f_status == "All" or t["status"] == f_status)
                and (f_prio == "All" or t["priority"] == f_prio)
                and (
                    f_sla == "All"
                    or (f_sla == "Warning (75%+)" and t["sla_warning_sent"])
                    or (f_sla == "Breached" and t["sla_breached"])
                )
            ]

            if filtered_tickets:
                st.dataframe(
                    [
                        {
                            "ticket_id": t["ticket_id"],
                            "status": t["status"],
                            "priority": t["priority"],
                            "score": t["priority_score"],
                            "category": t["category"],
                            "team": t["assigned_team"],
                            "agent": t["assigned_agent"],
                            "sla_warn": t["sla_warning_sent"],
                            "sla_breach": t["sla_breached"],
                            "escalation": t["escalation_level"],
                        }
                        for t in filtered_tickets
                    ],
                    use_container_width=True,
                )

                sel_tid = st.selectbox("Inspect Ticket", [t["ticket_id"] for t in filtered_tickets])
                sel_t = ticket_service.get_ticket(token_t3, sel_tid)
                if sel_t:
                    d1, d2 = st.columns(2)
                    with d1:
                        st.markdown("#### Masked Handoff Summary")
                        st.json(sel_t.get("handoff_summary", {}))
                    with d2:
                        st.markdown("#### Provenance, Links & Escalation")
                        st.json(
                            {
                                "provenance": sel_t.get("provenance", {}),
                                "linked_ticket_id": sel_t.get("linked_ticket_id"),
                                "related_tickets": sel_t.get("related_tickets", []),
                                "grouping_reason": sel_t.get("grouping_reason"),
                                "sla_deadline": sel_t.get("sla_deadline"),
                                "escalation_history": sel_t.get("escalation_history", []),
                            }
                        )

                    a1, a2, a3 = st.columns(3)
                    agents = ticket_service.store.list_agents()
                    ag_choice = a1.selectbox("Assign Agent", [a["agent_id"] for a in agents])
                    if a1.button("Assign Selected Agent"):
                        try:
                            ticket_service.assign_ticket(token_t3, sel_tid, ag_choice)
                            st.success(f"Assigned {sel_tid} to {ag_choice}")
                            st.rerun()
                        except (AuthorizationError, ValueError) as exc:
                            st.error(str(exc))

                    new_st = a2.selectbox("New Status", ["open", "assigned", "in_progress", "resolved", "closed"])
                    if a2.button("Update Status"):
                        try:
                            ticket_service.update_ticket_status(token_t3, sel_tid, new_st)
                            st.success(f"Updated {sel_tid} to {new_st}")
                            st.rerun()
                        except (AuthorizationError, ValueError) as exc:
                            st.error(str(exc))

                    if a3.button("Run SLA Monitor & Routing Retry"):
                        res_mon = ticket_service.sla_monitor.run_once()
                        st.info(
                            f"Checked {res_mon['checked_tickets']} tickets | "
                            f"SLA events: {len(res_mon['sla_events'])} | "
                            f"Routing retried: {res_mon['routing_retried']}"
                        )
                        st.rerun()
            else:
                st.caption("No tickets match the selected filters.")

            st.divider()
            st.markdown("#### Intelligent Escalations & Sentiment Queue")
            escs = ticket_service.escalation_engine.list_escalations_authorized(token_t3)
            if escs:
                st.dataframe(
                    [
                        {
                            "escalation_id": e["escalation_id"],
                            "condition": e["activated_condition"],
                            "queue": e["assigned_queue"],
                            "status": e["status"],
                            "sentiment": e.get("sentiment_label"),
                            "confidence": e.get("confidence"),
                            "scheduled_for": e.get("scheduled_for"),
                            "summary": e["conversation_summary"],
                        }
                        for e in escs
                    ],
                    use_container_width=True,
                )
            else:
                st.caption("No sentiment or high-risk escalations recorded.")

            st.divider()
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                st.markdown("#### Agent Availability & Capacity")
                agents_list = ticket_service.store.list_agents()
                st.dataframe(agents_list, use_container_width=True)
                if agents_list:
                    edit_ag_id = st.selectbox("Select Agent to Toggle", [a["agent_id"] for a in agents_list], key="ag_toggle")
                    ag_obj = next(a for a in agents_list if a["agent_id"] == edit_ag_id)
                    new_avail = st.checkbox("Available", value=ag_obj["available"])
                    if st.button("Save Agent Availability"):
                        try:
                            ag_obj["available"] = new_avail
                            ticket_service.upsert_agent(token_t3, ag_obj)
                            st.success(f"Updated {edit_ag_id}")
                            st.rerun()
                        except AuthorizationError as exc:
                            st.error(str(exc))

            with s_col2:
                st.markdown("#### Runtime SLA & Calendar Settings")
                cur_set = ticket_service.settings_mgr.get_settings()
                st.caption(f"Active Policy Version: `v{cur_set.get('policy_version', 1)}` | Timezone: `{cur_set.get('timezone')}`")
                bh_start = st.text_input("Business Hours Start (HH:MM)", value=cur_set.get("business_hours_start", "09:00"))
                bh_end = st.text_input("Business Hours End (HH:MM)", value=cur_set.get("business_hours_end", "17:00"))
                warn_pct = st.slider("SLA Warning Threshold (%)", 50, 95, int(float(cur_set.get("sla_warning_percent", 0.75)) * 100))
                holidays_raw = st.text_input("Public Holidays (comma-separated YYYY-MM-DD)", value=",".join(cur_set.get("holidays", [])))
                if st.button("Apply Runtime SLA Policy"):
                    try:
                        holidays_list = [h.strip() for h in holidays_raw.split(",") if h.strip()]
                        ticket_service.update_sla_settings(
                            token_t3,
                            {
                                "business_hours_start": bh_start.strip(),
                                "business_hours_end": bh_end.strip(),
                                "sla_warning_percent": warn_pct / 100.0,
                                "holidays": holidays_list,
                            },
                        )
                        st.success("Runtime SLA policy updated and open tickets recalculated.")
                        st.rerun()
                    except AuthorizationError as exc:
                        st.error(str(exc))
        except AuthorizationError as exc:
            st.error(str(exc))

# ---------------------------------------------------------------------------
# TAB 2: KB OPERATIONS & MONITORING DASHBOARD
# ---------------------------------------------------------------------------
with tab_ops:
    token = st.session_state.auth_token
    if not token:
        st.info("Sign in via the sidebar to view operational telemetry and manage knowledge-base updates.")
    else:
        try:
            snap = service.get_monitoring_dashboard(token)
        except AuthorizationError as exc:
            st.error(str(exc))
            snap = None

        if snap is not None:
            # KPI Row
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.markdown(
                f"<div class='kpi-card'><div class='kpi-label'>System Health</div>"
                f"<div class='kpi-value'>{snap['system_health'].upper()}</div></div>",
                unsafe_allow_html=True,
            )
            k2.markdown(
                f"<div class='kpi-card'><div class='kpi-label'>Active Version</div>"
                f"<div class='kpi-value'>{(snap['active_version'] or {}).get('version_id', 'None')}</div></div>",
                unsafe_allow_html=True,
            )
            k3.markdown(
                f"<div class='kpi-card'><div class='kpi-label'>Avg Chat Latency</div>"
                f"<div class='kpi-value'>{snap['avg_chat_latency_ms'] if snap['avg_chat_latency_ms'] is not None else '—'} ms</div></div>",
                unsafe_allow_html=True,
            )
            k4.markdown(
                f"<div class='kpi-card'><div class='kpi-label'>Avg Confidence</div>"
                f"<div class='kpi-value'>{snap['avg_retrieval_confidence'] if snap['avg_retrieval_confidence'] is not None else '—'}</div></div>",
                unsafe_allow_html=True,
            )
            k5.markdown(
                f"<div class='kpi-card'><div class='kpi-label'>Quarantined Docs</div>"
                f"<div class='kpi-value'>{snap['quarantined_count']}</div></div>",
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

            # Pipeline Controls
            col_left, col_right = st.columns(2)
            with col_left:
                st.subheader("Document Upload & Candidate Build")
                uploaded = st.file_uploader(
                    "Upload KB document (.csv, .txt, .md, .json)",
                    type=["csv", "txt", "md", "json"],
                )
                if uploaded is not None and st.button("Save Document to Staging"):
                    try:
                        saved = service.upload_document(token, uploaded.name, uploaded.getvalue())
                        st.success(f"Saved `{saved.name}` to source directory.")
                    except AuthorizationError as exc:
                        st.error(str(exc))

                if st.button("Run Incremental Update & Quality Gate", type="primary"):
                    try:
                        res = service.trigger_update(token)
                        st.info(
                            f"Status: `{res.processing_status}` | Added: {len(res.added_files)} | "
                            f"Modified: {len(res.modified_files)} | Unchanged: {len(res.unchanged_files)} | "
                            f"New embeddings: {res.newly_embedded_count} | Quarantined: {len(res.quarantined_files)}"
                        )
                        if res.duplicate_report:
                            st.warning(f"Duplicates skipped: {len(res.duplicate_report)}")
                        if res.quality_result and not res.quality_result.passed:
                            st.error("Quality Gate Rejected: " + "; ".join(res.quality_result.reasons))
                        st.rerun()
                    except AuthorizationError as exc:
                        st.error(str(exc))

            with col_right:
                st.subheader("Maintenance Window & Version Activation")
                mw_label = "INSIDE WINDOW" if snap["within_maintenance_window"] else "OUTSIDE WINDOW"
                st.write(
                    f"Schedule: `{service.config.update_schedule_time} {service.config.update_timezone}` | "
                    f"Maintenance: `{service.config.maintenance_window_start}–{service.config.maintenance_window_end}` "
                    f"(**{mw_label}**)"
                )

                versions = snap["versions"]
                if versions:
                    ver_ids = [v["version_id"] for v in versions]
                    selected_ver = st.selectbox("Select KB Version", ver_ids)
                    confirm_act = st.checkbox("Confirm production activation / rollback action")
                    c_act, c_hc, c_rb = st.columns(3)
                    if c_act.button("Activate Version", disabled=not confirm_act):
                        try:
                            act_res = service.activate_version(token, selected_ver)
                            if act_res.get("activated"):
                                st.success(f"Activated `{selected_ver}`")
                            else:
                                st.warning(act_res.get("reason", "Queued for maintenance window"))
                            st.rerun()
                        except (AuthorizationError, ValueError) as exc:
                            st.error(str(exc))

                    if c_hc.button("Run Health Check"):
                        hc = pipeline.run_post_activation_health_check()
                        if hc.get("healthy"):
                            st.success("Health check passed: index loaded & retrieval verified.")
                        else:
                            st.error(f"Health check failed: {hc.get('reason')}")
                            if hc.get("rolled_back"):
                                st.warning("5-minute automatic rollback executed.")

                    if c_rb.button("Rollback to Selected", disabled=not confirm_act):
                        try:
                            rb_res = service.rollback(token, selected_ver, "Manual operator rollback")
                            st.success(f"Rolled back to `{rb_res['to_version']}`")
                            st.rerun()
                        except (AuthorizationError, Exception) as exc:
                            st.error(str(exc))

            st.divider()
            st.subheader("Version Snapshots & Quality Evaluation")
            if snap["versions"]:
                rows = []
                for v in snap["versions"]:
                    qm = (v.get("quality_results") or {}).get("candidate_metrics") or {}
                    rows.append(
                        {
                            "version_id": v["version_id"],
                            "processing_status": v.get("processing_status"),
                            "activation_status": v.get("activation_status"),
                            "records": v.get("total_records"),
                            "new_embeddings": v.get("newly_embedded_count"),
                            "retrieval_acc": qm.get("retrieval_accuracy"),
                            "answer_acc": qm.get("answer_accuracy"),
                            "grounding": qm.get("grounding_score"),
                            "created_at": v.get("created_at"),
                        }
                    )
                st.dataframe(rows, use_container_width=True)
            else:
                st.caption("No version snapshots created yet.")

            m_col1, m_col2, m_col3 = st.columns(3)
            with m_col1:
                st.markdown("#### Escalations & Confidence")
                st.write(
                    f"Chat requests: **{snap['chat_requests']}** | "
                    f"Low-confidence: **{snap['low_confidence_count']}** | "
                    f"Escalations: **{snap['escalation_count']}** | "
                    f"Injections blocked: **{snap['injection_detections']}**"
                )
                if snap["escalation_events"]:
                    st.dataframe(snap["escalation_events"], use_container_width=True)
            with m_col2:
                st.markdown("#### Quarantined Documents")
                if snap["quarantine_log"]:
                    st.dataframe(snap["quarantine_log"], use_container_width=True)
                else:
                    st.caption("No quarantined documents.")
            with m_col3:
                st.markdown("#### Rollback & Retry Status")
                st.write(
                    f"Update failures: **{snap['update_failures']}** | "
                    f"Retry count: **{snap['retry_count']}**"
                )
                if snap["pending_retry"]:
                    st.json(snap["pending_retry"])
                if snap["rollback_history"]:
                    st.dataframe(snap["rollback_history"], use_container_width=True)
                else:
                    st.caption("No rollback events recorded.")
