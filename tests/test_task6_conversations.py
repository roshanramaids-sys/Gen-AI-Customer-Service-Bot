"""Comprehensive automated tests for Task 6: Multilingual Conversation, Context & Session Isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.config import AppConfig
from src.conversation_manager import MultilingualConversationManager
from src.security import AccessControlManager, AuthorizationError


@pytest.fixture()
def task6_env(tmp_path: Path):
    clock_state = {"now": datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)}

    def fake_clock() -> datetime:
        return clock_state["now"]

    cfg = AppConfig(
        project_root=tmp_path,
        google_api_key="",
        kb_source_dir=tmp_path / "dataset",
        kb_versions_dir=tmp_path / "kb_versions",
        kb_quarantine_dir=tmp_path / "kb_quarantine",
        kb_state_dir=tmp_path / "kb_state",
        temp_upload_dir=tmp_path / "temporary" / "uploads",
        ticket_db_path=tmp_path / "kb_state" / "tickets.db",
        ticket_settings_path=tmp_path / "kb_state" / "ticket_settings.json",
        auth_secret_key="task6-test-secret",
        context_window_messages=10,
        session_inactivity_timeout_minutes=30,
        summary_restoration_hours=24,
    )
    users = {
        "alice": ("alice-pw", "viewer"),
        "bob": ("bob-pw", "viewer"),
    }
    access = AccessControlManager(secret_key=cfg.auth_secret_key, users=users)
    tokens = {u: access.authenticate(u, pw) for u, (pw, _) in users.items()}
    mgr = MultilingualConversationManager(config=cfg, access_control=access, clock=fake_clock)
    return cfg, mgr, tokens, clock_state


def test_t6_01_three_additional_languages_code_switching_and_mid_conv_switch(task6_env):
    _, mgr, tokens, _ = task6_env

    # Hindi (Devanagari) & Hinglish
    r_hi = mgr.process_turn("alice", "नमस्ते, मेरा ऑर्डर ORD-101 कहाँ है?", token=tokens["alice"])
    assert "hi" in r_hi.detected_languages

    r_hinglish = mgr.process_turn(
        "alice",
        "Namaste, mera order ORD-101 ka status kya hai?",
        session_id=r_hi.session_id,
        token=tokens["alice"],
    )
    assert "hi-latn" in r_hinglish.detected_languages

    # Switch to Spanish in the SAME conversation
    r_es = mgr.process_turn(
        "alice",
        "Hola, ¿cuál es el estado de mi pedido ORD-101?",
        session_id=r_hi.session_id,
        token=tokens["alice"],
    )
    assert "es" in r_es.detected_languages
    assert r_es.session_id == r_hi.session_id

    # Switch to French in the SAME conversation
    r_fr = mgr.process_turn(
        "alice",
        "Bonjour, je veux le statut de ma commande ORD-101 merci.",
        session_id=r_hi.session_id,
        token=tokens["alice"],
    )
    assert "fr" in r_fr.detected_languages

    # Mixed-language (Tanglish + English)
    r_mix = mgr.process_turn(
        "alice",
        "Vanakkam, please check refund status for ORD-101",
        session_id=r_hi.session_id,
        token=tokens["alice"],
    )
    assert "ta-latn" in r_mix.detected_languages
    assert "en" in r_mix.detected_languages


def test_t6_02_exact_entity_preservation_under_spelling_errors_and_transliteration(task6_env):
    _, mgr, tokens, _ = task6_env

    r = mgr.process_turn(
        "alice",
        "Helo, my name is Priya Nair. Plz chck ordr ORD-AbC-9012, invoce INV-7788, SKU-X10, date 2026-03-01 at 14:30 heeeelp!",
        token=tokens["alice"],
    )
    assert r.entities["customer_name"] == "Priya Nair"
    assert r.entities["order_id"] == "ORD-AbC-9012"
    assert r.entities["invoice_id"] == "INV-7788"
    assert r.entities["product_code"] == "SKU-X10"
    assert r.entities["date"] == "2026-03-01"
    assert r.entities["time"] == "14:30"


def test_t6_03_ambiguous_input_requests_clarification(task6_env):
    _, mgr, tokens, _ = task6_env

    r = mgr.process_turn("alice", "xyzqwert???", token=tokens["alice"])
    assert r.awaiting_clarification is True
    assert r.clarification_question is not None


def test_t6_04_context_retention_10_messages_and_summary_updates(task6_env):
    _, mgr, tokens, clock_state = task6_env

    sid = None
    for i in range(8):  # 8 turns = 16 messages (customer + assistant) > 10-message window
        res = mgr.process_turn(
            "alice",
            f"Please check order ORD-{1000 + i} status.",
            session_id=sid,
            token=tokens["alice"],
            now=clock_state["now"] + timedelta(minutes=i),
        )
        sid = res.session_id

    assert res.context_message_count == 10
    assert "Prior turns:" in res.summary
    assert "ORD-1007" in res.summary


def test_t6_05_multiple_requests_and_corrected_information(task6_env):
    _, mgr, tokens, clock_state = task6_env

    # Multiple requests in one message
    r1 = mgr.process_turn(
        "alice",
        "Please check status of order ORD-2001 and also request a refund for SKU-55.",
        token=tokens["alice"],
        now=clock_state["now"],
    )
    intent_names = [i["intent"] for i in r1.intents]
    assert "order_status" in intent_names
    assert "refund_request" in intent_names
    assert r1.intents[0]["status"] == "answered"
    assert r1.intents[1]["status"] == "pending"

    # Explicit correction supersedes old order_id
    r2 = mgr.process_turn(
        "alice",
        "Sorry, I meant ORD-2002 instead of ORD-2001.",
        session_id=r1.session_id,
        token=tokens["alice"],
        now=clock_state["now"] + timedelta(minutes=2),
    )
    assert r2.entities["order_id"] == "ORD-2002"
    assert any(
        s["field"] == "order_id" and s["old_value"] == "ORD-2001" and s["new_value"] == "ORD-2002"
        for s in r2.superseded_entities
    )
    assert "ORD-2002" in r2.summary


def test_t6_06_simultaneous_session_isolation_and_authorization(task6_env):
    _, mgr, tokens, clock_state = task6_env

    r_alice = mgr.process_turn("alice", "Check order ORD-ALICE-1", token=tokens["alice"], now=clock_state["now"])
    r_bob = mgr.process_turn("bob", "Check order ORD-BOB-2", token=tokens["bob"], now=clock_state["now"])

    assert r_alice.session_id != r_bob.session_id
    assert r_alice.entities["order_id"] == "ORD-ALICE-1"
    assert r_bob.entities["order_id"] == "ORD-BOB-2"

    # Bob cannot restore or read Alice's session
    with pytest.raises(AuthorizationError):
        mgr.process_turn("bob", "Hello", session_id=r_alice.session_id, token=tokens["bob"])


def test_t6_07_session_expiry_30m_and_summary_restoration_24h_exact_boundaries(task6_env):
    _, mgr, tokens, clock_state = task6_env
    t0 = clock_state["now"]

    r1 = mgr.process_turn("alice", "Check order ORD-LIFE-1", token=tokens["alice"], now=t0)
    sid1 = r1.session_id

    # At 29m59s: session is still active (same session_id)
    r_29 = mgr.process_turn(
        "alice",
        "Any update on ORD-LIFE-1?",
        session_id=sid1,
        token=tokens["alice"],
        now=t0 + timedelta(minutes=29, seconds=59),
    )
    assert r_29.session_id == sid1
    assert r_29.session_expired_previous is False

    # Reset last activity at t1 = t0 + 29m59s; at exact +30m00s after t1, session expires
    # and enters 24h summary restoration window -> new session WITH restored summary!
    t1 = t0 + timedelta(minutes=29, seconds=59)
    t_exact_30 = t1 + timedelta(minutes=30)
    r_30 = mgr.process_turn(
        "alice",
        "Hello, I am back!",
        token=tokens["alice"],
        now=t_exact_30,
    )
    assert r_30.session_id != sid1
    assert r_30.session_expired_previous is True
    assert r_30.summary_restored is True
    assert r_30.entities["order_id"] == "ORD-LIFE-1"

    # Now let that session expire (+30m) and advance to exact +24h after expiry -> summary NOT restored!
    sid2 = r_30.session_id
    t_past_24h = t_exact_30 + timedelta(minutes=30, hours=24)
    r_after_24h = mgr.process_turn(
        "alice",
        "Hello again after a day!",
        token=tokens["alice"],
        now=t_past_24h,
    )
    assert r_after_24h.session_id != sid2
    assert r_after_24h.session_expired_previous is True
    assert r_after_24h.summary_restored is False
    assert "order_id" not in r_after_24h.entities


def test_t6_08_ui_chat_renders_without_raw_html_leaks(tmp_path: Path, monkeypatch):
    import shutil
    from streamlit.testing.v1 import AppTest
    from src.kb_pipeline import KnowledgeBasePipeline

    src = tmp_path / "dataset"
    src.mkdir()
    shutil.copy("dataset/dataset.csv", src / "dataset.csv")
    shutil.copy("dataset/eval_dataset.json", src / "eval_dataset.json")

    monkeypatch.setenv("KB_SOURCE_DIR", str(src))
    monkeypatch.setenv("KB_VERSIONS_DIR", str(tmp_path / "kb_versions"))
    monkeypatch.setenv("KB_QUARANTINE_DIR", str(tmp_path / "kb_quarantine"))
    monkeypatch.setenv("KB_STATE_DIR", str(tmp_path / "kb_state"))
    monkeypatch.setenv("TEMP_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("TICKET_DB_PATH", str(tmp_path / "kb_state" / "tickets.db"))
    monkeypatch.setenv("TICKET_SETTINGS_PATH", str(tmp_path / "kb_state" / "ticket_settings.json"))
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("GOOGLE_API_KEY", "")

    cfg = AppConfig()
    pipe = KnowledgeBasePipeline(cfg)
    res = pipe.run_update(now=datetime(2026, 1, 10, 2, 0, tzinfo=timezone.utc))
    pipe.activate_version(res.version_id, bypass_maintenance_window=True)

    main_py = Path(__file__).resolve().parent.parent / "src" / "main.py"
    at = AppTest.from_file(str(main_py), default_timeout=15).run()
    assert not at.exception, at.exception

    for q in [
        "Do you provide virtual internships?",
        "quantum aerospace propulsion blueprint",
        "xyzqwert???",
    ]:
        at.text_input[0].set_value(q)
        at.button[0].click().run()
        assert not at.exception, at.exception

    # Ensure no code blocks or markdown bodies leak raw HTML tags
    for code_block in at.code:
        assert "<span" not in code_block.value
        assert "<div>" not in code_block.value
        assert "</div>" not in code_block.value

    rendered_text = "\n".join(m.value for m in at.markdown)
    assert "Confidence " in rendered_text
    assert " ms" in rendered_text
    assert "Could you please clarify your message or preferred language?" in rendered_text
    # Ensure Support Assistant badge headers have zero leading indentation & no raw HTML in answer bodies
    assistant_headers = [m.value for m in at.markdown if "Support Assistant" in m.value]
    assert len(assistant_headers) == 3
    for hdr in assistant_headers:
        assert "\n" not in hdr.strip()
    all_text = "\n".join(m.value for m in at.markdown)
    assert "Yes" in all_text
    assert "I don't know." in all_text

