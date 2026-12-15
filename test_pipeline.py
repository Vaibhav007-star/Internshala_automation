"""Unit tests for the Internshala HITL automation pipeline."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from browser_bot import _build_page_url, _wait_for_manual_submission
from config import load_settings
from database import ApplicationDatabase
from evaluator import EvaluationSchema, InternshipEvaluator, JobPosting


class _FakeModels:
    """Mock for `google.genai.Client.models`."""

    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        text = self._payloads.pop(0) if self._payloads else "{}"
        return SimpleNamespace(text=text)


class _FakeGenAIClient:
    """Mock for `google.genai.Client`."""

    def __init__(self, payloads: list[str]) -> None:
        self.models = _FakeModels(payloads)


def _sample_job(
    internship_id: str = "INT-1001",
    stipend_text: str = "Rs. 15,000 /month",
    duration_text: str = "6 Months",
) -> JobPosting:
    return JobPosting(
        internship_id=internship_id,
        company="Acme AI Labs",
        role="Data Science Intern",
        url="https://internshala.com/internship/detail/acme-ai-1001",
        stipend_text=stipend_text,
        duration_text=duration_text,
        location_text="Delhi NCR (Hybrid)",
        description=(
            "Looking for a Data Science Intern skilled in Python, SQL, scikit-learn, "
            "LightGBM, SHAP explainability, and LangGraph RAG pipelines."
        ),
    )


def test_sqlite_deduplication(tmp_path: Path) -> None:
    """Verify internship_id deduplication and status updates in SQLite."""
    db = ApplicationDatabase(tmp_path / "test_apps.db")
    db.init_db()

    assert db.is_already_processed("INT-1001") is False

    db.record_application(
        internship_id="INT-1001",
        company="Acme AI Labs",
        role="Data Science Intern",
        url="https://internshala.com/internship/detail/acme-ai-1001",
        match_score=88,
        reasoning="Strong Python, LightGBM, and SHAP overlap.",
        status="DRAFTED",
    )
    assert db.is_already_processed("INT-1001") is True

    db.update_status("INT-1001", "SUBMITTED")
    counts = db.get_summary_counts()
    assert counts["SUBMITTED"] == 1
    assert counts["DRAFTED"] == 0
    assert counts["TOTAL"] == 1


def test_daily_rate_limit_enforcement(tmp_path: Path) -> None:
    """Verify 10-per-24h cap counts recent SUBMITTED rows and ignores >24h rows."""
    db = ApplicationDatabase(tmp_path / "test_cap.db")
    db.init_db()

    now = datetime.now(timezone.utc)
    old_ts = (now - timedelta(hours=26)).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent_ts = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Seed 5 old SUBMITTED records (>24h ago) -> should NOT trigger cap
    for idx in range(5):
        db.record_application(
            internship_id=f"OLD-{idx}",
            company="Old Corp",
            role="ML Intern",
            url=f"https://internshala.com/old-{idx}",
            match_score=80,
            reasoning="Old run",
            status="SUBMITTED",
            created_at=old_ts,
        )

    # Seed 9 recent SUBMITTED + 3 SKIPPED -> still below cap of 10
    for idx in range(9):
        db.record_application(
            internship_id=f"REC-{idx}",
            company="Recent Corp",
            role="Data Analyst Intern",
            url=f"https://internshala.com/rec-{idx}",
            match_score=85,
            reasoning="Good match",
            status="SUBMITTED",
            created_at=recent_ts,
        )
    for idx in range(3):
        db.record_application(
            internship_id=f"SKIP-{idx}",
            company="Skip Corp",
            role="Sales Intern",
            url=f"https://internshala.com/skip-{idx}",
            match_score=20,
            reasoning="Low match",
            status="SKIPPED",
            created_at=recent_ts,
        )

    assert db.count_recent_applications(hours=24) == 9
    assert db.is_daily_cap_reached(cap=10) is False

    # 10th recent SUBMITTED record triggers the hard cap
    db.record_application(
        internship_id="REC-9",
        company="Recent Corp",
        role="AI Intern",
        url="https://internshala.com/rec-9",
        match_score=90,
        reasoning="Great match",
        status="SUBMITTED",
        created_at=recent_ts,
    )
    assert db.count_recent_applications(hours=24) == 10
    assert db.is_daily_cap_reached(cap=10) is True


def test_evaluator_json_schema_and_thresholds() -> None:
    """Verify structured JSON parsing and deterministic >= 75 threshold enforcement."""
    low_payload = json.dumps(
        {
            "match_score": 68,
            "should_apply": True,  # Intentionally mismatched to verify override
            "is_paid_confirmed": True,
            "duration_months_detected": 6,
            "reasoning": "Missing production Spark experience.",
            "missing_skills": ["Apache Spark"],
        }
    )
    high_payload = json.dumps(
        {
            "match_score": 86,
            "should_apply": True,
            "is_paid_confirmed": True,
            "duration_months_detected": 6,
            "reasoning": "Matches LightGBM, SHAP, and LangGraph RAG experience.",
            "missing_skills": [],
        }
    )

    fake_client = _FakeGenAIClient([low_payload, high_payload])
    evaluator = InternshipEvaluator(
        api_key="test-key",
        resume_profile="Vaibhav Lohchab - LightGBM, SHAP, LangGraph, FAISS",
        target_domain="Data Science & AI",
        client=fake_client,
    )

    low_res = evaluator.evaluate_job(_sample_job("INT-LOW"))
    assert isinstance(low_res, EvaluationSchema)
    assert low_res.match_score == 68
    assert low_res.should_apply is False

    high_res = evaluator.evaluate_job(_sample_job("INT-HIGH"))
    assert high_res.match_score == 86
    assert high_res.should_apply is True


def test_evaluator_hard_filters_without_llm_call() -> None:
    """Verify unpaid and <3-month internships are rejected before calling Gemini."""
    fake_client = _FakeGenAIClient([])
    evaluator = InternshipEvaluator(
        api_key="test-key",
        resume_profile="Vaibhav Lohchab",
        target_domain="Data Science & AI",
        min_duration_months=3,
        paid_only=True,
        client=fake_client,
    )

    unpaid_res = evaluator.evaluate_job(_sample_job("INT-UNPAID", stipend_text="Unpaid"))
    assert unpaid_res.should_apply is False
    assert unpaid_res.is_paid_confirmed is False

    short_res = evaluator.evaluate_job(_sample_job("INT-SHORT", duration_text="2 Months"))
    assert short_res.should_apply is False
    assert short_res.duration_months_detected == 2
    assert len(fake_client.models.calls) == 0


def test_screening_answers_word_limit() -> None:
    """Verify generated screening answers are parsed and capped under 90 words."""
    long_answer = " ".join(["python"] * 120)
    payload = json.dumps(
        {
            "answers": [
                {
                    "question": "Why should we hire you?",
                    "answer": long_answer,
                }
            ]
        }
    )
    fake_client = _FakeGenAIClient([payload])
    evaluator = InternshipEvaluator(
        api_key="test-key",
        resume_profile="Vaibhav Lohchab",
        target_domain="Data Science & AI",
        client=fake_client,
    )

    answers = evaluator.draft_screening_answers(
        _sample_job(), ["Why should we hire you?"]
    )
    assert len(answers) == 1
    assert len(answers[0].answer.split()) < 90


def test_load_settings_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify config.py loads expected defaults when optional env vars are omitted."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=demo-key\n"
        "TARGET_DOMAIN=Data Science\n"
        "INTERNSHALA_FILTER_URL=https://internshala.com/internships/\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TARGET_DOMAIN", raising=False)
    monkeypatch.delenv("INTERNSHALA_FILTER_URL", raising=False)

    settings = load_settings(env_path=env_file)
    assert settings.gemini_api_key == "demo-key"
    assert settings.batch_application_cap == 10
    assert settings.batch_cooldown_hours == 2
    assert settings.max_batches_per_day == 5
    assert settings.daily_application_cap == 50
    assert settings.min_match_score == 45
    assert settings.min_duration_months == 3
    assert settings.paid_only is True


def test_batch_cooldown_enforcement(tmp_path: Path) -> None:
    """Verify 10-per-batch limit with 2-hour cooldown and 50-per-day ceiling."""
    db = ApplicationDatabase(tmp_path / "test_batch.db")
    db.init_db()

    now = datetime.now(timezone.utc)
    three_hours_ago = (now - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    thirty_mins_ago = (now - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Batch 1 (3 hours ago, outside 2h cooldown) -> does NOT block a new batch
    for idx in range(10):
        db.record_application(
            internship_id=f"B1-{idx}",
            company="Batch1 Corp",
            role="AI Intern",
            url=f"https://internshala.com/b1-{idx}",
            match_score=80,
            reasoning="Good",
            status="SUBMITTED",
            created_at=three_hours_ago,
        )

    assert db.is_batch_cap_reached(batch_cap=10, cooldown_hours=2) is False
    assert db.is_daily_cap_reached(cap=50) is False

    # Batch 2 (30 mins ago, inside 2h cooldown) -> blocks until 2h passes
    for idx in range(10):
        db.record_application(
            internship_id=f"B2-{idx}",
            company="Batch2 Corp",
            role="Data Intern",
            url=f"https://internshala.com/b2-{idx}",
            match_score=82,
            reasoning="Good",
            status="SUBMITTED",
            created_at=thirty_mins_ago,
        )

    assert db.is_batch_cap_reached(batch_cap=10, cooldown_hours=2) is True
    assert db.count_recent_applications(hours=24) == 20
    assert db.is_daily_cap_reached(cap=50) is False


def test_csv_export_columns_and_sync(tmp_path: Path) -> None:
    """Verify applications.csv is automatically updated with company, payout, duration, type, and sent."""
    db_path = tmp_path / "test_apps.db"
    csv_path = tmp_path / "applications.csv"
    db = ApplicationDatabase(db_path, csv_path=csv_path)
    db.init_db()

    db.record_application(
        internship_id="INT-201",
        company="Nexaora",
        role="Data Science Intern",
        url="https://internshala.com/internship/detail/nexaora-201",
        match_score=95,
        reasoning="Strong fit",
        status="DRAFTED",
        payout="Rs. 15,000 /month",
        duration="6 Months",
        opportunity_type="Internship",
    )
    db.update_status("INT-201", "SUBMITTED")

    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 1
    row = rows[0]
    assert row["company"] == "Nexaora"
    assert row["role"] == "Data Science Intern"
    assert row["opportunity_type"] == "Internship"
    assert row["payout"] == "Rs. 15,000 /month"
    assert row["duration"] == "6 Months"
    assert row["sent"] == "Yes"
    assert row["status"] == "SUBMITTED"


def test_wait_for_manual_submission_detects_confirmation() -> None:
    """Verify _wait_for_manual_submission detects Internshala submission confirmation."""

    class _FakePage:
        def __init__(self, url: str, body: str) -> None:
            self.url = url
            self._body = body

        def is_closed(self) -> bool:
            return False

        def locator(self, _selector: str) -> SimpleNamespace:
            body = self._body
            return SimpleNamespace(
                count=lambda: 1,
                first=SimpleNamespace(inner_text=lambda timeout=1000: body),
            )

    submitted_page = _FakePage(
        "https://internshala.com/application/form/123",
        "Your application has been submitted successfully!",
    )
    assert _wait_for_manual_submission(submitted_page, timeout_sec=2) is True  # type: ignore[arg-type]

    skipped_page = _FakePage(
        "https://internshala.com/internships/data-science-internship/",
        "338 Total Internships",
    )
    assert _wait_for_manual_submission(skipped_page, timeout_sec=2) is False  # type: ignore[arg-type]


def test_build_page_url() -> None:
    """Verify multi-page Internshala URL construction."""
    base = "https://internshala.com/internships/data-science-internship/"
    assert _build_page_url(base, 1) == base
    assert _build_page_url(base, 2) == f"{base}page-2/"
    assert _build_page_url(f"{base}page-2/", 3) == f"{base}page-3/"
