"""Configuration loader for the Internshala HITL automation pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings loaded from environment variables."""

    gemini_api_key: str
    target_domain: str
    internshala_filter_url: str
    min_duration_months: int = 3
    paid_only: bool = True
    batch_application_cap: int = 10
    batch_cooldown_hours: int = 2
    max_batches_per_day: int = 5
    daily_application_cap: int = 50
    min_match_score: int = 45
    min_action_delay_sec: float = 8.0
    max_action_delay_sec: float = 22.0
    gemini_model: str = "gemini-2.5-flash"
    db_path: Path = BASE_DIR / "applications.db"
    csv_path: Path = BASE_DIR / "applications.csv"
    resume_path: Path = BASE_DIR / "resume_profile.md"
    user_data_dir: Path = BASE_DIR / "playwright_profile"

    def validate_for_runtime(self) -> None:
        """Validate required secrets and profile files before running the bot."""
        if not self.gemini_api_key or self.gemini_api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing in .env. Please add your Gemini API key."
            )
        if not self.internshala_filter_url.startswith("http"):
            raise ValueError(
                "INTERNSHALA_FILTER_URL must be a valid http(s) URL in .env."
            )
        if not self.resume_path.exists():
            raise FileNotFoundError(
                f"Resume profile not found at {self.resume_path}."
            )


def load_settings(env_path: Path | None = None) -> Settings:
    """Load settings from `.env` (or a custom env file) and environment variables."""
    target_env = env_path or (BASE_DIR / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        target_domain=os.getenv(
            "TARGET_DOMAIN",
            "Entry-Level Data Science, Machine Learning, AI & Data Analytics (3+ Months, Paid Only)",
        ).strip(),
        internshala_filter_url=os.getenv(
            "INTERNSHALA_FILTER_URL",
            "https://internshala.com/internships/data-science,artificial-intelligence,machine-learning-internship/",
        ).strip(),
        min_duration_months=_parse_int(os.getenv("MIN_DURATION_MONTHS"), 3),
        paid_only=_parse_bool(os.getenv("PAID_ONLY"), True),
        batch_application_cap=_parse_int(os.getenv("BATCH_APPLICATION_CAP"), 10),
        batch_cooldown_hours=_parse_int(os.getenv("BATCH_COOLDOWN_HOURS"), 2),
        max_batches_per_day=_parse_int(os.getenv("MAX_BATCHES_PER_DAY"), 5),
        daily_application_cap=_parse_int(os.getenv("DAILY_APPLICATION_CAP"), 50),
        min_match_score=_parse_int(os.getenv("MIN_MATCH_SCORE"), 45),
    )
