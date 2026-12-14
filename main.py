"""CLI entry point for the Internshala HITL automation pipeline."""

from __future__ import annotations

import logging
import sys

from browser_bot import run_browser_pipeline
from config import load_settings
from database import ApplicationDatabase
from evaluator import InternshipEvaluator


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    """Run the Internshala HITL internship application pipeline."""
    _configure_logging()
    logger = logging.getLogger(__name__)

    settings = load_settings()
    try:
        settings.validate_for_runtime()
    except (ValueError, FileNotFoundError) as exc:
        logger.error("Configuration error: %s", exc)
        return 1

    db = ApplicationDatabase(settings.db_path, csv_path=settings.csv_path)
    db.init_db()
    db.export_csv()

    recent_submitted = db.count_recent_applications(hours=24, statuses=("SUBMITTED",))
    if recent_submitted >= settings.daily_application_cap:
        logger.warning(
            "Daily cap reached (%d/%d submitted in last 24h). Exiting safely.",
            recent_submitted,
            settings.daily_application_cap,
        )
        return 0

    resume_profile = settings.resume_path.read_text(encoding="utf-8")
    evaluator = InternshipEvaluator(
        api_key=settings.gemini_api_key,
        resume_profile=resume_profile,
        target_domain=settings.target_domain,
        model=settings.gemini_model,
        min_match_score=settings.min_match_score,
        min_duration_months=settings.min_duration_months,
        paid_only=settings.paid_only,
    )

    logger.info(
        "Starting pipeline | Cap: %d/%d in 24h | Min score: %d | Paid only: %s | Min duration: %dm",
        recent_submitted,
        settings.daily_application_cap,
        settings.min_match_score,
        settings.paid_only,
        settings.min_duration_months,
    )

    run_stats = run_browser_pipeline(settings=settings, db=db, evaluator=evaluator)
    totals = db.get_summary_counts()

    print("\n--- Run Summary ---")
    print(f"This run : evaluated={run_stats['evaluated']}, skipped={run_stats['skipped']}, "
          f"drafted={run_stats['drafted']}, submitted={run_stats['submitted']}")
    print(f"All-time : total={totals['TOTAL']}, submitted={totals['SUBMITTED']}, "
          f"drafted={totals['DRAFTED']}, skipped={totals['SKIPPED']}")
    print(f"CSV log  : {settings.csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
