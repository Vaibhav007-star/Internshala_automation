"""Playwright HITL orchestrator for Internshala with strict anti-ban invariants."""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Any

from playwright.sync_api import BrowserContext, Page, sync_playwright

from config import Settings
from database import ApplicationDatabase
from evaluator import (
    InternshipEvaluator,
    JobPosting,
    _is_unpaid_text,
    _parse_duration_months,
)

logger = logging.getLogger(__name__)


def _apply_stealth(page: Page) -> None:
    """Apply playwright-stealth across supported library versions."""
    try:
        from playwright_stealth import stealth_sync  # type: ignore[import-untyped]

        stealth_sync(page)
        return
    except ImportError:
        pass

    try:
        from playwright_stealth import Stealth  # type: ignore[import-untyped]

        Stealth().apply_stealth_sync(page)
        return
    except ImportError as exc:
        raise RuntimeError(
            "playwright-stealth is required. Install it via `pip install playwright-stealth`."
        ) from exc


def _human_delay(settings: Settings, label: str = "page action") -> None:
    """Sleep for a randomized human-like interval between 8 and 22 seconds."""
    delay = random.uniform(settings.min_action_delay_sec, settings.max_action_delay_sec)
    logger.info("Waiting %.1fs before %s...", delay, label)
    time.sleep(delay)


def _type_like_human(page: Page, selector: str, text: str) -> None:
    """Click an input/textarea and type text with randomized keystroke delays."""
    locator = page.locator(selector).first
    locator.click()
    locator.fill("")
    for char in text:
        locator.type(char, delay=random.randint(35, 95))


def _pause_if_blocked(page: Page) -> None:
    """Detect login walls or CAPTCHAs and pause for manual user completion."""
    while True:
        current_url = page.url.lower()
        body_text = (page.locator("body").inner_text(timeout=3000) or "").lower()

        is_login_wall = (
            "/login" in current_url
            or "login / sign up" in body_text
            or "student login" in body_text
        )
        is_captcha = (
            "captcha" in body_text
            or "verify you are human" in body_text
            or page.locator("iframe[src*='recaptcha'], iframe[src*='turnstile']").count() > 0
        )

        if not (is_login_wall or is_captcha):
            return

        reason = "CAPTCHA / human verification" if is_captcha else "Internshala login wall"
        print(f"\n[ACTION REQUIRED] Detected {reason} at: {page.url}")
        print("Please complete it manually in the open Chromium window.")
        input("Press Enter here once you have completed it and the page is ready...")
        time.sleep(2.0)


def _safe_inner_text(locator: Any, timeout_ms: int = 2000) -> str:
    """Safely extract inner_text without throwing or hanging on missing elements."""
    try:
        if locator.count() == 0:
            return ""
        return (locator.first.inner_text(timeout=timeout_ms) or "").strip()
    except Exception:
        return ""


def _extract_listing_cards(page: Page) -> list[dict[str, str]]:
    """Scrape basic internship metadata from the current Internshala search page."""
    cards = page.locator(".individual_internship")
    count = cards.count()
    results: list[dict[str, str]] = []

    for idx in range(count):
        card = cards.nth(idx)
        internship_id = (
            card.get_attribute("internshipid")
            or card.get_attribute("data-internship_id")
            or ""
        ).strip()
        if not internship_id:
            continue

        role = _safe_inner_text(
            card.locator(".job-internship-name, h3.heading_4_5, .profile")
        ).splitlines()[0].strip() if _safe_inner_text(
            card.locator(".job-internship-name, h3.heading_4_5, .profile")
        ) else ""
        raw_company = _safe_inner_text(card.locator(".company-name, .company_name"))
        company = raw_company.splitlines()[0].strip() if raw_company else ""
        link_el = card.locator("a.view_detail_button, .job-internship-name a, a[href*='/internship/detail/']").first
        href = (link_el.get_attribute("href") or "").strip() if link_el.count() > 0 else ""
        url = f"https://internshala.com{href}" if href.startswith("/") else href
        if not url or not role:
            continue

        card_text = _safe_inner_text(card)
        stipend_text = _safe_inner_text(card.locator(".stipend"))
        if not stipend_text:
            stipend_match = re.search(r"(₹[\d,\s\-–]+(?:/\s*month)?|Unpaid)", card_text, re.IGNORECASE)
            stipend_text = stipend_match.group(1).strip() if stipend_match else ""

        duration_text = _safe_inner_text(card.locator(".ic-16-calendar + span, .ic-16-calendar ~ span"))
        if not duration_text:
            dur_match = re.search(r"\b(\d+\s*Months?)\b", card_text, re.IGNORECASE)
            duration_text = dur_match.group(1).strip() if dur_match else ""

        location_text = _safe_inner_text(card.locator(".location_link, #location_names, .locations"))

        results.append(
            {
                "internship_id": internship_id,
                "role": role,
                "company": company,
                "url": url,
                "stipend_text": stipend_text,
                "duration_text": duration_text,
                "location_text": location_text,
            }
        )

    return results


def _scrape_full_jd(page: Page, card_meta: dict[str, str]) -> JobPosting:
    """Navigate to a single internship page and extract the full job description."""
    try:
        page.goto(card_meta["url"], wait_until="domcontentloaded", timeout=30000)
    except Exception as exc:
        if "interrupted by another navigation" in str(exc).lower():
            time.sleep(2.0)
            page.goto(card_meta["url"], wait_until="domcontentloaded", timeout=30000)
        else:
            raise
    _pause_if_blocked(page)

    description = ""
    jd_locator = page.locator(".internship_details, .detail_view")
    if jd_locator.count() > 0:
        description = jd_locator.first.inner_text().strip()

    return JobPosting(
        internship_id=card_meta["internship_id"],
        company=card_meta["company"],
        role=card_meta["role"],
        url=card_meta["url"],
        stipend_text=card_meta["stipend_text"],
        duration_text=card_meta["duration_text"],
        location_text=card_meta["location_text"],
        description=description,
    )


def _extract_screening_questions(page: Page) -> list[tuple[str, str]]:
    """Extract all visible screening question textareas in form order."""
    questions: list[tuple[str, str]] = []
    textareas = page.locator("textarea:visible")
    count = textareas.count()

    for idx in range(count):
        ta = textareas.nth(idx)
        ta_id = (ta.get_attribute("id") or "").strip()
        ta_name = (ta.get_attribute("name") or "").strip()

        if ta_id:
            selector = f"#{ta_id}"
        elif ta_name:
            selector = f"textarea[name='{ta_name}']"
        else:
            selector = f"textarea:visible >> nth={idx}"

        q_text = ""
        if ta_id:
            q_text = _safe_inner_text(page.locator(f"label[for='{ta_id}']"))
        if not q_text:
            parent_block = ta.locator(
                "xpath=ancestor::*[contains(@class,'form-group') or "
                "contains(@class,'question') or contains(@class,'assessment')][1]"
            )
            q_text = _safe_inner_text(
                parent_block.locator(".question_heading, label, p, h4, h5")
            )
        if not q_text:
            q_text = (
                ta.get_attribute("placeholder")
                or ta.get_attribute("aria-label")
                or f"Screening Question {idx + 1}"
            ).strip()

        questions.append((q_text, selector))
    return questions


def _build_page_url(base_url: str, page_num: int) -> str:
    """Build Internshala paginated search URL (page 1 uses base_url, page 2+ appends /page-N/)."""
    cleaned = re.sub(r"/page-\d+/?$", "/", base_url.strip())
    if not cleaned.endswith("/"):
        cleaned += "/"
    if page_num <= 1:
        return cleaned
    return f"{cleaned}page-{page_num}/"


def _wait_for_manual_submission(page: Page, timeout_sec: int = 300) -> bool:
    """Poll the browser until the user submits the form or navigates away.

    Returns True if submission confirmation is detected, False otherwise.
    """
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if page.is_closed():
            return False
        current_url = page.url.lower()
        if any(token in current_url for token in ("/application/success", "/student/applications")):
            return True

        body_text = _safe_inner_text(page.locator("body"), timeout_ms=1000).lower()
        if any(
            phrase in body_text
            for phrase in (
                "your application has been submitted",
                "application submitted",
                "successfully applied",
            )
        ):
            return True

        # If user navigated back to the search/listings page without submitting, move on.
        if "/internships/" in current_url and "/internship/detail/" not in current_url:
            return False

        time.sleep(1.0)
    return False


def run_browser_pipeline(
    settings: Settings,
    db: ApplicationDatabase,
    evaluator: InternshipEvaluator,
) -> dict[str, int]:
    """Execute the visible, stealth HITL application pipeline."""
    settings.user_data_dir.mkdir(parents=True, exist_ok=True)
    run_stats: dict[str, int] = {"evaluated": 0, "skipped": 0, "drafted": 0, "submitted": 0}

    with sync_playwright() as playwright:
        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(settings.user_data_dir),
            "headless": False,  # Strict invariant: never run headless
            "slow_mo": 120,
            "viewport": {"width": 1366, "height": 768},
            "ignore_default_args": ["--enable-automation", "--no-sandbox"],
        }
        try:
            context: BrowserContext = playwright.chromium.launch_persistent_context(
                channel="chrome",
                **launch_kwargs,
            )
        except Exception as exc:
            logger.warning("System Chrome channel unavailable (%s); falling back to Chromium.", exc)
            context = playwright.chromium.launch_persistent_context(**launch_kwargs)
        try:
            page = context.pages[0] if context.pages else context.new_page()
            _apply_stealth(page)

            max_pages = 15
            stop_batch = False
            for page_num in range(1, max_pages + 1):
                if stop_batch:
                    break

                page_url = _build_page_url(settings.internshala_filter_url, page_num)
                if page_num > 1:
                    _human_delay(settings, f"loading search page {page_num}")

                logger.info("Navigating to page %d: %s", page_num, page_url)
                page.goto(page_url, wait_until="domcontentloaded", timeout=30000)
                _pause_if_blocked(page)

                cards = _extract_listing_cards(page)
                logger.info("Found %d internship cards on page %d.", len(cards), page_num)
                if not cards:
                    logger.info("No more internship cards found on page %d. Stopping.", page_num)
                    break

                for card in cards:
                    if run_stats["submitted"] >= settings.batch_application_cap:
                        logger.warning(
                            "Batch cap of %d submissions reached. Wait %dh before next batch.",
                            settings.batch_application_cap,
                            settings.batch_cooldown_hours,
                        )
                        stop_batch = True
                        break
                    if db.is_batch_cap_reached(
                        batch_cap=settings.batch_application_cap,
                        cooldown_hours=settings.batch_cooldown_hours,
                    ):
                        logger.warning(
                            "Batch cooldown active (%d submitted in last %dh). Stopping.",
                            settings.batch_application_cap,
                            settings.batch_cooldown_hours,
                        )
                        stop_batch = True
                        break
                    if db.is_daily_cap_reached(cap=settings.daily_application_cap):
                        logger.warning(
                            "Daily cap of %d applications (%d batches) in 24h reached. Stopping.",
                            settings.daily_application_cap,
                            settings.max_batches_per_day,
                        )
                        stop_batch = True
                        break

                    internship_id = card["internship_id"]
                    if db.is_already_processed(internship_id):
                        logger.info("Skipping already-processed ID %s (%s).", internship_id, card["role"])
                        continue

                    opportunity_type = "Job" if "/job/" in card["url"].lower() else "Internship"

                    # Fast-skip unpaid or under-duration cards before sleeping/navigating
                    if settings.paid_only and _is_unpaid_text(card["stipend_text"]):
                        reason = f"Rejected on card pre-filter: unpaid ({card['stipend_text']})."
                        logger.info("Fast-skipping %s @ %s | %s", card["role"], card["company"], reason)
                        db.record_application(
                            internship_id=internship_id,
                            company=card["company"],
                            role=card["role"],
                            url=card["url"],
                            match_score=0,
                            reasoning=reason,
                            status="SKIPPED",
                            payout=card["stipend_text"],
                            duration=card["duration_text"],
                            opportunity_type=opportunity_type,
                        )
                        run_stats["skipped"] += 1
                        continue

                    card_months = _parse_duration_months(card["duration_text"])
                    if card_months is not None and card_months < settings.min_duration_months:
                        reason = (
                            f"Rejected on card pre-filter: duration {card_months}m "
                            f"< {settings.min_duration_months}m."
                        )
                        logger.info("Fast-skipping %s @ %s | %s", card["role"], card["company"], reason)
                        db.record_application(
                            internship_id=internship_id,
                            company=card["company"],
                            role=card["role"],
                            url=card["url"],
                            match_score=0,
                            reasoning=reason,
                            status="SKIPPED",
                            payout=card["stipend_text"],
                            duration=card["duration_text"],
                            opportunity_type=opportunity_type,
                        )
                        run_stats["skipped"] += 1
                        continue

                    _human_delay(settings, f"opening {card['company']} - {card['role']}")
                    job = _scrape_full_jd(page, card)

                    try:
                        evaluation = evaluator.evaluate_job(job)
                    except Exception as exc:
                        logger.warning(
                            "Gemini evaluation failed for %s @ %s (%s); skipping for now.",
                            job.role,
                            job.company,
                            exc,
                        )
                        continue
                    run_stats["evaluated"] += 1
                    logger.info(
                        "Evaluated %s @ %s -> score=%d, apply=%s | %s",
                        job.role,
                        job.company,
                        evaluation.match_score,
                        evaluation.should_apply,
                        evaluation.reasoning,
                    )

                    if not evaluation.should_apply:
                        db.record_application(
                            internship_id=job.internship_id,
                            company=job.company,
                            role=job.role,
                            url=job.url,
                            match_score=evaluation.match_score,
                            reasoning=evaluation.reasoning,
                            status="SKIPPED",
                            payout=job.stipend_text,
                            duration=job.duration_text,
                            opportunity_type=opportunity_type,
                        )
                        run_stats["skipped"] += 1
                        continue

                    _human_delay(settings, "clicking Apply Now")
                    apply_btn = page.locator(
                        "#apply_now_button, a:has-text('Apply now'), button:has-text('Apply now')"
                    ).first
                    if apply_btn.count() == 0:
                        logger.warning("Apply button not found for %s; skipping.", job.url)
                        continue
                    apply_btn.click()
                    page.wait_for_load_state("domcontentloaded", timeout=15000)
                    time.sleep(1.5)
                    _pause_if_blocked(page)

                    # Internshala often shows a Resume Preview step with "Proceed to application"
                    proceed_btn = page.locator(
                        "#continue_button, button:has-text('Proceed to application'), a:has-text('Proceed to application')"
                    ).first
                    if proceed_btn.count() > 0 and proceed_btn.is_visible():
                        proceed_btn.click()
                        page.wait_for_load_state("domcontentloaded", timeout=15000)
                        time.sleep(1.5)
                        _pause_if_blocked(page)

                    question_pairs = _extract_screening_questions(page)
                    drafted_answers = []
                    if question_pairs:
                        logger.info(
                            "Found %d screening question(s). Generating grounded Gemini answers...",
                            len(question_pairs),
                        )
                        drafted_answers = evaluator.draft_screening_answers(
                            job, [q for q, _ in question_pairs]
                        )
                        for (_, selector), item in zip(question_pairs, drafted_answers):
                            _type_like_human(page, selector, item.answer)

                    # Scroll the final Submit button into view for easy manual review/click
                    submit_btn = page.locator(
                        "#submit, button[type='submit']:has-text('Submit'), input[type='submit']"
                    ).first
                    if submit_btn.count() > 0:
                        try:
                            submit_btn.scroll_into_view_if_needed(timeout=2000)
                        except Exception:
                            pass

                    db.record_application(
                        internship_id=job.internship_id,
                        company=job.company,
                        role=job.role,
                        url=job.url,
                        match_score=evaluation.match_score,
                        reasoning=evaluation.reasoning,
                        status="DRAFTED",
                        payout=job.stipend_text,
                        duration=job.duration_text,
                        opportunity_type=opportunity_type,
                    )
                    run_stats["drafted"] += 1

                    # Strict HITL invariant: NEVER auto-click final Submit
                    print("\n" + "=" * 60)
                    print("[HITL REVIEW] Ready for manual submission:")
                    print(f"  Role   : {job.role}")
                    print(f"  Company: {job.company}")
                    print(f"  Score  : {evaluation.match_score}/100")
                    if drafted_answers:
                        print("\n  Drafted Screening Answers (filled in browser):")
                        for i, item in enumerate(drafted_answers, start=1):
                            wc = len(item.answer.split())
                            print(f"  Q{i}: {item.question}")
                            print(f"  A{i} ({wc} words): {item.answer}\n")
                    else:
                        print("  (No text screening questions detected on form.)")
                    print("Review the form in Chrome and click SUBMIT manually.")
                    print("Waiting automatically for submission (no terminal input needed)...")
                    print("=" * 60)
                    if _wait_for_manual_submission(page):
                        db.update_status(job.internship_id, "SUBMITTED")
                        run_stats["submitted"] += 1
                        logger.info("Detected manual submission -> Marked %s as SUBMITTED.", job.internship_id)
                    else:
                        logger.info("Submission not detected (skipped or timed out); left %s as DRAFTED.", job.internship_id)

        finally:
            context.close()

    return run_stats
