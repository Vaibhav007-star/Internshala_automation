"""Gemini-powered JD evaluator and screening-question answer generator."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field


class EvaluationSchema(BaseModel):
    """Structured JSON output for JD relevance scoring."""

    match_score: int = Field(ge=0, le=100)
    should_apply: bool
    is_paid_confirmed: bool
    duration_months_detected: int | None = None
    reasoning: str
    missing_skills: list[str] = Field(default_factory=list)


class ScreeningAnswerItem(BaseModel):
    """Single screening question and its concise grounded answer."""

    question: str
    answer: str


class ScreeningAnswersSchema(BaseModel):
    """Structured JSON output for all screening questions in an application form."""

    answers: list[ScreeningAnswerItem]


@dataclass(frozen=True)
class JobPosting:
    """Scraped internship details passed to the evaluator."""

    internship_id: str
    company: str
    role: str
    url: str
    stipend_text: str
    duration_text: str
    location_text: str
    description: str


def _parse_duration_months(duration_text: str) -> int | None:
    """Extract numeric duration in months from text like '3 Months' or '6 months'."""
    match = re.search(r"(\d+)\s*month", duration_text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _is_unpaid_text(stipend_text: str) -> bool:
    """Detect explicitly unpaid internships from stipend text."""
    lowered = stipend_text.strip().lower()
    return "unpaid" in lowered or lowered == "0" or lowered == "rs. 0"


def _enforce_word_limit(text: str, max_words: int = 89) -> str:
    """Ensure generated screening answers stay strictly under 90 words."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    truncated = " ".join(words[:max_words]).rstrip(",;:")
    if not truncated.endswith((".", "!", "?")):
        truncated += "."
    return truncated


class InternshipEvaluator:
    """Evaluates JDs and drafts screening answers using `gemini-2.5-flash`."""

    def __init__(
        self,
        api_key: str,
        resume_profile: str,
        target_domain: str,
        model: str = "gemini-2.5-flash",
        min_match_score: int = 75,
        min_duration_months: int = 3,
        paid_only: bool = True,
        client: Any | None = None,
    ) -> None:
        self.resume_profile = resume_profile
        self.target_domain = target_domain
        self.model = model
        self.min_match_score = min_match_score
        self.min_duration_months = min_duration_months
        self.paid_only = paid_only
        self._client = client if client is not None else genai.Client(api_key=api_key)

    def _generate_with_retry(
        self,
        prompt: str,
        response_schema: type[BaseModel],
        temperature: float,
        max_attempts: int = 3,
    ) -> str:
        """Call Gemini with backoff on transient 503/429 server spikes."""
        for attempt in range(1, max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                )
                return response.text or "{}"
            except genai_errors.APIError as exc:
                if attempt == max_attempts or exc.code not in {429, 500, 503, 504}:
                    raise
                time.sleep(5 * attempt)
        return "{}"

    def _hard_filter_rejection(self, job: JobPosting) -> EvaluationSchema | None:
        """Apply deterministic hard filters before spending an LLM call."""
        if self.paid_only and _is_unpaid_text(job.stipend_text):
            return EvaluationSchema(
                match_score=0,
                should_apply=False,
                is_paid_confirmed=False,
                duration_months_detected=_parse_duration_months(job.duration_text),
                reasoning=f"Rejected by hard filter: unpaid stipend ({job.stipend_text}).",
                missing_skills=[],
            )

        months = _parse_duration_months(job.duration_text)
        if months is not None and months < self.min_duration_months:
            return EvaluationSchema(
                match_score=0,
                should_apply=False,
                is_paid_confirmed=not _is_unpaid_text(job.stipend_text),
                duration_months_detected=months,
                reasoning=(
                    f"Rejected by hard filter: duration {months} months "
                    f"is below {self.min_duration_months} months."
                ),
                missing_skills=[],
            )
        return None

    def evaluate_job(self, job: JobPosting) -> EvaluationSchema:
        """Score a job description from 0-100 against resume_profile and target_domain."""
        hard_reject = self._hard_filter_rejection(job)
        if hard_reject is not None:
            return hard_reject

        prompt = (
            "You are a strict technical career evaluator.\n"
            f"Target Domain: {self.target_domain}\n"
            f"Minimum Duration Required: {self.min_duration_months} months\n"
            f"Paid Only Required: {self.paid_only}\n\n"
            "Candidate Resume Profile:\n"
            f"{self.resume_profile}\n\n"
            "Job Posting:\n"
            f"- Company: {job.company}\n"
            f"- Role: {job.role}\n"
            f"- Location: {job.location_text}\n"
            f"- Stipend: {job.stipend_text}\n"
            f"- Duration: {job.duration_text}\n"
            f"- Description:\n{job.description}\n\n"
            "Score this internship from 0 to 100 based on skill overlap, domain fit, "
            "and hard constraints (paid only, >= 3 months, entry-level). "
            f"Set should_apply=true only if match_score >= {self.min_match_score} "
            "and all hard constraints pass."
        )

        raw_text = self._generate_with_retry(
            prompt=prompt,
            response_schema=EvaluationSchema,
            temperature=0.2,
        )
        parsed = EvaluationSchema.model_validate(json.loads(raw_text))

        # Enforce deterministic score threshold & hard constraints regardless of LLM flag.
        passes_score = parsed.match_score >= self.min_match_score
        passes_paid = (not self.paid_only) or parsed.is_paid_confirmed
        passes_duration = (
            parsed.duration_months_detected is None
            or parsed.duration_months_detected >= self.min_duration_months
        )
        final_should_apply = passes_score and passes_paid and passes_duration

        return parsed.model_copy(update={"should_apply": final_should_apply})

    def draft_screening_answers(
        self,
        job: JobPosting,
        questions: list[str],
    ) -> list[ScreeningAnswerItem]:
        """Draft concise (<90 words), first-person answers grounded in resume_profile."""
        if not questions:
            return []

        numbered_questions = "\n".join(
            f"{idx + 1}. {q}" for idx, q in enumerate(questions)
        )
        prompt = (
            "Write concise, natural, first-person answers to the internship screening "
            "questions below.\n"
            "STRICT RULES:\n"
            "- Every answer MUST be strictly under 90 words.\n"
            "- Ground every technical claim strictly in the candidate's real projects "
            "and experience from the resume profile below. Never invent metrics or skills.\n"
            "- Avoid robotic AI cliches (no 'delighted', 'thrilled', 'testament', "
            "'leverage my synergy', or 'passionate self-starter'). Sound like a direct, "
            "capable engineering student.\n\n"
            "Candidate Resume Profile:\n"
            f"{self.resume_profile}\n\n"
            f"Target Role: {job.role} at {job.company}\n"
            "Screening Questions:\n"
            f"{numbered_questions}\n"
        )

        raw_text = self._generate_with_retry(
            prompt=prompt,
            response_schema=ScreeningAnswersSchema,
            temperature=0.4,
        )
        parsed = ScreeningAnswersSchema.model_validate(json.loads(raw_text))

        return [
            ScreeningAnswerItem(
                question=item.question,
                answer=_enforce_word_limit(item.answer, max_words=89),
            )
            for item in parsed.answers
        ]
