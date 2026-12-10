"""CV Analyzer for JobPulse.

Extracts text from PDF/DOCX files, detects skills from the project's own skill
vocabulary, and reuses JobPulse role profiles, IDF weights, and job pool.
No CV content is written to disk by this module.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


def extract_cv_text(uploaded_file) -> tuple[str, str]:
    """Return (text, file_type). Supports text-based PDF and DOCX."""
    name = (getattr(uploaded_file, "name", "") or "").lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError(f"Could not read this PDF: {exc}") from exc
        if not text.strip():
            raise ValueError("No selectable text was found. Scanned/image-only PDFs need OCR first.")
        return text, "PDF"
    if name.endswith(".docx"):
        try:
            from docx import Document
            import io
            doc = Document(io.BytesIO(raw))
            chunks = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    chunks.append(" | ".join(cell.text for cell in row.cells))
            text = "\n".join(chunks)
        except Exception as exc:
            raise ValueError(f"Could not read this DOCX: {exc}") from exc
        return text, "DOCX"
    raise ValueError("Upload a PDF or DOCX file.")


def _skill_pattern(skill: str) -> re.Pattern:
    # Permit flexible whitespace in multi-word skill names and avoid partial-word hits.
    phrase = r"\s+".join(re.escape(part) for part in str(skill).strip().split())
    return re.compile(r"(?<![A-Za-z0-9+#.])" + phrase + r"(?![A-Za-z0-9+#.])", re.IGNORECASE)


def extract_skills(text: str, vocabulary: Iterable[str]) -> list[str]:
    found = []
    for skill in vocabulary:
        if skill and _skill_pattern(skill).search(text):
            found.append(skill)
    return sorted(set(found), key=str.casefold)


def recommend_roles(user_skills: set[str], profiles: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    rows = []
    for role, frame in profiles.groupby("role"):
        weights = pd.to_numeric(frame["share_%"], errors="coerce").fillna(0)
        total = float(weights.sum())
        matched = frame[frame["skill"].isin(user_skills)]
        coverage = float(pd.to_numeric(matched["share_%"], errors="coerce").fillna(0).sum())
        rows.append({
            "Role": role,
            "Profile coverage": round(100 * coverage / total, 1) if total else 0.0,
            "Matched skills": ", ".join(matched["skill"].astype(str).tolist()),
            "Missing skills": ", ".join(frame.loc[~frame["skill"].isin(user_skills), "skill"].astype(str).head(8)),
        })
    return pd.DataFrame(rows).sort_values("Profile coverage", ascending=False).head(top_n)


def recommend_jobs(user_skills: set[str], jobs: pd.DataFrame, idf: dict[str, float],
                   exp_years: float | None = None, top_n: int = 10) -> pd.DataFrame:
    if not user_skills:
        return pd.DataFrame()
    user_norm = math.sqrt(sum(float(idf.get(s, 0.0)) ** 2 for s in user_skills))
    if user_norm <= 0:
        return pd.DataFrame()
    rows = []
    for _, row in jobs.iterrows():
        skills = {s.strip() for s in str(row.get("skills", "")).split("|") if s.strip()}
        matched = skills & user_skills
        if not matched:
            continue
        exp = pd.to_numeric(pd.Series([row.get("exp_min")]), errors="coerce").iloc[0]
        if exp_years is not None and pd.notna(exp) and exp > exp_years + 1:
            continue
        weights = {s: float(idf.get(s, 0.0)) for s in skills}
        job_norm = math.sqrt(sum(w*w for w in weights.values()))
        if job_norm <= 0:
            continue
        coverage = sum(weights[s] for s in matched) / max(sum(weights.values()), 1e-12)
        cosine = sum(weights[s]**2 for s in matched) / (job_norm * user_norm + 1e-12)
        rows.append({
            "Job title": row.get("job_title", ""),
            "Company": row.get("company", ""),
            "City": row.get("city", ""),
            "Work mode": row.get("work_mode", ""),
            "Skill match": round(100 * coverage, 1),
            "Matched skills": ", ".join(sorted(matched)),
            "Skills to develop": ", ".join(sorted(skills - user_skills)[:8]),
            "_score": 0.5 * coverage + 0.5 * cosine,
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("_score", ascending=False).head(top_n).drop(columns="_score")
