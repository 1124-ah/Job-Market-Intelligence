"""CV analysis utilities for JobPulse.

CV text is parsed in memory. Skills are canonicalized through the project's
alias dictionary before role and job matching.
"""
from __future__ import annotations

import io
import math
import re
from collections.abc import Mapping
from typing import Iterable

import pandas as pd


def extract_cv_text(uploaded_file) -> tuple[str, str]:
    """Extract selectable text from a PDF or DOCX upload."""
    name = (getattr(uploaded_file, "name", "") or "").lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError(f"Could not read this PDF: {exc}") from exc
        if not text.strip():
            raise ValueError("No selectable text was found. Scanned/image-only PDFs need OCR.")
        return text, "PDF"
    if name.endswith(".docx"):
        try:
            from docx import Document
            doc = Document(io.BytesIO(raw))
            chunks = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    chunks.append(" | ".join(cell.text for cell in row.cells))
            text = "\n".join(chunks)
        except Exception as exc:
            raise ValueError(f"Could not read this DOCX: {exc}") from exc
        if not text.strip():
            raise ValueError("No text was found in this DOCX.")
        return text, "DOCX"
    raise ValueError("Upload a PDF or DOCX file.")


def _skill_pattern(skill: str) -> re.Pattern:
    phrase = r"\s+".join(re.escape(part) for part in str(skill).strip().split())
    return re.compile(r"(?<![A-Za-z0-9+#.])" + phrase + r"(?![A-Za-z0-9+#.])", re.IGNORECASE)


def extract_skills(text: str, vocabulary: Mapping[str, str] | Iterable[str]) -> list[str]:
    """Return canonical skill names; mapping keys are aliases and values canonical names."""
    if isinstance(vocabulary, Mapping):
        alias_map = vocabulary
    else:
        alias_map = {str(skill): str(skill) for skill in vocabulary}
    found = set()
    # Longer aliases first; output is a set of canonical names so aliases do not duplicate skills.
    for alias in sorted(alias_map, key=lambda value: len(str(value)), reverse=True):
        canonical = str(alias_map[alias]).strip()
        alias = str(alias).strip()
        # Very short tokens (e.g. C, R, BI, UI) create excessive false positives.
        # They are only matched when expressed as a longer, unambiguous alias.
        if len(alias) <= 2 and alias.casefold() not in {"c#", "c++"}:
            continue
        if alias and canonical and _skill_pattern(alias).search(text):
            found.add(canonical)
    return sorted(found, key=str.casefold)


# Cross-industry baseline vocabulary. This extends CV extraction beyond the
# job-ad dataset; it is curated, not exhaustive or a validated ESCO/O*NET import.
UNIVERSAL_SKILL_ALIASES = {
    "project management": "Project Management", "agile": "Agile", "scrum": "Scrum",
    "business analysis": "Business Analysis", "stakeholder management": "Stakeholder Management",
    "requirements gathering": "Requirements Analysis", "process improvement": "Process Improvement",
    "financial analysis": "Financial Analysis", "accounting": "Accounting", "auditing": "Auditing",
    "budgeting": "Budgeting", "forecasting": "Forecasting", "taxation": "Taxation",
    "sales": "Sales", "customer service": "Customer Service", "negotiation": "Negotiation",
    "digital marketing": "Digital Marketing", "content marketing": "Content Marketing",
    "social media marketing": "Social Media Marketing", "seo": "SEO", "market research": "Market Research",
    "human resources": "Human Resources", "recruitment": "Recruitment", "talent acquisition": "Talent Acquisition",
    "payroll": "Payroll", "employee relations": "Employee Relations",
    "supply chain management": "Supply Chain Management", "procurement": "Procurement",
    "inventory management": "Inventory Management", "logistics": "Logistics",
    "autocad": "AutoCAD", "solidworks": "SOLIDWORKS", "revit": "Revit",
    "civil engineering": "Civil Engineering", "structural analysis": "Structural Analysis",
    "mechanical design": "Mechanical Design", "electrical engineering": "Electrical Engineering",
    "patient care": "Patient Care", "clinical research": "Clinical Research",
    "medical terminology": "Medical Terminology", "teaching": "Teaching",
    "curriculum development": "Curriculum Development", "lesson planning": "Lesson Planning",
    "legal research": "Legal Research", "contract drafting": "Contract Drafting", "compliance": "Compliance",
    "communication": "Communication", "leadership": "Leadership", "teamwork": "Teamwork",
    "problem solving": "Problem Solving", "critical thinking": "Critical Thinking",
    "time management": "Time Management", "conflict resolution": "Conflict Resolution",
    "decision making": "Decision Making", "microsoft office": "Microsoft Office",
    "microsoft excel": "Microsoft Excel", "powerpoint": "PowerPoint", "python": "Python",
    "sql": "SQL", "javascript": "JavaScript", "java": "Java", "html": "HTML", "css": "CSS",
    "cloud computing": "Cloud Computing", "cybersecurity": "Cybersecurity",
    "network administration": "Network Administration", "technical support": "Technical Support",
    "quality assurance": "Quality Assurance", "quality control": "Quality Control",
    "six sigma": "Six Sigma", "lean manufacturing": "Lean Manufacturing",
}

def merge_cv_vocabulary(project_vocabulary: Mapping[str, str]) -> dict[str, str]:
    """Combine a cross-industry baseline with JobPulse aliases for CV parsing."""
    merged = dict(UNIVERSAL_SKILL_ALIASES)
    # Prefer the dataset's canonical spelling where an alias overlaps.
    merged.update({str(alias): str(skill) for alias, skill in project_vocabulary.items()})
    return merged

def recommend_roles(user_skills: set[str], profiles: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    if not user_skills:
        return pd.DataFrame(columns=["Role", "Profile coverage", "Matched skills", "Missing skills"])
    required = {"role", "skill", "share_%"}
    if not required.issubset(profiles.columns):
        raise ValueError(f"Role profiles must contain columns: {', '.join(sorted(required))}")
    if profiles.empty:
        return pd.DataFrame(columns=["Role", "Profile coverage", "Matched skills", "Missing skills"])

    role_count = max(int(profiles["role"].nunique()), 1)
    skill_role_counts = profiles.groupby("skill")["role"].nunique().to_dict()
    rows = []
    for role, frame in profiles.groupby("role"):
        base_weights = pd.to_numeric(frame["share_%"], errors="coerce").fillna(0).clip(lower=0)
        distinctive = frame["skill"].map(
            lambda skill: math.log1p(role_count / max(int(skill_role_counts.get(skill, 1)), 1))
        )
        weights = base_weights * distinctive
        total = float(weights.sum())
        matched_mask = frame["skill"].isin(user_skills)
        matched = frame.loc[matched_mask]
        matched_weight = float(weights.loc[matched_mask].sum())
        coverage = matched_weight / total if total else 0.0
        role_norm = math.sqrt(float((weights ** 2).sum()))
        query_norm = math.sqrt(max(len(user_skills), 1))
        cosine = matched_weight / max(role_norm * query_norm, 1e-12)
        hybrid_score = 0.5 * coverage + 0.5 * cosine
        rows.append({
            "Role": role,
            "Profile coverage": round(100 * coverage, 1),
            "Matched skills": ", ".join(matched["skill"].astype(str).tolist()),
            "_rank_score": hybrid_score,
        })
    return pd.DataFrame(rows).sort_values(
        ["_rank_score", "Profile coverage", "Role"], ascending=[False, False, True]
    ).head(top_n).drop(columns="_rank_score")


def recommend_jobs(user_skills: set[str], jobs: pd.DataFrame, idf: dict[str, float],
                   exp_years: float | None = None, top_n: int = 10) -> pd.DataFrame:
    required = {"skills", "job_title", "company", "city"}
    if not required.issubset(jobs.columns):
        raise ValueError(f"Job pool must contain columns: {', '.join(sorted(required))}")
    if not user_skills:
        return pd.DataFrame()
    user_norm = math.sqrt(sum(float(idf.get(skill, 0.0)) ** 2 for skill in user_skills))
    if user_norm <= 0:
        return pd.DataFrame()
    rows = []
    for _, row in jobs.iterrows():
        job_skills = {skill.strip() for skill in str(row.get("skills", "")).split("|") if skill.strip()}
        matched = job_skills & user_skills
        if not matched:
            continue
        exp = pd.to_numeric(pd.Series([row.get("exp_min")]), errors="coerce").iloc[0]
        if exp_years is not None and pd.notna(exp) and exp > exp_years + 1:
            continue
        weights = {skill: max(0.0, float(idf.get(skill, 0.0))) for skill in job_skills}
        job_norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        if job_norm <= 0:
            continue
        coverage = sum(weights[skill] for skill in matched) / max(sum(weights.values()), 1e-12)
        cosine = sum(weights[skill] ** 2 for skill in matched) / (job_norm * user_norm + 1e-12)
        rows.append({
            "Job title": row.get("job_title", ""),
            "Company": row.get("company", ""),
            "City": row.get("city", ""),
            "Work mode": row.get("work_mode", ""),
            "Skill match": round(100 * coverage, 1),
            "Matched skills": ", ".join(sorted(matched)),
            "_score": 0.5 * coverage + 0.5 * cosine,
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["_score", "Job title"], ascending=[False, True]).head(top_n).drop(columns="_score")


def render_cv_analyzer(data_dir, language="en"):
    """Render the CV Analyzer inside JobPulse's existing custom navigation."""
    import streamlit as st
    from pathlib import Path

    is_ar = language == "ar"
    t = {
        "title": "محلل السيرة الذاتية" if is_ar else "CV Analyzer",
        "subtitle": "استخرج مهارات سيرتك الذاتية واعرض مدى توافقها مع المسارات والوظائف المتاحة في بيانات JobPulse." if is_ar else "Extract skills from your CV and compare them with roles and vacancies in the JobPulse dataset.",
        "upload": "ارفع سيرتك الذاتية" if is_ar else "Upload your CV",
        "skills": "المهارات المكتشفة" if is_ar else "Detected skills",
        "count": "عدد المهارات" if is_ar else "Skills detected",
        "role": "مدى التوافق مع المسارات المهنية" if is_ar else "Role fit against JobPulse profiles",
        "jobs": "الوظائف المطابقة من قاعدة البيانات" if is_ar else "Matching jobs from the JobPulse dataset",
        "experience": "سنوات خبرتك" if is_ar else "Your years of experience",
        "filter": "استبعاد الوظائف التي تتطلب خبرة أعلى بوضوح" if is_ar else "Filter out jobs requiring substantially more experience",
        "preview": "معاينة النص المستخرج" if is_ar else "Preview extracted CV text",
        "no_skills": "لم نعثر على مهارات من قاموس JobPulse. تأكد من وضوح النص واستخدام أسماء أو مرادفات معروفة." if is_ar else "No skills from the JobPulse vocabulary were detected. Check the extracted text and recognizable skill names or aliases.",
        "coverage_note": "نسبة تغطية المهارات مؤشر مقارنة مع ملف المهارات للدور، وليست احتمال قبول أو توظيف." if is_ar else "Profile coverage compares your detected skills with the role profile; it is not a hiring probability.",
        "empty_jobs": "لم نعثر على وظائف مطابقة وفق المهارات وفلتر الخبرة الحالي." if is_ar else "No jobs matched the detected skills and current experience filter.",
        "download": "تنزيل تحليل المسارات (CSV)" if is_ar else "Download role analysis (CSV)",
        "text": "حرف مستخرج" if is_ar else "characters extracted",
        "read": "تمت قراءة الملف" if is_ar else "File read successfully",
    }
    # Keep this page visually consistent with the other JobPulse modules.
    # Privacy guidance is intentionally secondary, not a prominent alert.
    st.title("🪄 " + t["title"])
    st.caption(t["subtitle"])

    data_dir = Path(data_dir)
    @st.cache_data
    def load_data(root):
        idf_df = pd.read_csv(root / "skill_idf.csv")
        vocab_df = pd.read_csv(root / "skill_vocabulary.csv")
        profiles = pd.read_csv(root / "role_profiles.csv")
        jobs = pd.read_csv(root / "job_pool.csv", dtype={"job_id": str})
        idf = dict(zip(idf_df["skill"].astype(str), pd.to_numeric(idf_df["idf"], errors="coerce").fillna(0)))
        vocab_df = vocab_df.copy()
        vocab_df["alias"] = vocab_df["alias"].fillna("").astype(str).str.strip()
        vocab_df["skill"] = vocab_df["skill"].fillna("").astype(str).str.strip()
        if "is_generic" in vocab_df.columns:
            vocab_df = vocab_df[~vocab_df["is_generic"].astype(str).str.lower().isin(["true", "1"])]
        if "tier" in vocab_df.columns:
            vocab_df = vocab_df[vocab_df["tier"].astype(str).str.lower() != "drop"]
        vocab_df = vocab_df[(vocab_df["alias"] != "") & (vocab_df["skill"].isin(idf))]
        alias_map = dict(zip(vocab_df["alias"], vocab_df["skill"]))
        for skill in idf:
            alias_map.setdefault(skill, skill)
        return alias_map, idf, profiles, jobs

    try:
        vocabulary, idf, profiles, jobs = load_data(data_dir)
        project_vocabulary = vocabulary
        cv_vocabulary = merge_cv_vocabulary(project_vocabulary)
    except Exception as exc:
        st.error(f"Could not load JobPulse reference data: {exc}")
        st.stop()

    uploaded = st.file_uploader(t["upload"], type=["pdf", "docx"], accept_multiple_files=False, key="jobpulse_cv_upload")
    if not uploaded:
        st.markdown(
            "<div style='border:1px solid rgba(120,140,180,.22);border-radius:18px;padding:28px;"
            "background:linear-gradient(125deg,rgba(54,91,160,.12),rgba(125,75,190,.10));"
            "text-align:center;margin-top:18px'>"
            "<div style='font-size:46px'>✨　🧩　✨</div>"
            "<div style='font-size:22px;font-weight:700;margin:10px 0'>"
            + ("ملفك المهني يبدأ من هنا" if is_ar else "Your next career move starts here")
            + "</div><div style='opacity:.75'>"
            + ("ارفع سيرتك لعرض المهارات ومدى توافقها مع المسارات والوظائف المتاحة." if is_ar else "Upload your CV to view detected skills and matching roles and vacancies.")
            + "</div></div>",
            unsafe_allow_html=True,
        )
        return

    try:
        cv_text, file_type = extract_cv_text(uploaded)
        skills = extract_skills(cv_text, cv_vocabulary)
        project_skills = extract_skills(cv_text, project_vocabulary)
        outside_dataset = sorted(set(skills) - set(project_skills), key=str.casefold)
        st.success(f"{t['read']}: {file_type} · {len(cv_text):,} {t['text']}")
        st.markdown(
            "<div style='display:flex;gap:12px;flex-wrap:wrap;margin:12px 0 20px'>"
            "<div style='flex:1;min-width:150px;padding:18px;border-radius:16px;"
            "background:linear-gradient(135deg,#183B68,#315B91);color:white'>"
            "<div style='font-size:13px;opacity:.8'>" + ("المهارات المكتشفة" if is_ar else "SKILLS DETECTED")
            + "</div><div style='font-size:32px;font-weight:800'>" + str(len(skills)) + "</div></div>"
            "<div style='flex:2;min-width:220px;padding:18px;border-radius:16px;"
            "background:linear-gradient(135deg,rgba(111,76,180,.16),rgba(40,160,190,.13));"
            "border:1px solid rgba(120,140,180,.22)'>"
            "<div style='font-weight:700;margin-bottom:8px'>" + ("بصمتك المهارية" if is_ar else "YOUR SKILL SIGNATURE")
            + "</div><div style='line-height:2'>" + "　✦　".join(skills[:12])
            + ("　…" if len(skills) > 12 else "") + "</div></div></div>",
            unsafe_allow_html=True,
        )
        if not skills:
            st.warning(t["no_skills"])
            return
        st.caption(("قاموس الاستخراج أوسع من Dataset ويشمل مهارات من تخصصات متعددة. " if is_ar else "CV extraction uses a broader cross-industry vocabulary, beyond the job-ad dataset. "))
        if outside_dataset:
            st.markdown("**" + ("مهارات مكتشفة خارج قاموس Dataset" if is_ar else "Skills detected beyond the dataset vocabulary") + "**")
            st.write(", ".join(outside_dataset))
        if not project_skills:
            st.info("تم استخراج مهارات عامة، لكن لا توجد مطابقة كافية مع الوظائف الموجودة حاليًا في JobPulse." if is_ar else "General skills were detected, but they do not currently map to the jobs in the JobPulse dataset. The extracted skill profile is still shown above.")

        # Mr. Mido adds a light, supportive comment without changing any score.
        mido_lines = (
            [
                "مستر ميدو: السيرة الذاتية مش CV بس… دي تريلر لفيلم نجاحك. بس خلّينا نزبط التريلر! 🎬",
                "مستر ميدو: خلّينا نقرأ اللي موجود في سيرتك بدقة ومن غير درجات من عندنا. 🔎",
                "مستر ميدو: كل رقم هنا له معنى، وكل مطابقة ليها مصدر واضح. 📊",
                "مستر ميدو: دوري أوضحلك بيانات سيرتك والفرص المطابقة، مش أحكم عليك. 😄",
            ]
            if is_ar else
            [
                "Mr. Mido: Your CV is the trailer for your career. Let's make the next cut stronger! 🎬",
                "Mr. Mido: Let's review the skills in your CV and show the evidence clearly. 🔎",
                "Mr. Mido: Every figure here has a meaning, and every match has a source. 📊",
                "Mr. Mido: My job is to explain your CV data and matching opportunities, not judge you. 😄",
            ]
        )
        mido_line = mido_lines[len(skills) % len(mido_lines)]
        st.info("🎩 **" + ("مستر ميدو بيقولك:" if is_ar else "Mr. Mido says:") + "** " + mido_line)

        st.divider()
        st.subheader(t["role"])
        role_results = recommend_roles(set(project_skills), profiles)
        if not role_results.empty:
            chart_data = role_results[["Role", "Profile coverage"]].set_index("Role")
            st.bar_chart(chart_data, horizontal=True, height=250)
        st.dataframe(role_results, use_container_width=True, hide_index=True)
        st.caption(t["coverage_note"])
        if not role_results.empty:
            best_role = role_results.iloc[0]
            best_coverage = float(best_role["Profile coverage"])
            gap_count = len(build_skill_gap_plan(set(project_skills), role_results, jobs, profiles))
            k1, k2 = st.columns(2)
            k1.metric("توافق المهارات" if is_ar else "Profile coverage", f"{best_coverage:.1f}%")
            k2.metric("المهارات المكتشفة" if is_ar else "Skills found", len(skills))
            st.caption("نسبة التوافق تقارن مهاراتك بملف الدور الأقرب داخل بيانات المشروع؛ ليست Accuracy للموديل ولا احتمال قبول." if is_ar else "Coverage compares your detected skills with the closest role profile in this dataset; it is not model accuracy or a hiring probability.")

        st.divider()
        st.subheader("📊 " + ("مؤشرات التحليل" if is_ar else "Analysis Metrics"))
        metric_cols = st.columns(3)
        metric_cols[0].metric("المهارات الموجودة" if is_ar else "Detected skills", len(skills))
        metric_cols[1].metric("المسارات المقارنة" if is_ar else "Roles compared", len(profiles["role"].dropna().unique()))
        metric_cols[2].metric("الوظائف المتاحة" if is_ar else "Jobs in dataset", len(jobs))
        st.caption("هذه مؤشرات حجم ومطابقة للبيانات، وليست Accuracy لموديل CV؛ لا توجد مجموعة سير ذاتية معنونة تسمح بقياس دقة استخراج المهارات أو التوظيف." if is_ar else "These are dataset and matching indicators, not CV-model accuracy. A labeled CV benchmark is required to measure skill-extraction or hiring accuracy.")

        st.divider()
        st.subheader(t["jobs"])
        exp = st.number_input(t["experience"], min_value=0.0, max_value=50.0, value=0.0, step=1.0, key="cv_experience")
        apply_exp = st.checkbox(t["filter"], value=False, key="cv_exp_filter")
        job_results = recommend_jobs(set(project_skills), jobs, idf, exp if apply_exp else None)
        if job_results.empty:
            st.info(t["empty_jobs"])
        else:
            st.dataframe(job_results, use_container_width=True, hide_index=True)
        st.download_button(t["download"], data=role_results.to_csv(index=False).encode("utf-8-sig"),
                           file_name="jobpulse_cv_role_analysis.csv", mime="text/csv")
        with st.expander(t["preview"]):
            st.text(cv_text[:12000])
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"CV analysis failed: {exc}")
