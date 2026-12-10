from pathlib import Path
import re

import pandas as pd
import streamlit as st

from cv_analyzer import extract_cv_text, extract_skills, recommend_jobs, recommend_roles

st.set_page_config(page_title="JobPulse | CV Analyzer", page_icon="📄", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

st.title("📄 CV Analyzer" if st.session_state.get("language", "en") == "en" else "📄 محلل السيرة الذاتية")
st.caption("Turn your CV into a skills profile, role-fit insights, and matching opportunities.")
st.info("Your uploaded file is processed in memory for this session. JobPulse does not save the CV to the project data folders. Text-based PDFs and DOCX are supported; scanned PDFs require OCR.")

@st.cache_data
def load_reference_data():
    idf_df = pd.read_csv(DATA / "skill_idf.csv")
    profiles = pd.read_csv(DATA / "role_profiles.csv")
    jobs = pd.read_csv(DATA / "job_pool.csv", dtype={"job_id": str})
    idf = dict(zip(idf_df["skill"].astype(str), pd.to_numeric(idf_df["idf"], errors="coerce").fillna(0)))
    return sorted(idf), idf, profiles, jobs

try:
    vocabulary, idf, profiles, jobs = load_reference_data()
except Exception as exc:
    st.error(f"Could not load JobPulse reference data: {exc}")
    st.stop()

uploaded = st.file_uploader("Upload your CV", type=["pdf", "docx"], accept_multiple_files=False)
if uploaded:
    try:
        text, file_type = extract_cv_text(uploaded)
        skills = extract_skills(text, vocabulary)
        st.success(f"Read {file_type} successfully · {len(text):,} characters extracted.")
        left, right = st.columns([1, 2])
        with left:
            st.metric("Skills detected", len(skills))
            st.metric("Text extracted", f"{len(text):,} chars")
        with right:
            st.subheader("Detected skills")
            if skills:
                st.write(" · ".join(skills))
            else:
                st.warning("No skills from the current JobPulse skill dictionary were detected. Check that the CV contains selectable text and uses recognizable skill names.")

        if skills:
            user = set(skills)
            st.divider()
            st.subheader("Role fit against JobPulse role profiles")
            role_results = recommend_roles(user, profiles)
            st.dataframe(role_results, use_container_width=True, hide_index=True)
            st.caption("Profile coverage is a similarity/coverage indicator based on the project's role-profile skill weights. It is not a hiring probability.")
            st.divider()
            st.subheader("Matching jobs from the JobPulse dataset")
            exp = st.number_input("Your years of experience (optional filter)", min_value=0.0, max_value=50.0, value=0.0, step=1.0)
            apply_exp = st.checkbox("Filter out jobs requiring substantially more experience", value=False)
            job_results = recommend_jobs(user, jobs, idf, exp if apply_exp else None)
            if job_results.empty:
                st.info("No jobs matched the detected skills and selected experience filter.")
            else:
                st.dataframe(job_results, use_container_width=True, hide_index=True)
            st.download_button(
                "Download CV analysis (CSV)",
                data=role_results.to_csv(index=False).encode("utf-8-sig"),
                file_name="jobpulse_cv_role_analysis.csv",
                mime="text/csv",
            )
        with st.expander("Preview extracted CV text"):
            st.text(text[:12000])
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"CV analysis could not be completed: {exc}")
else:
    st.markdown("### What this module does")
    st.markdown("- Extracts text from a PDF or DOCX CV.\n- Detects skills using the existing JobPulse skill vocabulary.\n- Compares detected skills with the existing role profiles.\n- Reuses the job pool and IDF weights to rank matching job ads.")
