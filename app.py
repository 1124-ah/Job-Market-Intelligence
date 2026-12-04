import html
import math
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# ---------------------------------------------------------------------
# Egypt Digital Jobs Intelligence — redesigned Streamlit application
# Keeps the original data files and recommendation logic.
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="JobPulse | Egypt Digital Jobs Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = "data/processed/" if os.path.exists("data/processed/job_pool.csv") else ""
N_RECENT = 1390

CATEGORIES = [
    "IT/Software Development",
    "Marketing",
    "Creative/Design",
    "Customer Service/Support",
    "Sales/Retail/Business Development",
    "Engineering",
    "Project/Program Management",
]

LEVEL_RANK = {"Beginner": 0, "Mixed": 1, "Intermediate": 2, "Advanced": 3}

# ---------------------------------------------------------------------
# Theme and language
# ---------------------------------------------------------------------

TEXT = {
    "en": {
        "brand": "JobPulse",
        "eyebrow": "EGYPT DIGITAL ECONOMY",
        "hero_title": "Understand the market.",
        "hero_accent": "Shape your next move.",
        "hero_desc": "Explore in-demand skills, discover career paths, and find opportunities that match your strengths.",
        "overview": "Overview",
        "market": "Market Explorer",
        "trends": "Skill Trends",
        "advisor": "Career Advisor",
        "method": "About the Data",
        "navigation": "WORKSPACE",
        "language": "Language",
        "overview_tag": "MARKET SNAPSHOT",
        "jobs": "Job ads analysed",
        "skills": "Skills tracked",
        "roles": "Role profiles",
        "courses": "Courses linked",
        "insights": "Market highlights",
        "top_tools": "Most requested technologies",
        "top_skills": "Most requested general skills",
        "distribution": "Where opportunities are concentrated",
        "cairo_share": "Cairo & Giza share",
        "salary": "Median advertised salary",
        "salary_note": "Historical advertised salary; not a current salary estimate.",
        "explore": "Explore the market",
        "explore_desc": "Filter job ads and uncover the skills, locations, and experience levels behind them.",
        "category": "Job category",
        "city": "Location",
        "career_level": "Career level",
        "all": "All locations",
        "other": "Other",
        "jobs_found": "Matching job ads",
        "median_exp": "Median minimum experience",
        "tools": "Tools & technologies",
        "general": "General skills",
        "monthly": "Job ads by month",
        "trends_title": "Skills on the move",
        "trends_desc": "Compare how often skills appeared across the historical job-ad sample.",
        "show": "Show",
        "minimum": "Minimum ads mentioning a skill",
        "tool_option": "Tools",
        "general_option": "General skills",
        "change": "Change in share of ads",
        "rising": "Rising",
        "falling": "Falling",
        "then_now": "Then vs. recent snapshot",
        "then_now_desc": "A ranking comparison between historical ad text and a later employer-tag snapshot. The sources use different collection methods.",
        "rank_gain": "Ranking gain",
        "advisor_title": "Your next career move",
        "advisor_desc": "Tell us what you know. We’ll map suitable roles, identify skill gaps, and surface matching jobs and courses.",
        "your_skills": "Your skills",
        "experience": "Years of experience",
        "roles_fit": "Roles that fit your profile",
        "target_role": "Target role",
        "coverage": "Your current skill coverage",
        "missing": "Skills to strengthen",
        "learning": "Suggested learning path",
        "jobs_fit": "Jobs that match your skills",
        "institution": "Institution",
        "level": "Level",
        "duration": "Duration",
        "rating": "Rating",
        "match": "Match type",
        "company": "Company",
        "location": "Location",
        "work_mode": "Work mode",
        "match_pct": "Skill match",
        "missing_skills": "Skills to develop",
        "no_skills": "Choose at least one skill to build your career recommendations.",
        "no_jobs": "No matching jobs found. Try adding more skills or adjusting your experience.",
        "no_courses": "No matching courses were found for these skills.",
        "no_data": "No results for these filters. Try broadening your selection.",
        "few_data": "A small sample matches these filters, so treat the results as indicative.",
        "method_title": "How to read this intelligence",
        "data_title": "Data sources",
        "methodology": "Methodology",
        "quality": "Model evaluation",
        "limitations": "Important context",
        "about": "A clearer view of the digital job market",
        "about_desc": "JobPulse brings job-ad signals, skill intelligence, and learning recommendations into one place.",
        "footer": "An exploratory job-market intelligence project",
        "historical": "Historical sample",
        "snapshot": "Undated snapshot",
        "not_live": "This is an analytical dataset, not a live feed of current vacancies.",
        "view_method": "View data notes",
        "search": "Search skills",
        "jobs_label": "jobs",
        "salary_unit": "EGP / month",
        "role": "Role",
        "fit": "Profile fit",
        "you_have": "Skills you have",
        "needed": "Share of role ads requiring skill",
        "trend": "Signal",
        "exact": "Exact",
        "related": "Related",
        "clear": "Reset filters",
    },
    "ar": {
        "brand": "جوب بلس",
        "eyebrow": "الاقتصاد الرقمي في مصر",
        "hero_title": "افهم سوق العمل.",
        "hero_accent": "وخطوتك المهنية الجاية.",
        "hero_desc": "اكتشف المهارات المطلوبة، واستكشف المسارات المهنية، واعثر على فرص تناسب خبراتك.",
        "overview": "نظرة عامة",
        "market": "استكشاف السوق",
        "trends": "اتجاهات المهارات",
        "advisor": "مستشارك المهني",
        "method": "عن البيانات",
        "navigation": "القائمة الرئيسية",
        "language": "اللغة",
        "overview_tag": "لمحة عن السوق",
        "jobs": "إعلانات وظائف محللة",
        "skills": "مهارات يتم تتبعها",
        "roles": "مسارات وظيفية",
        "courses": "دورات مرتبطة",
        "insights": "أبرز مؤشرات السوق",
        "top_tools": "أكثر التقنيات طلباً",
        "top_skills": "أكثر المهارات العامة طلباً",
        "distribution": "توزيع الفرص جغرافياً",
        "cairo_share": "حصة القاهرة والجيزة",
        "salary": "وسيط الرواتب المعلنة",
        "salary_note": "رواتب تاريخية معلنة وليست تقديراً للرواتب الحالية.",
        "explore": "استكشف سوق العمل",
        "explore_desc": "صفِّ إعلانات الوظائف واكتشف المهارات والمواقع ومستويات الخبرة المرتبطة بها.",
        "category": "مجال الوظيفة",
        "city": "الموقع",
        "career_level": "المستوى الوظيفي",
        "all": "كل المواقع",
        "other": "أماكن أخرى",
        "jobs_found": "إعلانات تطابق اختياراتك",
        "median_exp": "وسيط أقل سنوات الخبرة",
        "tools": "الأدوات والتقنيات",
        "general": "المهارات العامة",
        "monthly": "إعلانات الوظائف شهرياً",
        "trends_title": "المهارات المتغيرة",
        "trends_desc": "قارن مدى ظهور المهارات في عينة إعلانات الوظائف التاريخية.",
        "show": "اعرض",
        "minimum": "الحد الأدنى للإعلانات التي تذكر المهارة",
        "tool_option": "الأدوات والتقنيات",
        "general_option": "المهارات العامة",
        "change": "التغير في نسبة الإعلانات",
        "rising": "صاعدة",
        "falling": "متراجعة",
        "then_now": "مقارنة العينة التاريخية باللقطة الأحدث",
        "then_now_desc": "مقارنة في الترتيب بين نصوص الإعلانات التاريخية وبيانات مهارات أضافها أصحاب العمل لاحقاً. تختلف طريقة جمع المصدرين.",
        "rank_gain": "تحسن الترتيب",
        "advisor_title": "خطوتك المهنية القادمة",
        "advisor_desc": "حدد المهارات التي تمتلكها، وسنقترح أدواراً مناسبة ونوضح المهارات التي يمكنك تطويرها والوظائف والدورات المرتبطة بها.",
        "your_skills": "مهاراتك",
        "experience": "سنوات الخبرة",
        "roles_fit": "المسارات المناسبة لملفك",
        "target_role": "المسار المستهدف",
        "coverage": "مدى توافق مهاراتك الحالية",
        "missing": "مهارات يُنصح بتطويرها",
        "learning": "مسار التعلم المقترح",
        "jobs_fit": "وظائف تناسب مهاراتك",
        "institution": "المؤسسة",
        "level": "المستوى",
        "duration": "المدة",
        "rating": "التقييم",
        "match": "نوع التطابق",
        "company": "الشركة",
        "location": "الموقع",
        "work_mode": "نظام العمل",
        "match_pct": "توافق المهارات",
        "missing_skills": "مهارات للتطوير",
        "no_skills": "اختر مهارة واحدة على الأقل لبناء ترشيحاتك المهنية.",
        "no_jobs": "لم نعثر على وظائف مطابقة. جرّب إضافة مهارات أو تعديل سنوات الخبرة.",
        "no_courses": "لم يتم العثور على دورات مرتبطة بهذه المهارات.",
        "no_data": "لا توجد نتائج لهذه الاختيارات. جرّب توسيع نطاق البحث.",
        "few_data": "عدد النتائج قليل؛ تعامل مع المؤشرات باعتبارها استرشادية.",
        "method_title": "كيف تقرأ هذه المؤشرات؟",
        "data_title": "مصادر البيانات",
        "methodology": "المنهجية",
        "quality": "تقييم النماذج",
        "limitations": "ملاحظات مهمة",
        "about": "رؤية أوضح لسوق الوظائف الرقمية",
        "about_desc": "يجمع JobPulse بين مؤشرات إعلانات الوظائف وتحليل المهارات وتوصيات التعلم في مكان واحد.",
        "footer": "مشروع استكشافي لتحليل سوق الوظائف",
        "historical": "عينة تاريخية",
        "snapshot": "لقطة بيانات بلا تواريخ",
        "not_live": "هذه قاعدة بيانات تحليلية وليست بثاً مباشراً للوظائف الحالية.",
        "view_method": "راجع ملاحظات البيانات",
        "search": "ابحث عن مهارة",
        "jobs_label": "وظيفة",
        "salary_unit": "جنيه / شهر",
        "role": "المسار",
        "fit": "توافق الملف",
        "you_have": "المهارات المتوفرة",
        "needed": "نسبة إعلانات المسار التي تطلب المهارة",
        "trend": "الإشارة",
        "exact": "مطابقة مباشرة",
        "related": "مرتبطة",
        "clear": "إعادة ضبط الفلاتر",
    },
}

def tr(key):
    return TEXT[st.session_state.get("language", "en")].get(key, key)

def safe_html(value):
    """Escape dynamic text before embedding it in custom HTML."""
    return html.escape(str(value), quote=True)

if "language" not in st.session_state:
    st.session_state.language = "en"
if "page" not in st.session_state:
    st.session_state.page = "overview"

is_ar = st.session_state.language == "ar"

# ---------------------------------------------------------------------
# Visual styling
# ---------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
    :root{--paper:#F3F1E8;--surface:#FFFEFA;--ink:#17231F;--muted:#69766E;--forest:#244C3D;--forest-2:#315F4C;--lime:#D2E66E;--coral:#D66E4B;--line:#DDE2D7;--shadow:0 12px 34px rgba(23,35,31,.07)}
    html,body,[class*="css"]{font-family:'DM Sans','IBM Plex Sans Arabic',sans-serif}
    .stApp{background:var(--paper);color:var(--ink)}
    [data-testid="stHeader"]{background:rgba(243,241,232,.94)}
    [data-testid="stSidebar"]{background:#17231F;border-right:0;border-left:1px solid #33463C}
    [data-testid="stSidebar"]>div{padding:1.55rem 1rem}
    [data-testid="stSidebar"] *{color:#EDF0E8}
    [data-testid="stSidebar"] .side-caption{color:#A7B5A9}
    .block-container{padding-top:1.35rem;padding-bottom:3rem;max-width:1500px}
    h1,h2,h3{color:var(--ink)!important;letter-spacing:-.035em}
    .brand{font-size:1.45rem;font-weight:800;letter-spacing:-.055em;color:#F7F5EC}.brand-dot{color:var(--lime)}
    .side-caption{color:#A7B5A9;font-size:.66rem;letter-spacing:.16em;font-weight:800;margin:1.65rem 0 .7rem;text-transform:uppercase}
    .hero-copy{position:relative;z-index:2;max-width:650px;padding:1.2rem 0}
    .hero-kicker{color:var(--lime);font-size:.68rem;font-weight:800;letter-spacing:.19em;margin-bottom:1.1rem;text-transform:uppercase}
    .hero-title{color:#F7F5EC!important;font-size:clamp(2.25rem,4.4vw,4rem);line-height:1.05;font-weight:800;letter-spacing:-.065em;margin:0}
    .hero-title span{color:var(--lime)}.hero-desc{color:#C1CBC0;font-size:1rem;max-width:590px;line-height:1.85;margin:1.15rem 0 0}
    .hero-foot{display:flex;align-items:center;gap:.7rem;margin-top:1.6rem;color:#AEBBAF;font-size:.75rem;font-weight:600}
    .hero-pulse{width:7px;height:7px;border-radius:50%;background:var(--lime);box-shadow:0 0 0 5px rgba(210,230,110,.12)}
    .section-kicker{color:var(--forest-2);font-size:.67rem;font-weight:800;letter-spacing:.17em;margin:1.7rem 0 .38rem;text-transform:uppercase}
    .section-title{font-size:1.62rem;font-weight:800;margin:0 0 .4rem;color:var(--ink)}.section-desc{color:var(--muted);margin:0 0 1.25rem;font-size:.93rem;line-height:1.7}
    .metric-card{position:relative;overflow:hidden;background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:1.25rem 1.3rem;min-height:132px;box-shadow:var(--shadow);animation:riseIn .55s both;transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease}
    .metric-card:after{content:"";position:absolute;left:0;bottom:0;height:3px;width:100%;background:var(--lime);transform:scaleX(.12);transform-origin:left;transition:transform .28s ease}
    .metric-card:hover{transform:translateY(-4px);border-color:#AEBE9B;box-shadow:0 18px 38px rgba(23,35,31,.11)}.metric-card:hover:after{transform:scaleX(1)}
    .metric-label{color:var(--muted);font-size:.77rem;font-weight:650;margin-bottom:.65rem}.metric-value{color:var(--ink);font-size:2rem;font-weight:800;letter-spacing:-.06em}.metric-icon{float:right;color:var(--forest-2);font-size:1.05rem}
    .glass-card{background:#E8EBDD;border:1px solid #D5DDCB;border-radius:16px;padding:1.2rem 1.35rem;color:var(--ink)}
    .insight-card{position:relative;background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:1.15rem 1.2rem;height:100%;box-shadow:var(--shadow);transition:transform .2s ease,box-shadow .2s ease}
    .insight-card:hover{transform:translateY(-3px);box-shadow:0 16px 32px rgba(23,35,31,.1)}.insight-label{color:var(--muted);font-size:.75rem;margin-bottom:.42rem}.insight-value{color:var(--forest);font-size:1.2rem;font-weight:800;overflow-wrap:anywhere}
    .stButton>button{border-radius:10px;border:1px solid #D3DACE;background:#FFFEFA;color:#244437;font-weight:700;min-height:43px;transition:all .2s ease}
    .stButton>button:hover{border-color:var(--forest-2);color:var(--forest);background:#F2F5EA;transform:translateY(-1px);box-shadow:0 6px 16px rgba(36,76,61,.1)}
    .stButton>button[kind="primary"]{background:var(--forest);color:#fff;border-color:var(--forest);box-shadow:0 6px 16px rgba(36,76,61,.18)}
    div[data-baseweb="select"]>div,.stTextInput input,.stMultiSelect div[data-baseweb="select"]{background:#FFFEFA!important;border-color:#D3DACE!important;border-radius:9px}
    [data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:13px;overflow:hidden;background:#FFFEFA;box-shadow:var(--shadow)}
    .stAlert{border-radius:11px}.footer{color:#78847A;font-size:.77rem;text-align:center;padding:2rem 0 .4rem;border-top:1px solid var(--line);margin-top:2.6rem}
    .stPlotlyChart{animation:chartReveal .5s ease both}.stPlotlyChart>div{border-radius:13px}
    [data-testid="stSidebar"] .stButton>button{min-height:45px;text-align:left;padding:.62rem .82rem;border-radius:10px;justify-content:flex-start;background:transparent;border-color:transparent;color:#D6DED4}
    [data-testid="stSidebar"] .stButton>button:hover{background:#26382F;border-color:#3D5747;color:#fff;transform:translateX(2px)}
    [data-testid="stSidebar"] .stButton>button[kind="primary"]{background:#315F4C!important;color:#fff!important;border-color:#527461!important;box-shadow:0 7px 18px rgba(0,0,0,.16)}
    .stButton>button:focus-visible,input:focus-visible,textarea:focus-visible,[data-baseweb="select"]:focus-within{outline:3px solid rgba(49,95,76,.28)!important;outline-offset:2px}
    [data-testid="stAppViewContainer"] .hero-copy{text-align:right}[data-testid="stAppViewContainer"] .metric-icon{float:left}
    [data-testid="stAppViewContainer"] .brand{letter-spacing:0}[data-testid="stSidebar"] .stButton>button{text-align:right}
    @keyframes riseIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
    @keyframes chartReveal{from{opacity:.3;transform:translateY(7px)}to{opacity:1;transform:translateY(0)}}
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;scroll-behavior:auto!important}}
    @media(max-width:900px){.hero-title{font-size:2.5rem}}
    @media(max-width:700px){.hero-copy{padding:.6rem 0}.metric-value{font-size:1.55rem}.block-container{padding-left:1rem;padding-right:1rem}}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Data loading and original analytical engine
# ---------------------------------------------------------------------

@st.cache_data
def load_market():
    jobs = pd.read_csv(DATA_DIR + "dashboard_jobs.csv", dtype={"job_id": str})
    js = pd.read_csv(DATA_DIR + "job_skills.csv", dtype={"job_id": str})
    stats = pd.read_csv(DATA_DIR + "skill_stats.csv")
    js["skill"] = js["skill"].replace({"APIS": "API", "Social media sites": "Social Media"})
    js = js[(js["period"] == "2014-2016") & (~js["is_generic"])].drop_duplicates(["job_id", "skill"])
    js = js.merge(stats[["skill", "kind"]], on="skill", how="left")
    return jobs, js, stats


@st.cache_resource
def load_engine():
    idf = pd.read_csv(DATA_DIR + "skill_idf.csv")
    pool = pd.read_csv(DATA_DIR + "job_pool.csv", dtype={"job_id": str})
    pool["skill_list"] = pool["skills"].fillna("").str.split(" | ", regex=False)
    prof = pd.read_csv(DATA_DIR + "role_profiles.csv")
    courses = pd.read_csv(DATA_DIR + "coursera_clean.csv")
    rows = [
        (cid, t.lower().strip())
        for cid, skills in zip(courses["course_id"], courses["skills"])
        for t in str(skills).split(" | ")
    ]
    course_skill = pd.DataFrame(rows, columns=["course_id", "cskill"])
    return {
        "idf": dict(zip(idf["skill"], idf["idf"])),
        "pool": pool,
        "profiles": {role: group.set_index("skill")["share_%"] for role, group in prof.groupby("role")},
        "courses": courses.set_index("course_id"),
        "course_skill": course_skill,
        "cskill_set": set(course_skill["cskill"]),
    }


def recommend_roles(user, top_n=3):
    rows = []
    for role, profile in ENGINE["profiles"].items():
        have = [skill for skill in profile.index if skill in user]
        rows.append({
            "role": role,
            "fit_%": round(profile[have].sum() / profile.sum() * 100),
            "you_have": ", ".join(have),
        })
    return pd.DataFrame(rows).sort_values("fit_%", ascending=False).head(top_n)


def skill_gap(user, role, top_n=6):
    profile = ENGINE["profiles"][role]
    missing = profile[[skill for skill in profile.index if skill not in user]].head(top_n)
    out = pd.DataFrame({"skill": missing.index, "needed_in_%_of_jobs": missing.values.round(0)})

    def tag(skill):
        value = trend_map.get(skill)
        if pd.isna(value):
            return ""
        return "rising" if value >= 0.5 else ("falling" if value <= -0.5 else "stable")

    out["trend"] = out["skill"].map(tag)
    coverage = round(profile[[skill for skill in profile.index if skill in user]].sum() / profile.sum() * 100)
    return out, coverage


def courses_for(skill, n=2):
    key = skill.lower()
    course_skill = ENGINE["course_skill"]
    ids = course_skill.loc[course_skill["cskill"] == key, "course_id"].unique()
    kind = "exact"
    if len(ids) == 0:
        if len(key) < 3:
            return pd.DataFrame()
        rx = re.compile(r"\b" + re.escape(key) + r"\b")
        related = [course for course in ENGINE["cskill_set"] if rx.search(course)]
        ids = course_skill.loc[course_skill["cskill"].isin(related), "course_id"].unique()
        kind = "related"
    if len(ids) == 0:
        return pd.DataFrame()
    result = ENGINE["courses"].loc[ids].copy()
    result["lvl"] = result["level"].map(LEVEL_RANK)
    result["in_title"] = result["title"].str.lower().str.contains(
        r"\b" + re.escape(key) + r"\b", regex=True
    )
    result = result.sort_values(
        ["in_title", "lvl", "rating", "reviews"],
        ascending=[False, True, False, False],
    ).head(n)
    result["match"] = kind
    return result.reset_index()[["title", "institution", "level", "duration", "rating", "match"]]


def learning_path(skills):
    rows, used = [], set()
    for skill in skills:
        result = courses_for(skill, 4)
        if len(result):
            result = result[~result["title"].isin(used)].head(1)
        if len(result):
            used.update(result["title"])
            rows.append(result.assign(for_skill=skill))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def recommend_jobs(user, exp_years, top_n=5):
    idf = ENGINE["idf"]
    user_weights = {skill: idf.get(skill, 0.0) for skill in user}
    user_norm_sq = sum(weight ** 2 for weight in user_weights.values())
    rows = []
    for _, row in ENGINE["pool"].iterrows():
        skill_set = set(row["skill_list"])
        matched = skill_set & user
        if not matched:
            continue
        if pd.notna(row["exp_min"]) and row["exp_min"] > exp_years + 1:
            continue
        weights = {skill: idf.get(skill, 0.0) for skill in skill_set}
        total = sum(weights.values())
        if total <= 0 or user_norm_sq <= 0:
            continue
        coverage = sum(weights[skill] for skill in matched) / total
        cosine = sum(weights[skill] ** 2 for skill in matched) / (
            math.sqrt(sum(weight ** 2 for weight in weights.values())) * math.sqrt(user_norm_sq) + 1e-9
        )
        rows.append({
            "job_title": row["job_title"],
            "company": row["company"],
            "city": row["city"],
            "work_mode": row["work_mode"],
            "min_exp": row["exp_min"],
            "match_%": round(coverage * 100),
            "missing": ", ".join(sorted(skill_set - user)),
            "_score": 0.5 * coverage + 0.5 * cosine,
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("_score", ascending=False).head(top_n).drop(columns="_score")


# ---------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#46534B", family="DM Sans, IBM Plex Sans Arabic, sans-serif"),
    margin=dict(l=12, r=12, t=18, b=12),
    hoverlabel=dict(bgcolor="#17231F", font_color="#F7F5EC"),
)

def style_chart(fig, height=340):
    fig.update_layout(**CHART_LAYOUT, height=height)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(36,76,61,.12)", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def metric_card(label, value, icon):
    st.markdown(
        f'<div class="metric-card"><span class="metric-icon">{icon}</span>'
        f'<div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(kicker, title, description=""):
    st.markdown(
        f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>'
        f'<div class="section-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def show_chart(fig, key=None):
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=key)


# ---------------------------------------------------------------------
# Load data with a friendly error state
# ---------------------------------------------------------------------

try:
    jobs, js, stats = load_market()
    ENGINE = load_engine()
    trend_map = stats.set_index("skill")["trend_pp_2014_2016"]
except Exception as exc:
    st.error(
        "Could not load the project data. Keep the existing CSV files in "
        "`data/processed/` (or next to app.py if that is how your project is structured)."
    )
    st.code(str(exc))
    st.stop()

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------

with st.sidebar:
    st.markdown(f'<div class="brand">{tr("brand")}<span class="brand-dot">.</span></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="side-caption">{tr("navigation")}</div>', unsafe_allow_html=True)

    pages = [
        ("overview", "◈", tr("overview")),
        ("market", "⌕", tr("market")),
        ("trends", "↗", tr("trends")),
        ("advisor", "✧", tr("advisor")),
        ("method", "ⓘ", tr("method")),
    ]
    for page_id, symbol, label in pages:
        if st.button(
            f"{symbol}   {label}",
            key=f"nav_{page_id}",
            use_container_width=True,
            type="primary" if st.session_state.page == page_id else "secondary",
        ):
            st.session_state.page = page_id
            st.rerun()

    st.markdown("---")
    st.markdown(f'<div class="side-caption">{tr("language")}</div>', unsafe_allow_html=True)
    language_choice = st.radio(
        tr("language"),
        ["English", "العربية"],
        index=0 if st.session_state.language == "en" else 1,
        label_visibility="collapsed",
        horizontal=True,
        key="language_radio",
    )
    new_language = "ar" if language_choice == "العربية" else "en"
    if new_language != st.session_state.language:
        st.session_state.language = new_language
        st.rerun()

    st.markdown("---")
    st.caption(tr("not_live"))

# Set page direction for Arabic mode.
if is_ar:
    st.markdown('<style>[data-testid="stAppViewContainer"]{direction:rtl} [data-testid="stSidebar"]{direction:rtl} .stPlotlyChart{direction:ltr}</style>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------

hero_text, hero_scene = st.columns([1.08, 0.92], gap="large")
with hero_text:
    st.markdown(
        f"""
        <div class="hero-copy">
          <div class="hero-kicker">{tr("eyebrow")}</div>
          <h1 class="hero-title">{tr("hero_title")}<br><span>{tr("hero_accent")}</span></h1>
          <p class="hero-desc">{tr("hero_desc")}</p>
          <div class="hero-foot"><span class="hero-pulse"></span>{tr("not_live")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hero_scene:
    components.html(
        """
        <div id="jp-scene" style="width:100%;height:310px;position:relative;overflow:hidden;background:transparent">
          <div id="jp-fallback" style="position:absolute;inset:0;display:grid;place-items:center">
            <div style="width:190px;height:190px;border-radius:50%;border:1px solid rgba(210,230,110,.35);box-shadow:0 0 0 22px rgba(210,230,110,.035),0 0 0 50px rgba(210,230,110,.025)"></div>
          </div>
          <div style="position:absolute;left:5%;top:12%;padding:8px 11px;border:1px solid rgba(210,230,110,.25);border-radius:8px;background:rgba(23,35,31,.58);color:#E8EBDD;font:600 11px DM Sans,sans-serif;letter-spacing:.04em">SKILL SIGNALS</div>
          <div style="position:absolute;right:4%;bottom:13%;padding:8px 11px;border:1px solid rgba(214,110,75,.35);border-radius:8px;background:rgba(23,35,31,.62);color:#F0C4B4;font:600 11px DM Sans,sans-serif;letter-spacing:.04em">CAREER PATHS</div>
        </div>
        <script type="module">
        import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js';
        const root=document.getElementById('jp-scene'),fallback=document.getElementById('jp-fallback');
        try{
          const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(36,root.clientWidth/root.clientHeight,.1,100);
          camera.position.set(0,0,6.5);
          const renderer=new THREE.WebGLRenderer({alpha:true,antialias:true,powerPreference:'low-power'});
          renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.5));renderer.setSize(root.clientWidth,root.clientHeight);
          root.appendChild(renderer.domElement);renderer.domElement.style.cssText='position:absolute;inset:0;width:100%;height:100%';
          const group=new THREE.Group();scene.add(group);
          group.add(new THREE.Mesh(new THREE.IcosahedronGeometry(1.27,3),new THREE.MeshBasicMaterial({color:0x315F4C,wireframe:true,transparent:true,opacity:.38})));
          const inner=new THREE.Mesh(new THREE.IcosahedronGeometry(1.17,2),new THREE.MeshPhongMaterial({color:0x244C3D,emissive:0x17231F,shininess:75,transparent:true,opacity:.23}));
          group.add(inner);
          for(let i=0;i<3;i++){const ring=new THREE.Mesh(new THREE.TorusGeometry(1.57+i*.13,.006,8,160),new THREE.MeshBasicMaterial({color:0xD2E66E,transparent:true,opacity:.5}));ring.rotation.set(.55+i*.46,.3+i*.28,.2+i*.57);group.add(ring);}
          const pos=[],count=72;
          for(let i=0;i<count;i++){const y=1-(i/(count-1))*2,r=Math.sqrt(1-y*y),a=Math.PI*(3-Math.sqrt(5))*i;pos.push(Math.cos(a)*r*1.3,y*1.3,Math.sin(a)*r*1.3);}
          const ng=new THREE.BufferGeometry();ng.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));
          group.add(new THREE.Points(ng,new THREE.PointsMaterial({color:0xD2E66E,size:.045,transparent:true,opacity:.92,sizeAttenuation:true})));
          const lp=[];for(let i=0;i<count;i++)for(let j=i+1;j<count;j++){const dx=pos[i*3]-pos[j*3],dy=pos[i*3+1]-pos[j*3+1],dz=pos[i*3+2]-pos[j*3+2];if(dx*dx+dy*dy+dz*dz<.22)lp.push(...pos.slice(i*3,i*3+3),...pos.slice(j*3,j*3+3));}
          const lg=new THREE.BufferGeometry();lg.setAttribute('position',new THREE.Float32BufferAttribute(lp,3));
          group.add(new THREE.LineSegments(lg,new THREE.LineBasicMaterial({color:0x799486,transparent:true,opacity:.24})));
          scene.add(new THREE.AmbientLight(0xffffff,.8));const light=new THREE.PointLight(0xD2E66E,2.1,8);light.position.set(2,2,3);scene.add(light);
          const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;let px=0,py=0,visible=true,first=true;
          root.addEventListener('pointermove',e=>{const r=root.getBoundingClientRect();px=((e.clientX-r.left)/r.width-.5)*.28;py=((e.clientY-r.top)/r.height-.5)*.2;},{passive:true});
          new ResizeObserver(()=>{const w=root.clientWidth,h=root.clientHeight;if(w&&h){camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h);}}).observe(root);
          new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;}).observe(root);
          fallback.style.display='none';
          function draw(){if(visible){if(!reduced){group.rotation.y+=.0025;group.rotation.x+=(py-group.rotation.x)*.02;group.rotation.z+=(px-group.rotation.z)*.02;inner.rotation.y-=.0012;}renderer.render(scene,camera);}if(!reduced)requestAnimationFrame(draw);}
          draw();
        }catch(e){fallback.style.display='grid';}
        </script>
        """,
        height=320,
        scrolling=False,
    )



# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------

if st.session_state.page == "overview":
    section_heading(tr("overview_tag"), tr("about"), tr("about_desc"))

    tools_old = stats[stats["kind"] == "tool"].sort_values("jobs_old", ascending=False)
    tracked = stats[(stats["kind"] == "tool") & stats["trend_pp_2014_2016"].notna()]
    rising = tracked.sort_values("trend_pp_2014_2016", ascending=False).iloc[0] if not tracked.empty else None
    top_tool = tools_old.iloc[0] if not tools_old.empty else None
    greater_cairo = jobs["city"].isin(["Cairo", "Giza"]).mean() * 100
    salary_values = jobs.loc[jobs["salary_valid"], "salary_mid"]
    median_salary = salary_values.median() if len(salary_values) else np.nan

    metric_cols = st.columns(4)
    with metric_cols[0]:
        metric_card(tr("jobs"), f"{len(jobs) + N_RECENT:,}", "▤")
    with metric_cols[1]:
        metric_card(tr("skills"), f"{len(stats):,}", "✧")
    with metric_cols[2]:
        metric_card(tr("roles"), f"{len(ENGINE['profiles']):,}", "◎")
    with metric_cols[3]:
        metric_card(tr("courses"), f"{len(ENGINE['courses']):,}", "⌁")

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    section_heading(tr("overview_tag"), tr("insights"))

    insight_cols = st.columns(3)
    with insight_cols[0]:
        st.markdown(
            f'<div class="insight-card"><div class="insight-label">{tr("top_tools")}</div>'
            f'<div class="insight-value">{safe_html(top_tool["skill"] if top_tool is not None else "N/A")}</div>'
            f'<div class="insight-label">{top_tool["share_old_%"]:.0f}% · historical job ads</div></div>' if top_tool is not None else
            f'<div class="insight-card"><div class="insight-label">{tr("top_tools")}</div><div class="insight-value">N/A</div></div>',
            unsafe_allow_html=True,
        )
    with insight_cols[1]:
        st.markdown(
            f'<div class="insight-card"><div class="insight-label">{tr("trends_title")}</div>'
            f'<div class="insight-value">{safe_html(rising["skill"])}</div>'
            f'<div class="insight-label">{rising["trend_pp_2014_2016"]:+.1f} percentage points</div></div>' if rising is not None else
            f'<div class="insight-card"><div class="insight-label">{tr("trends_title")}</div><div class="insight-value">N/A</div></div>',
            unsafe_allow_html=True,
        )
    with insight_cols[2]:
        salary_text = f"{median_salary:,.0f} {tr('salary_unit')}" if pd.notna(median_salary) else "N/A"
        st.markdown(
            f'<div class="insight-card"><div class="insight-label">{tr("salary")}</div>'
            f'<div class="insight-value">{salary_text}</div>'
            f'<div class="insight-label">{tr("salary_note")}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{tr('top_tools')}**")
        top_tools = tools_old.head(10).sort_values("share_old_%")
        fig = px.bar(top_tools, x="share_old_%", y="skill", orientation="h", color="share_old_%",
                     color_continuous_scale=["#E5EBD9", "#315F4C"], labels={"share_old_%": "%", "skill": ""})
        fig.update_layout(coloraxis_showscale=False)
        show_chart(style_chart(fig, 360), "overview_tools")
    with right:
        st.markdown(f"**{tr('distribution')}**")
        city_counts = jobs["city"].fillna("Unknown").value_counts().head(7).reset_index()
        city_counts.columns = ["city", "jobs"]
        fig = px.pie(city_counts, names="city", values="jobs", hole=.66,
                     color_discrete_sequence=["#315F4C", "#D66E4B", "#C6AD62", "#799486", "#AAB7A4", "#A38B73", "#60776B"])
        fig.update_traces(textposition="outside", textinfo="percent+label")
        show_chart(style_chart(fig, 360), "overview_cities")

    st.markdown(
        f'<div class="glass-card"><b>{tr("cairo_share")}: {greater_cairo:.0f}%</b>'
        f'<p style="color:#91a0b8;margin:.35rem 0 0">{tr("not_live")}</p></div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# Market explorer
# ---------------------------------------------------------------------

elif st.session_state.page == "market":
    section_heading(tr("market"), tr("explore"), tr("explore_desc"))

    if st.button(tr("clear"), key="reset_market_filters"):
        st.session_state["m_cats"] = CATEGORIES[:4]
        st.session_state["m_city"] = "All"
        st.session_state["m_levels"] = []

    f1, f2, f3 = st.columns(3)
    categories = f1.multiselect(tr("category"), CATEGORIES, default=CATEGORIES[:4], key="m_cats")
    city_options = ["All", "Cairo", "Giza", "Alexandria", "Other"]
    city_labels = {
        "All": tr("all"), "Cairo": "Cairo", "Giza": "Giza",
        "Alexandria": "Alexandria", "Other": tr("other"),
    }
    city_value = f2.selectbox(tr("city"), city_options, format_func=lambda x: city_labels[x], key="m_city")
    level_options = sorted(jobs["career_level"].dropna().unique())
    levels = f3.multiselect(tr("career_level"), level_options, default=[], key="m_levels")

    selected = jobs[jobs["job_category1"].isin(categories)] if categories else jobs.copy()
    if city_value == "Other":
        selected = selected[~selected["city"].isin(["Cairo", "Giza", "Alexandria"])]
    elif city_value != "All":
        selected = selected[selected["city"] == city_value]
    if levels:
        selected = selected[selected["career_level"].isin(levels)]

    if selected.empty:
        st.warning(tr("no_data"))
    else:
        if len(selected) < 30:
            st.info(tr("few_data"))
        salary = selected.loc[selected["salary_valid"], "salary_mid"]
        experience = selected["exp_min"].dropna()
        cols = st.columns(3)
        with cols[0]:
            metric_card(tr("jobs_found"), f"{len(selected):,}", "▤")
        with cols[1]:
            metric_card(tr("salary"), f"{salary.median():,.0f}" if len(salary) else "N/A", "¤")
        with cols[2]:
            metric_card(tr("median_exp"), f"{experience.median():.0f}" if len(experience) else "N/A", "◷")

        subset = js[js["job_id"].isin(set(selected["job_id"]))]
        counts = subset.groupby(["skill", "kind"])["job_id"].nunique().reset_index(name="jobs")
        counts["share_%"] = (counts["jobs"] / len(selected) * 100).round(1)

        left, right = st.columns(2)
        with left:
            st.markdown(f"**{tr('tools')}**")
            top = counts[counts["kind"] == "tool"].nlargest(12, "jobs").sort_values("share_%")
            if len(top):
                fig = px.bar(top, x="share_%", y="skill", orientation="h", color="share_%",
                             color_continuous_scale=["#E5EBD9", "#315F4C"], labels={"share_%": "%", "skill": ""})
                fig.update_layout(coloraxis_showscale=False)
                show_chart(style_chart(fig, max(300, 27 * len(top))), "market_tools")
        with right:
            st.markdown(f"**{tr('general')}**")
            top = counts[counts["kind"] == "concept"].nlargest(10, "jobs").sort_values("share_%")
            if len(top):
                fig = px.bar(top, x="share_%", y="skill", orientation="h", color="share_%",
                             color_continuous_scale=["#f2dfc9", "#D66E4B"], labels={"share_%": "%", "skill": ""})
                fig.update_layout(coloraxis_showscale=False)
                show_chart(style_chart(fig, max(300, 27 * len(top))), "market_general")

        st.markdown(f"**{tr('monthly')}**")
        monthly = selected.groupby("month").size().reset_index(name="ads")
        fig = px.area(monthly, x="month", y="ads", markers=True,
                      color_discrete_sequence=["#315F4C"], labels={"month": "", "ads": tr("jobs_label")})
        fig.update_traces(line_width=3, fillcolor="rgba(49,95,76,.13)")
        show_chart(style_chart(fig, 300), "market_monthly")

# ---------------------------------------------------------------------
# Skill trends
# ---------------------------------------------------------------------

elif st.session_state.page == "trends":
    section_heading(tr("trends"), tr("trends_title"), tr("trends_desc"))

    t1, t2 = st.columns([1, 2])
    kind_label = t1.radio(tr("show"), [tr("tool_option"), tr("general_option")], horizontal=True, key="t_kind")
    min_jobs = t2.slider(tr("minimum"), 100, 1000, 200, 50, key="t_min")
    kind = "tool" if kind_label == tr("tool_option") else "concept"

    trend_data = stats[
        (stats["kind"] == kind)
        & stats["trend_pp_2014_2016"].notna()
        & (stats["jobs_old"] >= min_jobs)
    ]
    if len(trend_data) < 4:
        st.warning(tr("no_data"))
    else:
        pick = pd.concat([
            trend_data.nlargest(8, "trend_pp_2014_2016"),
            trend_data.nsmallest(8, "trend_pp_2014_2016"),
        ]).drop_duplicates("skill").copy()
        pick["direction"] = np.where(pick["trend_pp_2014_2016"] >= 0, tr("rising"), tr("falling"))
        fig = px.bar(
            pick.sort_values("trend_pp_2014_2016"),
            x="trend_pp_2014_2016",
            y="skill",
            orientation="h",
            color="direction",
            color_discrete_map={tr("rising"): "#315F4C", tr("falling"): "#D66E4B"},
            labels={"trend_pp_2014_2016": tr("change"), "skill": "", "direction": ""},
        )
        show_chart(style_chart(fig, max(420, 27 * len(pick))), "skill_trends")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    section_heading(tr("trends"), tr("then_now"), tr("then_now_desc"))
    both = stats[
        (stats["kind"] == "tool")
        & stats["rank_old"].notna()
        & stats["rank_recent"].notna()
        & (stats["jobs_recent"] >= 15)
    ].copy()
    both["rank_gain"] = both["rank_old"] - both["rank_recent"]
    show = both.nlargest(10, "rank_gain")[["skill", "rank_old", "rank_recent", "rank_gain"]]
    if len(show):
        fig = go.Figure()
        for _, row in show.iterrows():
            fig.add_trace(go.Scatter(
                x=[row["rank_old"], row["rank_recent"]],
                y=[row["skill"], row["skill"]],
                mode="lines+markers",
                line=dict(color="#315F4C", width=3),
                marker=dict(size=10, color=["#C6AD62", "#315F4C"]),
                showlegend=False,
                hovertemplate=f"{row['skill']}<br>Rank: %{{x}}<extra></extra>",
            ))
        fig.update_xaxes(autorange="reversed", title="Rank (lower is better)")
        fig.update_yaxes(title="")
        show_chart(style_chart(fig, max(360, 35 * len(show))), "rank_comparison")

# ---------------------------------------------------------------------
# Career advisor
# ---------------------------------------------------------------------

elif st.session_state.page == "advisor":
    section_heading(tr("advisor"), tr("advisor_title"), tr("advisor_desc"))

    a1, a2 = st.columns([3, 1])
    all_skills = sorted(ENGINE["idf"])
    user_skills = a1.multiselect(
        tr("your_skills"),
        all_skills,
        default=[skill for skill in ["HTML", "CSS", "JavaScript"] if skill in ENGINE["idf"]],
        key="a_skills",
        placeholder=tr("search"),
    )
    exp_years = a2.slider(tr("experience"), 0, 10, 1, key="a_exp")
    user = set(user_skills)

    if not user:
        st.info(tr("no_skills"))
    else:
        roles = recommend_roles(user)
        st.markdown(f"### {tr('roles_fit')}")
        role_view = roles.rename(columns={
            "role": tr("role"), "fit_%": tr("fit"), "you_have": tr("you_have")
        })
        st.dataframe(role_view, hide_index=True, use_container_width=True)

        role_names = list(ENGINE["profiles"])
        default_role = roles.iloc[0]["role"]
        role = st.selectbox(
            tr("target_role"),
            role_names,
            index=role_names.index(default_role),
            key="a_role",
        )
        gap, coverage = skill_gap(user, role)

        coverage_col, gap_col = st.columns([1, 2])
        with coverage_col:
            st.markdown(f"**{tr('coverage')}**")
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=coverage,
                number={"suffix": "%", "font": {"color": "#1b2924", "size": 38}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#68766e"},
                    "bar": {"color": "#315F4C"},
                    "bgcolor": "#fffefa",
                    "borderwidth": 1,
                    "bordercolor": "#dce2d9",
                    "steps": [
                        {"range": [0, 50], "color": "#e9ede5"},
                        {"range": [50, 80], "color": "#dce9df"},
                        {"range": [80, 100], "color": "#c5dfce"},
                    ],
                },
            ))
            fig.update_layout(**CHART_LAYOUT, height=245)
            show_chart(fig, "coverage_gauge")
        with gap_col:
            st.markdown(f"**{tr('missing')}**")
            if len(gap):
                gap_plot = gap.sort_values("needed_in_%_of_jobs")
                fig = px.bar(
                    gap_plot, x="needed_in_%_of_jobs", y="skill", orientation="h",
                    color="needed_in_%_of_jobs", color_continuous_scale=["#f2dfc9", "#315F4C"],
                    labels={"needed_in_%_of_jobs": "%", "skill": ""},
                )
                fig.update_layout(coloraxis_showscale=False)
                show_chart(style_chart(fig, 245), "skill_gap")
                st.dataframe(gap.rename(columns={
                    "skill": tr("your_skills"),
                    "needed_in_%_of_jobs": tr("needed"),
                    "trend": tr("trend"),
                }), hide_index=True, use_container_width=True)

        st.markdown(f"### {tr('learning')}")
        path = learning_path(gap["skill"].head(4).tolist()) if len(gap) else pd.DataFrame()
        if len(path):
            path_view = path[["for_skill", "title", "institution", "level", "duration", "rating", "match"]].rename(columns={
                "for_skill": tr("missing"), "title": "Course", "institution": tr("institution"),
                "level": tr("level"), "duration": tr("duration"), "rating": tr("rating"), "match": tr("match"),
            })
            st.dataframe(path_view, hide_index=True, use_container_width=True)
        else:
            st.info(tr("no_courses"))

        st.markdown(f"### {tr('jobs_fit')}")
        recommendations = recommend_jobs(user, exp_years)
        if len(recommendations):
            rec_view = recommendations.rename(columns={
                "job_title": "Job title",
                "company": tr("company"),
                "city": tr("location"),
                "work_mode": tr("work_mode"),
                "min_exp": tr("experience"),
                "match_%": tr("match_pct"),
                "missing": tr("missing_skills"),
            })
            st.dataframe(rec_view, hide_index=True, use_container_width=True)
        else:
            st.info(tr("no_jobs"))

# ---------------------------------------------------------------------
# Methodology and limitations
# ---------------------------------------------------------------------

elif st.session_state.page == "method":
    section_heading(tr("method"), tr("method_title"), tr("not_live"))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"### {tr('data_title')}")
        st.markdown(
            """
            - Wuzzuf job ads, January 2014 – May 2016 (about 21,850 ads; 11,302 within the digital-economy scope).
            - A separate snapshot of 1,390 ads with no dates supplied.
            - O*NET technology skills (US Department of Labor).
            - Coursera course catalogue (2,792 courses).
            """
        )
        st.markdown(f"### {tr('methodology')}")
        st.markdown(
            """
            - Skills are extracted from ad text using a dictionary built from O*NET, Coursera, and employer tags, with rules for ambiguous words.
            - Job titles are grouped into 26 roles. Role profiles represent skills commonly found in ads for each role.
            - Job recommendations use an IDF-weighted match between a user's skills and each job's skill set.
            """
        )
    with c2:
        st.markdown(f"### {tr('quality')}")
        evaluation = pd.DataFrame({
            "Test": [
                "Job category classification (7 classes)",
                "Classifier: train 2014–15, test 2016",
                "Job recommender: same role in top 10",
                "Role recommender: right role in top 1 / top 3",
            ],
            "Result": ["72% accuracy (46% baseline), macro F1 0.58", "72% accuracy", "42% (5% random)", "38% / 64%"],
        })
        st.dataframe(evaluation, hide_index=True, use_container_width=True)

        st.markdown(f"### {tr('limitations')}")
        st.markdown(
            """
            - The main job-ad sample is historical; the separate snapshot has no dates. This is not a live view of today's vacancies.
            - Ads come from one platform and overrepresent Cairo and Giza.
            - Advertised salary ranges are in historical pounds and are not actual take-home pay or current salary estimates.
            - Historical skills come from ad text, while snapshot skills come from employer tags; percentages are not directly comparable.
            - About a quarter of the skills in role profiles have no matching Coursera course.
            - Tests use simulated users built from real ads, not real job seekers.
            """
        )

st.markdown(f'<div class="footer">{tr("footer")} · JobPulse</div>', unsafe_allow_html=True)
