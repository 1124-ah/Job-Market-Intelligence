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
    :root{
      --canvas:#F5F4F0;--paper:#FFFFFF;--ink:#17212B;--muted:#6E7B87;
      --navy:#111D2B;--navy-2:#1A2C3D;--teal:#36B6A3;--mint:#A9E4D6;
      --amber:#F2B66D;--rose:#E58E80;--line:#E4E8E8;
      --shadow:0 14px 38px rgba(24,39,54,.065);--shadow-hover:0 22px 48px rgba(24,39,54,.12);
    }
    html,body,[class*="css"]{font-family:'DM Sans','IBM Plex Sans Arabic',sans-serif}
    .stApp{background:var(--canvas);color:var(--ink)}
    [data-testid="stHeader"]{background:rgba(245,244,240,.92);backdrop-filter:blur(14px)}
    [data-testid="stSidebar"]{background:linear-gradient(180deg,#111D2B 0%,#182B3A 100%);border:0;border-right:1px solid rgba(255,255,255,.07);border-left:1px solid rgba(255,255,255,.07)}
    [data-testid="stSidebar"]>div{padding:1.65rem 1rem}
    [data-testid="stSidebar"] *{color:#EAF0F2}
    [data-testid="stSidebar"] .side-caption{color:#8DA3B0}
    .block-container{padding-top:1.35rem;padding-bottom:3.5rem;max-width:1500px}
    h1,h2,h3{color:var(--ink)!important;letter-spacing:-.04em}
    .brand{font-size:1.48rem;font-weight:800;letter-spacing:-.06em;color:#F5F8F7}.brand-dot{color:var(--teal)}
    .side-caption{color:#8DA3B0;font-size:.65rem;letter-spacing:.18em;font-weight:800;margin:1.75rem 0 .75rem;text-transform:uppercase}
    .hero-shell{position:relative;isolation:isolate;display:grid;grid-template-columns:1.02fr .98fr;align-items:center;gap:1rem;min-height:360px;overflow:hidden;border-radius:28px;padding:2.7rem 3rem;margin:0 0 2.15rem;background:radial-gradient(ellipse at 78% 44%,rgba(54,182,163,.2),transparent 32%),radial-gradient(ellipse at 14% 110%,rgba(229,142,128,.17),transparent 35%),linear-gradient(120deg,#101C2A 0%,#192E40 58%,#1D3B4A 100%);border:1px solid rgba(255,255,255,.1);box-shadow:0 26px 65px rgba(17,29,43,.18)}
    .hero-shell:before{content:"";position:absolute;z-index:-1;width:430px;height:430px;right:-190px;top:-280px;border:1px solid rgba(169,228,214,.19);border-radius:50%;box-shadow:0 0 0 34px rgba(169,228,214,.035),0 0 0 74px rgba(169,228,214,.025),0 0 0 118px rgba(169,228,214,.018)}
    .hero-shell:after{content:"";position:absolute;z-index:-1;width:210px;height:210px;left:34%;bottom:-175px;border-radius:50%;background:rgba(242,182,109,.12);filter:blur(2px)}
    .hero-copy{position:relative;z-index:2;max-width:650px;padding:1rem 0}
    .hero-kicker{display:inline-flex;align-items:center;gap:9px;color:var(--mint);font-size:.67rem;font-weight:800;letter-spacing:.19em;margin-bottom:1.15rem;text-transform:uppercase}
    .hero-kicker:before{content:"";width:22px;height:2px;background:var(--teal);border-radius:4px}
    .hero-title{color:#F7FAF8!important;font-size:clamp(2.3rem,4.5vw,4.05rem);line-height:1.04;font-weight:800;letter-spacing:-.07em;margin:0}
    .hero-title span{background:linear-gradient(95deg,#A9E4D6 0%,#67CCBA 58%,#F2B66D 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
    .hero-desc{color:#B9C8CD;font-size:.98rem;max-width:570px;line-height:1.9;margin:1.2rem 0 0}
    .hero-foot{display:flex;align-items:center;gap:.7rem;margin-top:1.7rem;color:#9EB1B9;font-size:.73rem;font-weight:600}
    .hero-pulse{width:7px;height:7px;border-radius:50%;background:#65D6C1;box-shadow:0 0 0 5px rgba(101,214,193,.12)}
    .hero-stage{position:relative;z-index:1;min-width:0;height:320px}
    .section-kicker{color:#278F82;font-size:.66rem;font-weight:800;letter-spacing:.18em;margin:1.8rem 0 .42rem;text-transform:uppercase}
    .section-title{font-size:1.7rem;font-weight:800;margin:0 0 .42rem;color:var(--ink)}
    .section-desc{color:var(--muted);margin:0 0 1.35rem;font-size:.93rem;line-height:1.75}
    .metric-card{position:relative;isolation:isolate;overflow:hidden;background:linear-gradient(145deg,#fff 0%,#FBFCFA 100%);border:1px solid #E6EBE8;border-radius:19px;padding:1.35rem 1.4rem;min-height:142px;box-shadow:var(--shadow);animation:softRise .58s both;transition:transform .25s ease,box-shadow .25s ease,border-color .25s ease}
    .metric-card:before{content:"";position:absolute;z-index:-1;width:100px;height:100px;right:-42px;top:-48px;border-radius:50%;background:radial-gradient(circle,rgba(54,182,163,.13),rgba(54,182,163,0) 70%);transition:transform .35s ease}
    .metric-card:after{content:"";position:absolute;left:0;bottom:0;height:3px;width:100%;background:linear-gradient(90deg,var(--teal),var(--amber));transform:scaleX(.12);transform-origin:left;transition:transform .3s ease}
    .metric-card:hover{transform:translateY(-5px);border-color:#C6E4DC;box-shadow:var(--shadow-hover)}
    .metric-card:hover:before{transform:scale(1.8)}.metric-card:hover:after{transform:scaleX(1)}
    .metric-label{color:#71808A;font-size:.77rem;font-weight:650;margin-bottom:.7rem}
    .metric-value{color:#172B37;font-size:2.08rem;font-weight:800;letter-spacing:-.065em}
    .metric-icon{float:right;color:#269C8C;font-size:1.15rem}
    .glass-card{background:linear-gradient(110deg,#E5F2EE,#F1F4EC);border:1px solid #D5E8E0;border-radius:17px;padding:1.3rem 1.45rem;color:#1B3B3A}
    .insight-card{position:relative;overflow:hidden;background:#fff;border:1px solid #E5EAE7;border-radius:18px;padding:1.25rem 1.3rem;height:100%;box-shadow:var(--shadow);transition:transform .22s ease,box-shadow .22s ease}
    .insight-card:before{content:"";position:absolute;width:76px;height:76px;right:-35px;bottom:-38px;border:1px solid rgba(54,182,163,.2);border-radius:50%;box-shadow:0 0 0 12px rgba(54,182,163,.035)}
    .insight-card:hover{transform:translateY(-4px);box-shadow:var(--shadow-hover)}
    .insight-label{color:#71808A;font-size:.75rem;margin-bottom:.48rem}.insight-value{color:#208C7E;font-size:1.23rem;font-weight:800;overflow-wrap:anywhere}
    .stButton>button{border-radius:11px;border:1px solid #DCE5E1;background:#fff;color:#23453F;font-weight:700;min-height:44px;transition:all .2s ease}
    .stButton>button:hover{border-color:#73C8B7;color:#176F64;background:#F3FBF8;transform:translateY(-1px);box-shadow:0 7px 18px rgba(32,140,126,.1)}
    .stButton>button[kind="primary"]{background:linear-gradient(110deg,#1F8F82,#277E79);color:#fff;border-color:#278E81;box-shadow:0 7px 18px rgba(32,140,126,.2)}
    div[data-baseweb="select"]>div,.stTextInput input,.stMultiSelect div[data-baseweb="select"]{background:#fff!important;border-color:#DCE5E1!important;border-radius:10px}
    [data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid #E3EAE6;border-radius:15px;overflow:hidden;background:#fff;box-shadow:var(--shadow)}
    .stAlert{border-radius:13px}.footer{color:#7A8990;font-size:.77rem;text-align:center;padding:2.2rem 0 .5rem;border-top:1px solid #E1E7E3;margin-top:3rem}
    .stPlotlyChart{animation:chartIn .55s ease both}.stPlotlyChart>div{border-radius:16px}
    [data-testid="stSidebar"] .stButton>button{min-height:46px;text-align:left;padding:.68rem .9rem;border-radius:12px;justify-content:flex-start;background:transparent;border-color:transparent;color:#D2DEE0}
    [data-testid="stSidebar"] .stButton>button:hover{background:rgba(255,255,255,.075);border-color:rgba(255,255,255,.08);color:#fff;transform:translateX(2px)}
    [data-testid="stSidebar"] .stButton>button[kind="primary"]{background:linear-gradient(110deg,#238F83,#286F73)!important;color:#fff!important;border-color:rgba(169,228,214,.3)!important;box-shadow:0 8px 20px rgba(0,0,0,.16)}
    .stButton>button:focus-visible,input:focus-visible,textarea:focus-visible,[data-baseweb="select"]:focus-within{outline:3px solid rgba(54,182,163,.28)!important;outline-offset:2px}
    [data-testid="stAppViewContainer"] .hero-copy{text-align:right}[data-testid="stAppViewContainer"] .metric-icon{float:left}
    [data-testid="stAppViewContainer"] .brand{letter-spacing:0}[data-testid="stSidebar"] .stButton>button{text-align:right}
    @keyframes softRise{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
    @keyframes chartIn{from{opacity:.35;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;scroll-behavior:auto!important}}
    @media(max-width:900px){.hero-shell{grid-template-columns:1fr;padding:2rem 1.65rem}.hero-stage{height:260px;order:2}.hero-title{font-size:2.7rem}}
    @media(max-width:700px){.hero-shell{padding:1.55rem 1.2rem;border-radius:20px}.hero-stage{height:220px}.metric-value{font-size:1.6rem}.block-container{padding-left:1rem;padding-right:1rem}}
    :root{--canvas:#F2F5F7;--ink:#142B3B;--teal:#168C82;--mint:#BCE9DD;--amber:#D9A45B;--line:#DFE7E9}
    .stApp{background:linear-gradient(180deg,#F7F9FA,#F0F3F5)}
    [data-testid="stSidebar"]{background:linear-gradient(165deg,#102536,#17394A 60%,#1C4850)}
    .block-container{max-width:1440px;padding-top:1.1rem}
    .metric-card,.insight-card{border:1px solid #E2E9EB;border-radius:17px;box-shadow:0 10px 28px rgba(16,37,54,.055);background:#fff}
    .metric-card:after{background:linear-gradient(90deg,#168C82,#72C6B1,#E5B56E)}
    .metric-value{color:#142B3B}.metric-icon,.insight-value,.section-kicker{color:#168C82}
    .stPlotlyChart{background:#fff;border:1px solid #E4EAEC;border-radius:17px;padding:7px;box-shadow:0 9px 26px rgba(16,37,54,.035)}
    .stButton>button{border-radius:12px;min-height:44px;font-weight:700;transition:transform .2s ease,box-shadow .2s ease}
    .stButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 18px rgba(22,140,130,.1)}
    [data-testid="stSidebar"] .stButton>button{border-radius:13px;min-height:48px}
    @media(prefers-reduced-motion:reduce){.metric-card,.insight-card,.stPlotlyChart{animation:none!important;transition:none!important}}

    /* JobPulse structural redesign */
    .jp-masthead{display:flex;align-items:flex-end;justify-content:space-between;gap:20px;padding:12px 3px 20px;margin-bottom:3px}
    .jp-overline{font-size:10px;font-weight:850;letter-spacing:2.2px;color:#168C82}
    .jp-overline i{font-style:normal;color:#D9A45B;padding:0 5px}
    .jp-mast-title{font-size:clamp(22px,2.5vw,34px);font-weight:800;letter-spacing:-1.35px;line-height:1.18;color:#142B3B;margin-top:8px}
    .jp-mast-title em{font-style:normal;color:#168C82}
    .jp-mast-meta{display:flex;align-items:center;gap:8px;white-space:nowrap;border:1px solid #DDE7E8;background:#fff;border-radius:999px;padding:9px 13px;color:#6C7D86;font-size:9px;font-weight:800;letter-spacing:1px;box-shadow:0 5px 16px rgba(16,37,54,.035)}
    .jp-mast-meta b{color:#142B3B;border-left:1px solid #E2E9EB;padding-left:9px}
    .jp-data-dot,.jp-live-dot{width:7px;height:7px;border-radius:50%;background:#168C82;display:inline-block;box-shadow:0 0 0 4px rgba(22,140,130,.12)}
    .jp-side-intro{margin:14px 2px 25px;padding:14px 13px;border:1px solid rgba(188,233,221,.17);border-radius:13px;background:linear-gradient(135deg,rgba(255,255,255,.09),rgba(255,255,255,.025));color:#DDF3EC;font-size:9px;font-weight:850;letter-spacing:1.25px;line-height:2}
    .jp-side-intro small{font-size:11px;letter-spacing:0;color:#9FB8BE;font-weight:500}
    .jp-side-intro .jp-live-dot{margin-right:8px;background:#71D3B7}
    [data-testid="stSidebar"] .stButton>button{border:1px solid transparent!important;background:rgba(255,255,255,.035)!important;color:#D6E2E4!important;text-align:left!important;transition:all .22s ease!important}
    [data-testid="stSidebar"] .stButton>button:hover{background:rgba(255,255,255,.10)!important;border-color:rgba(188,233,221,.2)!important;transform:translateX(3px)}
    [data-testid="stSidebar"] .stButton>button[kind="primary"]{background:linear-gradient(100deg,#168C82,#226D70)!important;color:white!important;border-color:rgba(188,233,221,.2)!important}
    .metric-card{position:relative;overflow:hidden;min-height:142px;padding:20px 21px!important;border:1px solid #E2E9EB!important;border-radius:17px!important;background:linear-gradient(145deg,#fff 0%,#F9FCFB 100%)!important;box-shadow:0 8px 25px rgba(16,37,54,.045)!important;transition:transform .22s ease,box-shadow .22s ease!important}
    .metric-card:hover{transform:translateY(-4px);box-shadow:0 16px 34px rgba(16,37,54,.10)!important}
    .metric-card:before{content:"";position:absolute;right:-22px;top:-28px;width:92px;height:92px;border-radius:50%;background:rgba(22,140,130,.055)}
    .metric-card:after{height:3px!important;background:linear-gradient(90deg,#168C82,#9ADBCB,#D9A45B)!important}
    .metric-value{font-size:clamp(25px,2.2vw,34px)!important;letter-spacing:-1px}
    .insight-card{transition:transform .2s ease,box-shadow .2s ease!important}
    .insight-card:hover{transform:translateY(-3px);box-shadow:0 14px 28px rgba(16,37,54,.09)!important}
    .stPlotlyChart{transition:box-shadow .2s ease,border-color .2s ease}
    .stPlotlyChart:hover{border-color:#C4DCD7;box-shadow:0 14px 30px rgba(16,37,54,.075)}
    @keyframes jpFadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
    .metric-card,.insight-card{animation:jpFadeUp .55s ease both}
    @media(max-width:700px){.jp-masthead{align-items:flex-start;flex-direction:column}.jp-mast-meta{font-size:8px}.jp-mast-title{font-size:24px}}
    @media(prefers-reduced-motion:reduce){.metric-card,.insight-card{animation:none!important;transition:none!important}}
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
    font=dict(color="#52636D", family="DM Sans, IBM Plex Sans Arabic, sans-serif"),
    margin=dict(l=12, r=12, t=18, b=12),
    hoverlabel=dict(bgcolor="#111D2B", font_color="#F7FAF8"),
)

def style_chart(fig, height=340):
    fig.update_layout(**CHART_LAYOUT, height=height)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(32,140,126,.13)", zeroline=False)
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
    st.markdown('<div class="jp-side-intro"><span class="jp-live-dot"></span> EGYPT LABOUR MARKET<br><small>Skills intelligence platform</small></div>', unsafe_allow_html=True)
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

st.markdown(
    '<div class="jp-masthead"><div><span class="jp-overline">JOBPULSE <i>/</i> MARKET INTELLIGENCE</span><div class="jp-mast-title">Understand the market. <em>Own your next move.</em></div></div><div class="jp-mast-meta"><span class="jp-data-dot"></span> HISTORICAL DATASET <b>EGYPT</b></div></div>',
    unsafe_allow_html=True,
)

components.html(
    """
    <div id="jp-hero" style="position:relative;isolation:isolate;overflow:hidden;height:360px;border-radius:26px;background:radial-gradient(ellipse at 76% 48%,rgba(54,182,163,.19),transparent 33%),radial-gradient(ellipse at 12% 110%,rgba(229,142,128,.16),transparent 35%),linear-gradient(120deg,#101C2A 0%,#192E40 58%,#1D3B4A 100%);font-family:'DM Sans','IBM Plex Sans Arabic',sans-serif;color:#F7FAF8">
      <div style="position:absolute;inset:0;pointer-events:none;background-image:linear-gradient(rgba(255,255,255,.025) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.025) 1px,transparent 1px);background-size:34px 34px;mask-image:linear-gradient(90deg,transparent,#000 45%,#000)"></div>
      <div style="position:absolute;z-index:2;left:5.5%;top:50%;transform:translateY(-50%);width:48%;max-width:590px;text-align:__HERO_ALIGN__;direction:__HERO_DIR__">
        <div style="display:inline-flex;align-items:center;gap:9px;color:#A9E4D6;font-size:10px;font-weight:800;letter-spacing:2.5px;text-transform:uppercase;margin-bottom:19px"><span style="width:22px;height:2px;background:#36B6A3;display:inline-block"></span>__HERO_EYEBROW__</div>
        <div style="font-size:clamp(31px,4vw,53px);line-height:1.06;font-weight:800;letter-spacing:-2.8px;color:#F7FAF8">__HERO_TITLE__<br><span style="background:linear-gradient(95deg,#A9E4D6,#67CCBA 58%,#F2B66D);-webkit-background-clip:text;background-clip:text;color:transparent">__HERO_ACCENT__</span></div>
        <div style="margin-top:18px;max-width:500px;color:#B9C8CD;font-size:14px;line-height:1.9">__HERO_DESC__</div>
        <div style="display:flex;align-items:center;gap:9px;margin-top:24px;color:#9EB1B9;font-size:11px;font-weight:600"><span style="width:7px;height:7px;border-radius:50%;background:#65D6C1;box-shadow:0 0 0 5px rgba(101,214,193,.12)"></span>__HERO_NOTE__</div>
      </div>
      <div id="jp-visual" style="position:absolute;right:0;top:0;width:53%;height:100%;overflow:hidden"></div>
      <div style="position:absolute;right:5%;top:13%;z-index:3;padding:8px 11px;border:1px solid rgba(169,228,214,.2);border-radius:9px;background:rgba(255,255,255,.055);backdrop-filter:blur(10px);color:#C5E8DF;font-size:9px;letter-spacing:1.4px;font-weight:800">SKILL INTELLIGENCE</div>
      <div style="position:absolute;right:7%;bottom:12%;z-index:3;padding:8px 11px;border:1px solid rgba(242,182,109,.23);border-radius:9px;background:rgba(255,255,255,.055);backdrop-filter:blur(10px);color:#F5D3A9;font-size:9px;letter-spacing:1.4px;font-weight:800">CAREER DISCOVERY</div>
    </div>
    <script type="module">
    import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js';
    const root=document.getElementById('jp-visual');
    try{
      const scene=new THREE.Scene();
      const camera=new THREE.PerspectiveCamera(34,root.clientWidth/root.clientHeight,.1,100);
      camera.position.set(0,0,7.2);
      const renderer=new THREE.WebGLRenderer({alpha:true,antialias:true,powerPreference:'low-power'});
      renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.6));
      renderer.setSize(root.clientWidth,root.clientHeight);
      root.appendChild(renderer.domElement);
      renderer.domElement.style.cssText='position:absolute;inset:0;width:100%;height:100%;outline:none';
      const rig=new THREE.Group();scene.add(rig);
      // Translucent sculptural core with a luminous inner shell.
      const shell=new THREE.Mesh(new THREE.IcosahedronGeometry(1.12,4),new THREE.MeshPhysicalMaterial({color:0x54BDAA,metalness:.28,roughness:.2,transmission:.35,thickness:.8,transparent:true,opacity:.48,clearcoat:1,clearcoatRoughness:.12}));
      rig.add(shell);
      const wire=new THREE.Mesh(new THREE.IcosahedronGeometry(1.22,2),new THREE.MeshBasicMaterial({color:0xA9E4D6,wireframe:true,transparent:true,opacity:.27}));
      rig.add(wire);
      // Sculptural orbit rings at different inclinations.
      const ringColors=[0xA9E4D6,0xF2B66D,0xE58E80,0x57C5B1];
      for(let i=0;i<4;i++){
        const ring=new THREE.Mesh(new THREE.TorusGeometry(1.58+i*.105,.012,10,180),new THREE.MeshStandardMaterial({color:ringColors[i],metalness:.55,roughness:.24,transparent:true,opacity:.8}));
        ring.rotation.set(.65+i*.43,.25+i*.35,.35+i*.57);
        rig.add(ring);
      }
      // Floating satellites with soft halos.
      const satelliteData=[[-1.72,.55,.18,.11,0xF2B66D],[1.68,.78,-.15,.085,0xA9E4D6],[1.5,-.92,.22,.12,0xE58E80],[-1.35,-1.05,-.25,.075,0x72D4C1]];
      for(const [x,y,z,r,c] of satelliteData){
        const node=new THREE.Mesh(new THREE.SphereGeometry(r,24,24),new THREE.MeshStandardMaterial({color:c,emissive:c,emissiveIntensity:.28,metalness:.45,roughness:.22}));
        node.position.set(x,y,z);rig.add(node);
      }
      // Tiny constellation dust, deliberately sparse.
      const dust=[];
      for(let i=0;i<220;i++){
        const radius=2.0+Math.random()*1.35,theta=Math.random()*Math.PI*2,phi=Math.acos(2*Math.random()-1);
        dust.push(radius*Math.sin(phi)*Math.cos(theta),radius*Math.cos(phi),radius*Math.sin(phi)*Math.sin(theta));
      }
      const dustGeo=new THREE.BufferGeometry();dustGeo.setAttribute('position',new THREE.Float32BufferAttribute(dust,3));
      const stars=new THREE.Points(dustGeo,new THREE.PointsMaterial({color:0xB9DCD5,size:.018,transparent:true,opacity:.55,sizeAttenuation:true}));
      scene.add(stars);
      scene.add(new THREE.AmbientLight(0xffffff,.8));
      const key=new THREE.PointLight(0x66D8C2,3.2,9);key.position.set(2,2,4);scene.add(key);
      const warm=new THREE.PointLight(0xF2B66D,1.6,8);warm.position.set(-3,-1,2);scene.add(warm);
      const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      let px=0,py=0,visible=true;
      root.addEventListener('pointermove',e=>{const r=root.getBoundingClientRect();px=((e.clientX-r.left)/r.width-.5)*.35;py=((e.clientY-r.top)/r.height-.5)*.25;},{passive:true});
      new ResizeObserver(()=>{const w=root.clientWidth,h=root.clientHeight;if(w&&h){camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h);}}).observe(root);
      new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;}).observe(root);
      let tick=0;
      function animate(){
        if(visible){
          tick+=.008;
          if(!reduced){
            rig.rotation.y+=.0022;
            rig.rotation.x+=(py-rig.rotation.x)*.018;
            rig.rotation.z+=(px-rig.rotation.z)*.018;
            shell.scale.setScalar(1+Math.sin(tick)*.018);
            stars.rotation.y-=.00025;
          }
          renderer.render(scene,camera);
        }
        if(!reduced)requestAnimationFrame(animate);
      }
      animate();
    }catch(error){
      root.innerHTML='<div style="position:absolute;inset:12%;border:1px solid rgba(169,228,214,.2);border-radius:50%;box-shadow:0 0 0 24px rgba(169,228,214,.035),0 0 0 60px rgba(169,228,214,.025)"></div>';
    }
    </script>
    """.replace("__HERO_ALIGN__", "right" if is_ar else "left")
    .replace("__HERO_DIR__", "rtl" if is_ar else "ltr")
    .replace("__HERO_EYEBROW__", safe_html(tr("eyebrow")))
    .replace("__HERO_TITLE__", safe_html(tr("hero_title")))
    .replace("__HERO_ACCENT__", safe_html(tr("hero_accent")))
    .replace("__HERO_DESC__", safe_html(tr("hero_desc")))
    .replace("__HERO_NOTE__", safe_html(tr("not_live"))),
    height=380,
    scrolling=False,
)

action_left, action_right, action_space = st.columns([1.05, 1.05, 3.2])
with action_left:
    if st.button(tr("explore"), key="hero_go_market", use_container_width=True, type="primary"):
        st.session_state.page = "market"
        st.rerun()
with action_right:
    if st.button(tr("advisor"), key="hero_go_advisor", use_container_width=True):
        st.session_state.page = "advisor"
        st.rerun()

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
    st.markdown('<div class="hero-topline"><span>INTELLIGENCE EXPLORER</span><span>Interactive market signals</span></div>', unsafe_allow_html=True)
    control_a, control_b, control_space = st.columns([1.25, 1, 2.2])
    available_kinds = sorted(stats["kind"].dropna().unique().tolist())
    default_kind = "tool" if "tool" in available_kinds else available_kinds[0]
    kind_choice = control_a.selectbox(
        tr("tools") + " / " + tr("general"),
        available_kinds,
        index=available_kinds.index(default_kind),
        format_func=lambda value: tr("tools") if value == "tool" else tr("general"),
        key="overview_skill_kind",
    )
    top_n = control_b.select_slider(
        "Top skills / أعلى المهارات",
        options=[5, 8, 10, 15, 20],
        value=10,
        key="overview_skill_depth",
    )
    left, right = st.columns([1.35, 1])
    with left:
        chart_title = tr("top_tools") if kind_choice == "tool" else tr("top_skills")
        st.markdown(f"**{chart_title}**")
        selected_skills = stats[stats["kind"] == kind_choice].sort_values("jobs_old", ascending=False)
        top_tools = selected_skills.head(top_n).sort_values("share_old_%")
        fig = px.bar(top_tools, x="share_old_%", y="skill", orientation="h", color="share_old_%",
                     color_continuous_scale=["#DDF3EC", "#258F82"], labels={"share_old_%": "%", "skill": ""})
        fig.update_layout(coloraxis_showscale=False)
        show_chart(style_chart(fig, 360), "overview_tools")
    with right:
        st.markdown(f"**{tr('distribution')}**")
        city_counts = jobs["city"].fillna("Unknown").value_counts().head(7).reset_index()
        city_counts.columns = ["city", "jobs"]
        fig = px.pie(city_counts, names="city", values="jobs", hole=.66,
                     color_discrete_sequence=["#258F82", "#E58E80", "#F2B66D", "#76B9AD", "#B9C9C3", "#C19A83", "#5F7D85"])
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
                             color_continuous_scale=["#DDF3EC", "#258F82"], labels={"share_%": "%", "skill": ""})
                fig.update_layout(coloraxis_showscale=False)
                show_chart(style_chart(fig, max(300, 27 * len(top))), "market_tools")
        with right:
            st.markdown(f"**{tr('general')}**")
            top = counts[counts["kind"] == "concept"].nlargest(10, "jobs").sort_values("share_%")
            if len(top):
                fig = px.bar(top, x="share_%", y="skill", orientation="h", color="share_%",
                             color_continuous_scale=["#f2dfc9", "#E58E80"], labels={"share_%": "%", "skill": ""})
                fig.update_layout(coloraxis_showscale=False)
                show_chart(style_chart(fig, max(300, 27 * len(top))), "market_general")

        st.markdown(f"**{tr('monthly')}**")
        monthly = selected.groupby("month").size().reset_index(name="ads")
        fig = px.area(monthly, x="month", y="ads", markers=True,
                      color_discrete_sequence=["#258F82"], labels={"month": "", "ads": tr("jobs_label")})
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
            color_discrete_map={tr("rising"): "#258F82", tr("falling"): "#E58E80"},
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
                line=dict(color="#258F82", width=3),
                marker=dict(size=10, color=["#F2B66D", "#258F82"]),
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
                    "bar": {"color": "#258F82"},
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
                    color="needed_in_%_of_jobs", color_continuous_scale=["#f2dfc9", "#258F82"],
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
