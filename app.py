import math
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Egypt Digital Jobs Intelligence", page_icon="📊", layout="wide")

import os
D = "data/processed/" if os.path.exists("data/processed/job_pool.csv") else ""
N_RECENT = 1390
CATEGORIES = [
    "IT/Software Development", "Marketing", "Creative/Design", "Customer Service/Support",
    "Sales/Retail/Business Development", "Engineering", "Project/Program Management",
]


@st.cache_data
def load_market():
    jobs = pd.read_csv(D + "dashboard_jobs.csv", dtype={"job_id": str})
    js = pd.read_csv(D + "job_skills.csv", dtype={"job_id": str})
    stats = pd.read_csv(D + "skill_stats.csv")
    js["skill"] = js["skill"].replace({"APIS": "API", "Social media sites": "Social Media"})
    js = js[(js["period"] == "2014-2016") & (~js["is_generic"])].drop_duplicates(["job_id", "skill"])
    js = js.merge(stats[["skill", "kind"]], on="skill", how="left")
    return jobs, js, stats


@st.cache_resource
def load_engine():
    idf = pd.read_csv(D + "skill_idf.csv")
    pool = pd.read_csv(D + "job_pool.csv", dtype={"job_id": str})
    pool["skill_list"] = pool["skills"].fillna("").str.split(" | ", regex=False)
    prof = pd.read_csv(D + "role_profiles.csv")
    courses = pd.read_csv(D + "coursera_clean.csv")
    rows = [(cid, t.lower().strip()) for cid, s in zip(courses["course_id"], courses["skills"])
            for t in str(s).split(" | ")]
    course_skill = pd.DataFrame(rows, columns=["course_id", "cskill"])
    return {
        "idf": dict(zip(idf["skill"], idf["idf"])),
        "pool": pool,
        "profiles": {r: g.set_index("skill")["share_%"] for r, g in prof.groupby("role")},
        "courses": courses.set_index("course_id"),
        "course_skill": course_skill,
        "cskill_set": set(course_skill["cskill"]),
    }


jobs, js, stats = load_market()
E = load_engine()
trend_map = stats.set_index("skill")["trend_pp_2014_2016"]
LEVEL_RANK = {"Beginner": 0, "Mixed": 1, "Intermediate": 2, "Advanced": 3}


def recommend_roles(user, top_n=3):
    rows = []
    for role, prof in E["profiles"].items():
        have = [s for s in prof.index if s in user]
        rows.append({"role": role, "fit_%": round(prof[have].sum() / prof.sum() * 100), "you_have": ", ".join(have)})
    return pd.DataFrame(rows).sort_values("fit_%", ascending=False).head(top_n)


def skill_gap(user, role, top_n=6):
    prof = E["profiles"][role]
    missing = prof[[s for s in prof.index if s not in user]].head(top_n)
    out = pd.DataFrame({"skill": missing.index, "needed_in_%_of_jobs": missing.values.round(0)})

    def tag(s):
        t = trend_map.get(s)
        if pd.isna(t):
            return ""
        return "rising" if t >= 0.5 else ("falling" if t <= -0.5 else "stable")

    out["trend"] = out["skill"].map(tag)
    coverage = round(prof[[s for s in prof.index if s in user]].sum() / prof.sum() * 100)
    return out, coverage


def courses_for(skill, n=2):
    key = skill.lower()
    cs = E["course_skill"]
    ids = cs.loc[cs["cskill"] == key, "course_id"].unique()
    kind = "exact"
    if len(ids) == 0:
        if len(key) < 3:
            return pd.DataFrame()
        rx = re.compile(r"\b" + re.escape(key) + r"\b")
        related = [c for c in E["cskill_set"] if rx.search(c)]
        ids = cs.loc[cs["cskill"].isin(related), "course_id"].unique()
        kind = "related"
    if len(ids) == 0:
        return pd.DataFrame()
    c = E["courses"].loc[ids].copy()
    c["lvl"] = c["level"].map(LEVEL_RANK)
    c["in_title"] = c["title"].str.lower().str.contains(r"\b" + re.escape(key) + r"\b", regex=True)
    c = c.sort_values(["in_title", "lvl", "rating", "reviews"], ascending=[False, True, False, False]).head(n)
    c["match"] = kind
    return c.reset_index()[["title", "institution", "level", "duration", "rating", "match"]]


def learning_path(skills):
    rows, used = [], set()
    for s in skills:
        c = courses_for(s, 4)
        if len(c):
            c = c[~c["title"].isin(used)].head(1)
        if len(c):
            used.update(c["title"])
            rows.append(c.assign(for_skill=s))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def recommend_jobs(user, exp_years, top_n=5):
    idf = E["idf"]
    u2 = sum(idf[s] ** 2 for s in user)
    rows = []
    for _, r in E["pool"].iterrows():
        S = set(r["skill_list"])
        matched = S & user
        if not matched:
            continue
        if pd.notna(r["exp_min"]) and r["exp_min"] > exp_years + 1:
            continue
        total = sum(idf[s] for s in S)
        cover = sum(idf[s] for s in matched) / total
        cos = sum(idf[s] ** 2 for s in matched) / (math.sqrt(sum(idf[s] ** 2 for s in S)) * math.sqrt(u2) + 1e-9)
        rows.append({
            "job_title": r["job_title"], "company": r["company"], "city": r["city"],
            "work_mode": r["work_mode"], "min_exp": r["exp_min"], "match_%": round(cover * 100),
            "missing": ", ".join(sorted(S - user)), "_score": 0.5 * cover + 0.5 * cos,
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("_score", ascending=False).head(top_n).drop(columns="_score")


def hbar(df, x, y, color="#1f77b4", title=""):
    return (alt.Chart(df).mark_bar(color=color)
            .encode(x=alt.X(x, title=title), y=alt.Y(y, sort="-x", title=None))
            .properties(height=max(120, 26 * len(df))))


st.title("📊 Egypt Digital Economy - Job Market Intelligence")
st.caption("Skills, roles and learning paths for digital-economy jobs in Egypt, built from Wuzzuf job ads "
           "(2014-2016 sample + a recent snapshot), O*NET technology data and Coursera courses.")

tab_overview, tab_market, tab_trends, tab_advisor, tab_method = st.tabs(
    ["Overview", "Market Explorer", "Skill Trends", "Career Advisor", "Methodology & Limits"])

with tab_overview:
    tools_old = stats[stats["kind"] == "tool"].sort_values("jobs_old", ascending=False)
    tracked = stats[(stats["kind"] == "tool") & stats["trend_pp_2014_2016"].notna()]
    rising = tracked.sort_values("trend_pp_2014_2016", ascending=False).iloc[0]
    greater_cairo = jobs["city"].isin(["Cairo", "Giza"]).mean() * 100
    median_salary = jobs.loc[jobs["salary_valid"], "salary_mid"].median()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Job ads analysed", f"{len(jobs) + N_RECENT:,}")
    c2.metric("Skills tracked", f"{len(stats):,}")
    c3.metric("Role profiles", len(E["profiles"]))
    c4.metric("Courses linked", f"{len(E['courses']):,}")

    st.subheader("What the data says")
    st.markdown(
        f"- **{tools_old.iloc[0]['skill']}** is the most requested tool "
        f"({tools_old.iloc[0]['share_old_%']:.0f}% of 2014-2016 ads), followed by "
        f"**{tools_old.iloc[1]['skill']}** and **{tools_old.iloc[2]['skill']}**.\n"
        f"- **{rising['skill']}** grew the most between 2014 and 2016 "
        f"({rising['trend_pp_2014_2016']:+.1f} percentage points of ads).\n"
        f"- **{greater_cairo:.0f}%** of these digital job ads are in Cairo and Giza.\n"
        f"- The median advertised salary was **{median_salary:,.0f} EGP/month** (2014-2016 prices).\n"
        "- Python, React and AWS moved up sharply in the ranking of tools in the recent snapshot."
    )
    st.info("The main job sample covers Jan 2014 - May 2016 and the recent snapshot has no dates. "
            "Figures describe job ads on one platform, not the whole labour market. See the Methodology tab.")

with tab_market:
    f1, f2, f3 = st.columns(3)
    cats = f1.multiselect("Job category", CATEGORIES, default=CATEGORIES[:4], key="m_cats")
    city = f2.selectbox("City", ["All", "Cairo", "Giza", "Alexandria", "Other"], key="m_city")
    levels = f3.multiselect("Career level", sorted(jobs["career_level"].dropna().unique()),
                            default=[], key="m_levels")

    sel = jobs[jobs["job_category1"].isin(cats)] if cats else jobs
    if city == "Other":
        sel = sel[~sel["city"].isin(["Cairo", "Giza", "Alexandria"])]
    elif city != "All":
        sel = sel[sel["city"] == city]
    if levels:
        sel = sel[sel["career_level"].isin(levels)]

    if sel.empty:
        st.warning("No jobs match these filters.")
    else:
        if len(sel) < 30:
            st.warning(f"Only {len(sel)} jobs match these filters. Treat the numbers as indicative.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Jobs", f"{len(sel):,}")
        sal = sel.loc[sel["salary_valid"], "salary_mid"]
        m2.metric("Median salary (EGP/month)", f"{sal.median():,.0f}" if len(sal) else "n/a")
        m3.metric("Median min. experience (yrs)", f"{sel['exp_min'].median():.0f}")

        sub = js[js["job_id"].isin(set(sel["job_id"]))]
        counts = sub.groupby(["skill", "kind"])["job_id"].nunique().reset_index(name="jobs")
        counts["share_%"] = (counts["jobs"] / len(sel) * 100).round(1)

        left, right = st.columns(2)
        with left:
            st.markdown("**Top tools and technologies** (% of jobs)")
            top_t = counts[counts["kind"] == "tool"].nlargest(12, "jobs")
            st.altair_chart(hbar(top_t, "share_%", "skill"))
        with right:
            st.markdown("**Top general skills** (% of jobs)")
            top_c = counts[counts["kind"] == "concept"].nlargest(10, "jobs")
            st.altair_chart(hbar(top_c, "share_%", "skill", color="#2ca02c"))

        st.markdown("**Job ads per month**")
        monthly = sel.groupby("month").size().reset_index(name="ads")
        st.altair_chart(alt.Chart(monthly).mark_line(point=True).encode(
            x=alt.X("month:N", title=None, axis=alt.Axis(labelAngle=-60)), y=alt.Y("ads:Q", title="Ads")
        ).properties(height=220))
        st.caption("The last month (May 2016) is incomplete. Growth in ads reflects the platform growing, "
                   "not necessarily growth in demand.")

with tab_trends:
    t1, t2 = st.columns(2)
    kind_label = t1.radio("Show", ["Tools", "General skills"], horizontal=True, key="t_kind")
    min_jobs = t2.slider("Minimum ads mentioning the skill (2014-2016)", 100, 1000, 200, 50, key="t_min")
    kind = "tool" if kind_label == "Tools" else "concept"

    tr = stats[(stats["kind"] == kind) & stats["trend_pp_2014_2016"].notna() & (stats["jobs_old"] >= min_jobs)]
    st.markdown("**Change in share of ads, 2014 to 2016** (percentage points)")
    if len(tr) < 4:
        st.warning("Not enough skills at this threshold. Lower the minimum.")
    else:
        pick = pd.concat([tr.nlargest(8, "trend_pp_2014_2016"), tr.nsmallest(8, "trend_pp_2014_2016")]).drop_duplicates("skill")
        pick["direction"] = np.where(pick["trend_pp_2014_2016"] >= 0, "rising", "falling")
        st.altair_chart(alt.Chart(pick).mark_bar().encode(
            x=alt.X("trend_pp_2014_2016:Q", title="Percentage points"),
            y=alt.Y("skill:N", sort="-x", title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["rising", "falling"], range=["#2ca02c", "#d62728"]), legend=None),
        ).properties(height=max(150, 24 * len(pick))))

    st.markdown("**Then vs now: tools that climbed the ranking** (2014-2016 text vs recent tags)")
    both = stats[(stats["kind"] == "tool") & stats["rank_old"].notna() & stats["rank_recent"].notna() & (stats["jobs_recent"] >= 15)].copy()
    both["rank_gain"] = both["rank_old"] - both["rank_recent"]
    show = both.nlargest(10, "rank_gain")[["skill", "rank_old", "rank_recent", "rank_gain"]]
    st.dataframe(show, hide_index=True)
    st.caption("Compared by rank, not by share: 2014-2016 skills come from ad text and recent skills from "
               "employer tags, so absolute percentages are not comparable.")

with tab_advisor:
    st.markdown("Pick your skills and experience to see roles that fit you, what you are missing, what to learn and jobs to apply to.")
    a1, a2 = st.columns([3, 1])
    user_skills = a1.multiselect("Your skills", sorted(E["idf"]), default=["HTML", "CSS", "JavaScript"], key="a_skills")
    exp_years = a2.slider("Years of experience", 0, 10, 1, key="a_exp")
    user = set(user_skills)

    if not user:
        st.info("Select at least one skill.")
    else:
        roles = recommend_roles(user)
        st.subheader("1) Roles that fit you")
        st.dataframe(roles, hide_index=True)

        role = st.selectbox("Target role", list(E["profiles"]), index=list(E["profiles"]).index(roles.iloc[0]["role"]), key="a_role")
        gap, cov = skill_gap(user, role)
        st.subheader(f"2) Skills you are missing for '{role}'")
        st.caption(f"You already cover {cov}% of the market profile for this role.")
        st.dataframe(gap, hide_index=True)

        st.subheader("3) What to learn next")
        path = learning_path(gap["skill"].head(4).tolist())
        if len(path):
            st.dataframe(path[["for_skill", "title", "institution", "level", "duration", "rating", "match"]], hide_index=True)
            st.caption("'related' means the course teaches a closely related skill, not exactly this one.")
        else:
            st.info("No matching course found for these skills.")

        st.subheader("4) Jobs that fit you now")
        recs = recommend_jobs(user, exp_years)
        if len(recs):
            st.dataframe(recs, hide_index=True)
        else:
            st.info("No jobs match. Add more skills or increase experience.")

with tab_method:
    st.markdown("""
**Data**
- Wuzzuf job ads, Jan 2014 - May 2016 (about 21,850 ads, 11,302 in the digital economy scope) and a recent snapshot (1,390 ads, no dates).
- O*NET technology skills (US Department of Labor) and Coursera courses (2,792) to name and link skills.

**Method**
- Skills are extracted from ad text with a dictionary built from O*NET, Coursera and recent ad tags, with rules for ambiguous words.
- Job titles are grouped into 26 roles. Role profiles are the skills most common among ads of the role.
- Recommendations use an idf-weighted match between your skills and each job's skills.

**How well does it work?**
""")
    st.table(pd.DataFrame({
        "Test": ["Job category classification (7 classes)", "Same classifier, train 2014-15, test 2016",
                 "Job recommender: same role in top 10", "Role recommender: right role in top 1 / top 3"],
        "Result": ["72% accuracy (46% baseline), macro F1 0.58", "72% accuracy",
                   "42% (5% random)", "38% / 64% (10% for always guessing the biggest role)"],
    }))
    st.markdown("""
**Limits**
- The main sample is old (2014-2016) and the recent file has no dates: this is not a live view of today's market.
- Ads come from one platform and overrepresent Cairo and Giza.
- Advertised salary ranges are in 2014-2016 pounds and are not actual pay.
- 2014-2016 skills come from ad text, recent skills from employer tags, so shares are not comparable across periods.
- About a quarter of the skills in role profiles have no matching Coursera course.
- Tests use simulated users built from real ads, not real job seekers.
""")
