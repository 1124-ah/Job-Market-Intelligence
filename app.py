                        {"range": [0, 50], "color": "#26324a"},
                        {"range": [50, 80], "color": "#263e52"},
                        {"range": [80, 100], "color": "#28515c"},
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
                    color="needed_in_%_of_jobs", color_continuous_scale=["#4c568f", "#59d5e8"],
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

st.markdown(f'<div class="footer">{tr("footer")} · JOBPULSE</div>', unsafe_allow_html=True)
