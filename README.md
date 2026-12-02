# Egypt Digital Economy: Job Market Intelligence & Career Recommendation Platform

A data science project that analyses digital-economy job ads in Egypt (IT, marketing, design, project management and digital-industry roles) and turns them into a tool that answers four questions:

1. What skills does the market ask for?
2. Which roles fit me?
3. What skills am I missing?
4. What should I learn next?

**Live demo:** _add your Streamlit link here after deployment_

## What is inside the app

| Tab | What it does |
|---|---|
| Overview | Key numbers and findings, with the data caveats |
| Market Explorer | Filter by category, city and career level: top tools, top skills, ads per month, salary, experience |
| Skill Trends | Skills that rose or fell between 2014 and 2016, and tools that climbed the ranking in the recent snapshot |
| Career Advisor | Enter your skills and experience: roles that fit, skill gap, courses to take, jobs to apply to |
| Methodology & Limits | Method, test results and limitations |

## Data

| Source | Content | Use |
|---|---|---|
| Wuzzuf job posts sample (Kaggle) | About 21,850 ads, Jan 2014 - May 2016. 11,302 ads are in the digital-economy scope | Main job sample, skills extracted from ad text |
| Wuzzuf recent jobs (Kaggle) | 2,533 ads with employer skill tags and no dates. 1,390 are in scope | Recent snapshot and job recommendations |
| O*NET 31.0 Technology Skills | About 8,800 technologies with categories | Dictionary of tools and technologies |
| Coursera courses and skills (Kaggle) | 3,404 rows, 2,792 unique courses | Learning path |
| O*NET Essential Skills | 910 occupations x 10 general skills | Cleaned but not used in the current recommendations |

The datasets are not redistributed in full. This repository only contains the processed files the app needs. See each Kaggle dataset page for its own license.

## Method

Each step is a notebook, run in order:

| Notebook | Step |
|---|---|
| `01_data_cleaning.ipynb` | Clean the five datasets, unify city names, remove HTML and duplicates, define the digital-economy scope |
| `02_eda.ipynb` | Exploratory analysis: ads over time, categories, cities, experience, salary, then vs now |
| `03_skills_extraction.ipynb` | Build one skill vocabulary (O*NET + Coursera + recent tags) and extract skills from text with rules for ambiguous words |
| `04_market_analysis.ipynb` | Top skills, skills by category and city, tool combinations, salary by skill, skill trends |
| `05_modeling.ipynb` | Job roles, category classification, role profiles, job recommender, skill gap, learning path, evaluation |
| `app.py` | Streamlit dashboard |

## Results

- **Category classification** (7 classes, from skills, experience, level and city, without title or text): 71.8% accuracy against a 46.4% baseline, macro F1 0.58. Strong for IT, Marketing and Creative/Design, weak for Engineering, Sales and Project Management. Trained on 2014-2015 and tested on 2016: 72.0%.
- **Job recommender** (hide 40% of a job's skills and look for similar jobs): the same role appears in the top 10 in 42% of cases, against 5% for random picks.
- **Role recommender** (profiles built on 80% of jobs, tested on unseen jobs): the right role is first in 38% of cases and in the top 3 in 64%, against 10% for always guessing the biggest role.
- **Skill trends 2014-2016:** AngularJS, Bootstrap, Git, API, SEO and JavaScript rose. CRM, Flash, SharePoint, AJAX and Java fell.

## Limitations

- The main sample is old (2014-2016) and the recent file has no dates. This is not a live view of today's market.
- Ads come from one platform and overrepresent Cairo and Giza.
- Advertised salary ranges are in 2014-2016 pounds and are not actual pay.
- 2014-2016 skills come from ad text and recent skills from employer tags, so percentages are not comparable across periods. Only rankings are compared.
- About a quarter of the skills in role profiles have no matching Coursera course.
- The tests use simulated users built from real ads, not real job seekers.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Credits and licenses

- This project uses information from the O*NET 31.0 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license. O*NET is a trademark of USDOL/ETA. The information was modified for this project. USDOL/ETA has not approved, endorsed, or tested these modifications.
- Job ad and course data come from public Kaggle datasets. This project is for educational and research purposes only.
