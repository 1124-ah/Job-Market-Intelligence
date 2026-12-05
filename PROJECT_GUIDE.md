# JobPulse — Complete Project & Notebook Guide

> **Purpose of this document:** This is the learning and presentation guide for JobPulse. It explains the project from the business problem to the dashboard, then walks through the five analysis notebooks in their actual execution order. It is intentionally more detailed than the repository README.

## 1. Project at a glance

**JobPulse** is an AI & Data Science project that turns Egyptian digital-economy job-advertisement data into market insights and career-support tools.

The project addresses two related questions:

1. **Market question:** What skills, technologies, roles, locations, experience levels, and advertised salary ranges appear in the collected job advertisements?
2. **Career question:** Given a person's current skills and experience, which roles and collected jobs look relevant, what skills may be missing, and which available courses could help?

The dashboard also contains a separate **AI Career Tutor** experience. Its educational explanations are independent of the job-market dataset. It should not be confused with the dataset-driven Career Intelligence recommendations.

### Important scope statement

JobPulse is an analytical project built from a historical Wuzzuf sample and a later undated snapshot. It is **not** a live vacancy feed. The historical sample covers January 2014 to May 2016; the later snapshot has no reliable posting dates. Historical salary figures must not be presented as current salary offers.

## 2. What the project is made of

Think of JobPulse as four connected layers:

1. **Source data** — job advertisements, course records, and O*NET reference data.
2. **Data preparation and analysis** — five notebooks clean, explore, extract, analyze, and model the data.
3. **Processed data and model outputs** — reusable CSV files saved under `data/processed/`.
4. **Streamlit application** — `app.py` loads those prepared files and presents interactive pages.

The notebooks are the research and preparation workflow. The dashboard is the user-facing application. The dashboard does not need to rerun every notebook each time it starts because it reads the already prepared CSV outputs.

## 3. Dashboard sections

The current application code contains these main page areas:

### 3.1 Overview

A high-level introduction to the dataset and its key indicators. It gives users a starting point before they explore detailed market dimensions.

### 3.2 Market Explorer

Dataset-based exploration of job advertisements. The underlying analysis supports dimensions such as job category, city, career level, experience, salary, and extracted skills. It helps answer questions such as which categories dominate the collected sample and how the sample is distributed geographically.

### 3.3 Skill Trends

Shows skill demand patterns from the historical data and compares skill rankings with the later Wuzzuf snapshot. The two sources were collected differently: historical skills are extracted from job-description text, while later skills are employer-provided tags. For that reason, ranking comparisons are more defensible than treating the two percentages as directly equivalent.

### 3.4 Career Intelligence

This is the data-driven career module. Its logic uses the prepared skill vocabulary, job-skill matrix, role profiles, job pool, IDF weights, and course-skill relationships to:
- recognize skills entered by the user;
- compare those skills with role profiles;
- estimate role fit;
- identify missing or underrepresented skills;
- recommend matching jobs from the prepared job pool;
- connect skill gaps to courses in the included Coursera dataset.

The recommendations are based on the project's collected data and should be understood as guidance, not a guarantee of employment.

### 3.5 AI Career Tutor

A separate educational experience for learning about skills and career topics. Its purpose is to explain what a skill is, where it is used, why it matters, and how someone can start learning it. It is intentionally independent of the market dataset: it should not invent a market-demand percentage or pretend that an educational explanation came from the job records.

### 3.6 Methodology

Explains how the project works and communicates evaluation results and limitations. This section is important because a data-science dashboard should show not only results but also how those results were produced and what they cannot prove.

## 4. Data sources and what each one contributes

| Source | Approximate size in the project | Purpose |
|---|---:|---|
| Wuzzuf historical job-post sample | 21,850 raw ads; 11,302 retained in the digital-economy scope | Main historical market analysis and text-based skill extraction |
| Wuzzuf later jobs snapshot | 2,533 raw ads; 1,390 retained in scope | Later employer-tag snapshot and recommendation job pool |
| O*NET Technology Skills | 27,858 raw rows; 8,778 technology names before relevance filtering | Reference technology vocabulary and aliases |
| Coursera courses dataset | 3,404 raw rows; 2,792 unique courses after merging duplicates | Connect skills to learning opportunities |
| O*NET Essential Skills | 18,200 raw rows; 910 occupations after reshaping | Supporting reference dataset; cleaned, but not used in the current recommendation logic |

### Why multiple sources?

No single source answers every question:
- Wuzzuf job ads provide evidence about advertised jobs.
- O*NET provides a structured reference vocabulary for technologies and occupations.
- Coursera provides course metadata and skills associated with courses.
- The later Wuzzuf snapshot adds employer-tagged skills and job attributes, but does not have dates.

The datasets have different collection methods and coverage. They should be combined carefully, not treated as if they were one perfectly consistent dataset.

## 5. End-to-end workflow

```text
Raw Wuzzuf / Coursera / O*NET files
                |
                v
01_data_cleaning.ipynb
  clean columns, text, dates, cities, duplicates,
  scope filtering, course and O*NET preparation
                |
                v
       data/processed/*.csv
                |
       +--------+---------+
       |                  |
       v                  v
02_eda.ipynb       03_skills_extraction.ipynb
market overview    shared vocabulary + NLP matching
                          |
                          v
                    job_skills.csv
                    skill_vocabulary.csv
                          |
                          v
                 04_market_analysis.ipynb
                 skill/category/city/salary/trends
                          |
                          v
                    skill_stats.csv
                          |
                          v
                    05_modeling.ipynb
                    classifier, role profiles,
                    job matching, skill gaps,
                    course matching and evaluation
                          |
                          v
             dashboard-ready processed CSV files
                          |
                          v
                       app.py
                 Streamlit interactive dashboard
```

**Execution order:** run notebooks 01 → 02 → 03 → 04 → 05. Notebook 02 is exploratory and does not create the core skill-extraction input for notebook 03, but this order documents the project from cleaning to exploration to modeling.

## 6. Notebook-by-notebook explanation

# Notebook 01 — `01_data_cleaning.ipynb`

**Main goal:** turn several inconsistent raw datasets into clean, consistent, analysis-ready tables.

This notebook has five broad parts: historical Wuzzuf jobs, the later Wuzzuf snapshot, Coursera courses, O*NET technology skills, and O*NET essential skills.

### Part A — Historical Wuzzuf job posts

#### 1. Load and inspect

- Uses **Pandas** to read `Wuzzuf_Job_Posts_Sample.csv`.
- The raw table contains **21,850 rows and 20 columns**.
- `shape`, `head()`, `isnull().sum()`, and `duplicated()` are used to understand the table before changing it.

Why this matters: cleaning should begin with diagnosis. You need to know the dimensions, missing values, placeholder values, and duplicates before deciding what to change.

#### 2. Replace placeholder values

The dataset uses the literal string `Select` in some category and industry fields. The notebook replaces it with `NaN` using Pandas and NumPy.

Why: `Select` is not a real category. Leaving it as text would make it look like a meaningful value during grouping and counting.

#### 3. Standardize city names

The notebook examines the 478 original city labels and applies a custom `clean_city()` function. It normalizes text and maps broad/non-specific labels such as `any`, `all Egypt`, and `upper egypt` to missing values rather than pretending they identify a city.

After normalization, the number of distinct city names is reduced to 209 before later filtering.

Why: the same place can appear with inconsistent spelling or formatting. Standardization makes geographic grouping more reliable.

#### 4. Clean HTML from descriptions and requirements

A `clean_html()` function uses:
- Python's `html` module to decode HTML entities;
- `re` regular expressions to replace HTML structure with readable line breaks and remove tags;
- string operations to normalize whitespace.

It also decodes text twice because some records are encoded more than once.

Why: the skill extractor needs readable text, not HTML tags such as `<p>`, `<br>`, or encoded entities.

#### 5. Remove unusable rows and duplicates

The notebook combines `description` and `requirements` into a text field, removes records with extremely short text (under 50 characters), parses dates, sorts records, and removes duplicate advertisements.

Observed result:
- Start: 21,850 rows
- Removed for very short text: 289
- Removed as duplicates: 2,535
- Remaining: **19,026**

Why: empty or duplicated advertisements can distort counts and skill frequencies.

#### 6. Parse dates, experience, and salary

- `pd.to_datetime(..., errors="coerce")` converts posting dates; invalid values become missing.
- The notebook extracts the posting year.
- `parse_exp()` uses regular expressions to extract numeric experience values and derive minimum/maximum years.
- Salary text is parsed into numeric lower/upper values and a midpoint where possible.

Why: numerical fields are easier to aggregate, compare, and plot than free-text ranges.

The historical sample spans 2014, 2015, and 2016. The notebook reports 18,383 rows with a valid salary parse before the final digital-economy filtering.

#### 7. Define the digital-economy scope

The notebook defines lists of relevant job categories and industries, then labels each record according to whether it matches category, industry, both, or neither.

This is a project-specific scope definition, not a universal definition of the digital economy.

Observed result:
- 19,026 rows before scope filtering
- **11,302 rows retained** in scope

#### 8. Save the cleaned historical data

The final historical table is saved as `data/processed/wuzzuf_clean.csv` with 11,302 rows and 25 columns.

### Part B — Later Wuzzuf jobs snapshot

#### 9. Load and inspect

Reads `Wuzzuf Jobs.xlsx` using Pandas. It contains **2,533 rows and 9 columns**, including job title, company, location, work mode, experience, skills, and government.

This snapshot has no reliable posting date, so it must not be assigned a made-up year.

#### 10. Split and clean skill tags

The `Skills` field contains comma-separated tags and can also contain category labels or `Not Specified`. The notebook separates category tokens from actual skill tags, cleans the values, removes duplicates, and standardizes location and work-mode fields.

Observed result:
- 2,437 rows with category information
- Average of about 6.7 skills per row before final scope filtering
- 2,002 unique raw skill labels
- **1,390 jobs** retained in the digital-economy scope

Saved as `wuzzuf_recent_clean.csv`.

### Part C — Coursera courses

#### 11. Load and inspect

Reads `Coursera.csv`, containing 3,404 rows and 9 columns such as title, institution, level, duration, gained skills, rating, and reviews.

#### 12. Merge duplicate course records

The same course can appear under multiple subjects. The notebook groups records by title, institution, and learning product, combines their subjects, and keeps one course record.

It also splits the `Gained Skills` field into individual skill values and removes duplicate skill entries.

Observed result:
- 2,792 unique courses
- 609 courses associated with two or more subjects
- Average of 13.8 listed skills per course
- 1,754 unique course skill labels

#### 13. Normalize course fields and save

The notebook maps course durations to an ordered numeric value, assigns a `course_id`, and standardizes column names.

Saved as `coursera_clean.csv`.

### Part D — O*NET Technology Skills

#### 14. Load and inspect

Reads `Technology Skills.xlsx`. It contains 27,858 rows and 6 columns, covering 973 occupations.

#### 15. Build a technology dictionary

The notebook groups technology records by normalized example name, aggregates categories and occupation counts, and records whether an item is marked as a hot technology.

It filters the broad technology list to a more relevant set and builds aliases so different names can point to the same canonical skill.

Observed result:
- 8,778 technology names before filtering
- 2,335 technologies retained
- 2,951 aliases
- 2,284 unique skills in the retained dictionary

Saved as `tech_dictionary.csv`.

Why aliases matter: `Power BI`, `powerbi`, and other spelling variants should ideally map to the same canonical skill.

### Part E — O*NET Essential Skills

#### 16. Load and reshape

Reads `Essential Skills.xlsx`, containing 18,200 rows and 910 occupations. It covers ten general skills such as critical thinking, active listening, mathematics, reading comprehension, speaking, and writing.

The notebook filters rows marked for suppression and pivots the long table into one row per occupation, with separate importance and level columns.

Saved as `essential_skills_clean.csv` with 910 rows and 22 columns.

**Important:** this file is cleaned as a supporting reference dataset, but the current Career Intelligence recommendations do not use it.

### Key outputs from notebook 01

- `wuzzuf_clean.csv`
- `wuzzuf_recent_clean.csv`
- `coursera_clean.csv`
- `tech_dictionary.csv`
- `essential_skills_clean.csv`

---

# Notebook 02 — `02_eda.ipynb`

**Main goal:** understand the cleaned data before building skill extraction and recommendation logic. EDA means **Exploratory Data Analysis**.

### 1. Load prepared datasets

Uses Pandas, NumPy, and Matplotlib to load:
- historical jobs;
- later jobs snapshot;
- cleaned courses;
- technology dictionary;
- essential skills.

It parses the historical posting date as a date field.

### 2. Data overview

Measures:
- number of jobs;
- unique job titles;
- unique cities;
- primary job categories;
- reasons each job was included in the digital-economy scope.

Observed historical sample:
- 11,302 jobs
- 5,817 unique job titles
- 112 cities
- 27 primary categories

Why: these basic counts establish the size and diversity of the data being analyzed.

### 3. Jobs over time

Converts dates into monthly periods and groups jobs by month and year.

The notebook identifies:
- number of months covered;
- busiest and quietest full months;
- January-to-April counts by year.

Observed coverage: January 2014 to May 19, 2016, across 29 monthly periods.

Why: time grouping reveals changes in the volume of collected advertisements. It does not automatically prove that the entire Egyptian labor market grew or shrank; the sample and platform coverage also matter.

### 4. Job categories

Counts ads by primary category and calculates each category's percentage of all historical jobs. It also compares the share of major categories across years.

For example, IT/Software Development accounts for 4,976 ads (44.0%) in this cleaned sample, and Marketing accounts for 2,310 (20.4%).

Why: category shares show which areas dominate this particular dataset.

### 5. Cities

Counts jobs by city and calculates each city's share. The notebook also calculates the concentration in Cairo and Giza and compares leading categories across major cities.

Observed distribution is strongly concentrated in Cairo and Giza. This is a dataset limitation as well as a finding: it should not be interpreted as a complete geographic map of all Egyptian employment.

### 6. Career level and experience

Counts career levels and converts experience requirements into bands such as 0, 1, 2, 3–4, 5–7, and 8+ years.

Why: this helps describe the experience profile of the advertisements and identify how much of the sample is entry-level versus experienced.

### 7. Salary analysis

Filters to rows where salary parsing was marked valid, then calculates descriptive statistics such as median, quartiles, percentiles, and median salary by year/category.

The notebook reports 10,890 valid salary rows in the 11,302-job historical dataset and an overall median midpoint of 3,500 in the dataset's salary units (EGP as represented in the source).

**Interpretation warning:** these are advertised historical salary values from 2014–2016, not current salary benchmarks or guaranteed compensation.

### 8. Work mode in the later snapshot

Counts on-site, hybrid, and remote labels in the later dataset. Work mode is specified for 895 of 1,390 in-scope jobs (64.4%); the analysis calculates percentages among records where it is specified.

Why: missing values must not be silently treated as on-site or remote.

### 9. Then vs. now comparison

Compares selected job characteristics between the historical dataset and the later snapshot, including career level and experience. Since the later snapshot has no dates and differs in collection method, this is a comparison between two dataset collections, not a precise year-over-year time series.

### Main tools and concepts

- **Pandas:** loading, filtering, grouping, aggregation, pivoting, and missing-value handling.
- **NumPy:** numerical operations.
- **Matplotlib:** plotting distributions and comparisons.
- **Descriptive statistics:** counts, percentages, medians, quartiles, and distributions.
- **EDA:** finding patterns and data-quality issues before modeling.

---

# Notebook 03 — `03_skills_extraction.ipynb`

**Main goal:** identify skills in historical job-description text and map later employer-provided tags to one shared skill vocabulary. This is the project's main NLP/text-matching preparation stage.

### 1. Load inputs

Loads the cleaned historical jobs, later jobs, Coursera courses, and O*NET technology dictionary.

At this point:
- historical jobs: 11,302;
- later jobs: 1,390;
- unique courses: 2,792;
- technology dictionary alias rows: 2,951.

### 2. Build a shared skill vocabulary

The notebook combines skill names and aliases from multiple sources:
- O*NET technology dictionary;
- Coursera course skills;
- terms observed in the job-market data;
- manually added aliases and canonical mappings.

The `EXTRAS` dictionary handles common spelling variants and synonyms. Examples include:
- `amazon web services` → `AWS`;
- `powerbi` → `Power BI`;
- `reactjs` and `react.js` → `React`;
- `nodejs` → `Node.js`;
- `html5` → `HTML`;
- `css3` → `CSS`.

Why: without normalization, one skill may be counted as several different skills just because it is written differently.

The vocabulary-building stage produces:
- 4,871 aliases;
- 4,102 unique canonical skills;
- source contributions from O*NET, Coursera, market terms, and manual additions.

### 3. Handle ambiguous words

A word can be a skill in one context and an ordinary word in another. For example, short or common words can create false matches.

The notebook:
- uses `wordfreq` and `zipf_frequency` as a language-frequency signal;
- maintains manually reviewed sets such as `FORCE_B` and `NOT_SKILLS`;
- assigns aliases to matching tiers (A, B, C, generic, or drop);
- removes aliases that are too ambiguous or too short, with selected exceptions such as `C#`, `UX`, and `UI`.

This is a rule-based disambiguation approach, not a trained neural NLP model.

### 4. Extract skills from historical job text

The notebook normalizes aliases, tokenizes job text with regular expressions, and matches one-to-five-word aliases against the text. The matching logic uses the vocabulary dictionary to map found aliases to canonical skill names.

Key concepts:
- **Tokenization:** split text into manageable tokens.
- **Alias matching:** identify known skill expressions in the text.
- **Canonicalization:** map variants to one standard name.
- **Multi-word matching:** recognize expressions such as `data analysis` rather than only single words.

Observed results:
- 4,759 aliases used for matching;
- 95.0% of historical jobs have at least one detected skill;
- average 8.1 skills per job (median 6);
- 1,457 unique skills detected.

The most frequent detected terms include English, Communication, HTML, CSS, SQL, and JavaScript. These frequencies reflect text mentions in the collected ads, not a universal ranking of skills in every job market.

### 5. Map later employer tags to the vocabulary

The later snapshot already contains skill tags, so it does not require the same description-text extraction. Instead, the notebook maps each tag to the shared vocabulary.

Observed results:
- 99.6% of later jobs have at least one mapped skill;
- average 5.9 mapped skills per job;
- 451 unique skills mapped;
- 12.2% of tag mentions are not covered by the current vocabulary.

Why: using one vocabulary makes the two sources easier to analyze together, while the different original collection methods still need to be remembered.

### 6. Validate the extraction

The notebook excludes generic terms from the main comparison, calculates the percentage of jobs mentioning each skill, compares a few sampled descriptions, and inspects unmatched later tags.

Validation here is a practical inspection of coverage and examples. It is not a manually labeled gold-standard NLP benchmark, so the extraction should not be described as having a formal precision/recall score unless a separate labeled evaluation is added.

### 7. Save long-format skill data

The notebook creates stable job IDs for both datasets and converts each job's skill set into a long table: one row per job-skill pair.

Main outputs:
- `job_skills.csv` — 99,156 job-skill rows, with job ID, period, skill, and generic flag;
- `skill_vocabulary.csv` — 4,871 vocabulary/alias rows.

Why long format: it makes it straightforward to group by skill, count unique jobs, filter by period, and join skill mentions to job metadata.

### Main tools and concepts

- **re:** tokenization and text normalization with regular expressions.
- **collections.Counter:** count skill mentions efficiently.
- **Pandas:** vocabulary tables, mapping, grouping, and long-format data.
- **NumPy:** missing-value and numerical support.
- **wordfreq:** frequency signal to help identify ambiguous ordinary words.
- **Rule-based NLP:** a transparent dictionary/alias matching pipeline rather than a black-box language model.

---

# Notebook 04 — `04_market_analysis.ipynb`

**Main goal:** turn the extracted job-skill relationships into market findings that can be explored in the dashboard.

### 1. Load and prepare analysis tables

Loads historical jobs, later jobs, `job_skills.csv`, and `skill_vocabulary.csv`. It recreates job IDs, standardizes selected skill labels, removes duplicate job-skill-period rows, and separates tools/technologies from broader concepts using the vocabulary metadata.

### 2. Most requested skills

Counts the number of unique jobs mentioning each skill, then calculates the share of jobs mentioning that skill.

It reports tools separately from broader concepts. This distinction matters because HTML or SQL is a technology/tool, while Communication or Problem Solving is a broader skill concept.

Examples from the historical sample include HTML, CSS, SQL, JavaScript, jQuery, Photoshop, PHP, and Illustrator among frequently mentioned tools.

### 3. Skills by job category

For selected categories (including IT/Software Development, Marketing, Creative/Design, and Customer Service/Support), the notebook calculates the most common tools and concepts within each category.

Why: an overall skill ranking can hide differences between occupations. A skill common in software development may not be as relevant to marketing roles.

### 4. Skills by city

Compares the share of jobs mentioning leading tools in Cairo, Giza, and Alexandria.

The denominator is the number of jobs in each city, so the output is a within-city percentage rather than a raw count. This makes the city comparison more meaningful when city sample sizes differ, although the geographic imbalance in the source remains.

### 5. Technology combinations

Uses `itertools.combinations` to find pairs of tools that appear in the same job. It calculates:
- pair count: number of jobs containing both tools;
- lift: how much more often the pair occurs together than would be expected if the two skills were independent under the observed marginal frequencies.

For example, CSS and HTML commonly occur together. A high lift indicates an association in this dataset; it does not prove that one skill causes demand for the other.

### 6. Salary by skill

Filters to historical jobs with valid salary values, groups by tool, and calculates median advertised salary and number of jobs. It requires a minimum number of jobs for a skill before showing it in the ranked output (150 in the displayed high/low comparison).

Why median: salary distributions can be skewed by unusually high or low values, so the median is often more robust than the mean.

**Caution:** salary-by-skill associations are descriptive. They do not prove that learning a particular technology causes a higher salary. Job seniority, occupation, employer, and other factors may explain the difference.

### 7. Skill trends from 2014 to 2016

Counts skill mentions by year and divides by the total number of jobs in that year to get a percentage. It tracks skills with at least 200 mentions across the period, then calculates percentage-point and relative changes.

The notebook reports 98 tracked skills. Examples of tools with rising shares in the historical sample include JavaScript, AngularJS, API, Bootstrap, Facebook, Illustrator, Git, and SEO.

Why use share rather than raw count: the number of job ads differs by year, so raw counts alone can make a skill appear to rise simply because more ads were collected.

### 8. Then vs. now skill ranking

Compares tool counts and ranks in the 2014–2016 historical sample with the later employer-tag snapshot. The notebook identifies tools present in both collections and calculates rank movement.

It reports 437 tools in the historical data, 117 in the later snapshot, and 113 in common.

**Critical interpretation:** this is not a clean time-series comparison. The historical source uses skills extracted from free text; the later source uses employer-provided tags. Compare rankings cautiously and avoid claiming that percentage changes represent a precise market growth rate.

### 9. Save skill statistics

Combines:
- historical job counts and shares;
- later snapshot counts and shares;
- historical ranks and later ranks;
- salary summaries;
- historical trend changes;
- skill kind (tool or concept).

Saved as `skill_stats.csv` (1,492 rows and 11 columns in the notebook output).

This file is a key dashboard input because it brings multiple skill metrics into one reusable table.

### Main tools and concepts

- **Pandas:** groupby, unique counts, joins, reshaping, and aggregation.
- **NumPy:** numerical calculations.
- **Matplotlib:** charts.
- **itertools:** skill-pair combinations.
- **collections.Counter:** frequency counting.
- **Lift:** association-strength measure for co-occurring tools.
- **Median and share:** robust descriptive comparisons.

---

# Notebook 05 — `05_modeling.ipynb`

**Main goal:** build the analytical components behind Career Intelligence: job-category classification, role profiles, job recommendations, role fit, skill gaps, course matching, and evaluation.

### 1. Load modeling inputs

Loads the cleaned jobs, later jobs, courses, skill relationships, vocabulary, and skill statistics. It excludes generic skills from the modeling features.

The notebook starts with 95,959 skill rows before generic filtering and 1,492 unique skills overall.

### 2. Group job titles into broader roles

Job titles are inconsistent: the same type of work may have many title variations. The notebook uses ordered regular-expression rules (`ROLE_RULES`) to map job titles into broader role families, such as:
- Data / BI Analyst;
- Business Analyst;
- QA / Software Tester;
- DevOps / Cloud Engineer;
- Database Administrator;
- Network / Security Engineer;
- Software Engineer / Developer;
- Marketing-related roles;
- other defined role groups.

This is rule-based title normalization, not an unsupervised clustering model.

Observed coverage: 87.9% of historical jobs and 83.2% of later jobs receive a clear role under the rules.

### 3. Build job-skill features

Combines job metadata from both collections and selects skills that appear in at least 10 jobs. It creates indexes for jobs and skills and builds a sparse job-by-skill matrix.

Observed matrix:
- 12,692 jobs × 773 skill features;
- density: 0.95%;
- average detected skills per job: 7.8 historical and 3.5 later snapshot.

Why a sparse matrix: most jobs mention only a small subset of all possible skills. Storing only non-zero entries is more efficient than storing a large mostly-empty dense matrix.

The notebook also calculates IDF-style weights. Intuition: a skill that appears in nearly every job is less useful for distinguishing one job from another than a more specific skill.

### 4. Job category classification

Uses scikit-learn:
- `train_test_split` to create training and test subsets;
- `LogisticRegression` and `RandomForestClassifier` as candidate models;
- `accuracy_score`, `f1_score`, and `classification_report` for evaluation.

The target is one of seven job categories. The notebook compares model performance with a majority-class baseline.

Reported results:
- majority-class baseline accuracy: 46.4%;
- Logistic Regression: 71.8% accuracy, macro F1 0.580;
- Random Forest: 73.9% accuracy, macro F1 0.568;
- the notebook selects Logistic Regression as its best model according to its chosen evaluation consideration.

Important distinction: the model is a category classifier trained from the prepared job-skill features. It is not the same thing as the personalized job recommender.

### 5. Build role profiles

Creates a typical skill profile for each role using the jobs assigned to that role. The notebook applies a higher weight to the later snapshot (`RECENT_WEIGHT = 3`) when building combined profiles.

The minimum role sample setting is `MIN_ROLE_JOBS = 30`.

A role profile stores the share/weight of jobs in that role that mention each skill. Example output for Graphic Designer includes Illustrator, Photoshop, InDesign, English, Graphic Design, Social Media, and Communication.

Why: role profiles give the recommender a representation of what skills commonly appear in each role.

### 6. Job recommendation engine

The notebook normalizes user-entered skills through:
- canonical skill names;
- vocabulary aliases;
- a lookup of recognized features.

It then compares the user's skill representation with the prepared job pool using similarity/scoring logic. It can report matching jobs and skills that are present or missing relative to a job.

The later job pool is restricted to records with at least three recognized skills. The notebook reports **996 jobs** in this recommendation pool.

### 7. Role fit and skill gap

The `recommend_roles()` logic compares recognized user skills with each role profile and calculates a fit percentage based on the weight of profile skills the user already has.

The `skill_gap()` logic helps identify profile skills the user does not yet have, providing a practical direction for improvement.

Example output in the notebook shows a sample junior web developer profile matching Web / Front-End Developer and UI/UX Designer at different fit levels. These percentages are algorithmic similarity/profile coverage scores, not probabilities of getting hired.

### 8. Learning path and course matching

The notebook expands course skill lists into course-skill rows and matches role-profile skill gaps against course skills.

It uses a course-level ordering (Beginner, Mixed, Intermediate, Advanced) to help organize learning suggestions.

Reported coverage:
- 175 skills across role profiles;
- 91 (52%) have an exact-name Coursera course match;
- 130 (74%) have an exact or related match.

Why related matching: course titles and skill labels may use different wording even when the content is connected. Related matches should be treated as approximate, not guaranteed equivalence.

### 9. Career report

The `career_report()` function combines the outputs into a readable report:
- recognized and unrecognized skills;
- roles that fit;
- job suggestions;
- missing skills;
- learning/course suggestions.

This is a report function that brings several components together; it is not a separate machine-learning model.

### 10. Model evaluation

The notebook simulates users by hiding a portion of a job's skills and checking whether the recommendation logic can retrieve the source job and a job from the same role.

The evaluation uses a fixed random seed for reproducibility and compares scoring variants.

Reported result in the notebook:
- when 40% of a job's skills are hidden, the scoring job is found in the top 10 in 95% for cosine-only and 94% for a mixed scoring variant;
- same-role retrieval in the top 10 is 42% for both variants.

The project README also summarizes role-recommender evaluation as correct role in top 3 for 64% of simulated tests, versus a 10% baseline, with top-1 at 38%.

**How to explain this honestly:** these are offline simulated tests built from job advertisements, not a user study with real job seekers. They test whether the system can recover information from partially hidden job profiles; they do not prove that users will get interviews or jobs.

### 11. Save dashboard outputs

The notebook saves reusable outputs, including:
- `job_pool.csv` — 996 jobs with metadata, role, and skills;
- `role_profiles.csv` — 378 role-skill rows;
- `skill_idf.csv` — IDF weight for each of 773 feature skills.

Together with outputs from earlier notebooks, these files power the dataset-driven Career Intelligence features.

### Main tools and concepts

- **scikit-learn:** classification models, splitting, and evaluation metrics.
- **Logistic Regression:** linear classifier for job categories.
- **Random Forest:** ensemble of decision trees used as a comparison model.
- **Sparse matrices:** efficient representation of job-skill features.
- **TF-IDF/IDF intuition:** reduce the influence of overly common skills and emphasize more distinctive ones.
- **Cosine similarity:** compare skill vectors based on their direction rather than raw length.
- **Regular expressions:** normalize job titles into role families.
- **Rule-based matching:** connect user skills to role profiles and course skills.

## 7. How the main outputs connect to the dashboard

| Processed file | Created/used in | What it contains | Main purpose |
|---|---|---|---|
| `wuzzuf_clean.csv` | Notebook 01 | Historical cleaned job records | Market Explorer and historical analysis |
| `wuzzuf_recent_clean.csv` | Notebook 01 | Later cleaned job snapshot | Snapshot comparisons and job pool preparation |
| `coursera_clean.csv` | Notebook 01 | Deduplicated courses and skill lists | Course recommendations |
| `tech_dictionary.csv` | Notebook 01 | Technology aliases and metadata | Shared skill vocabulary |
| `essential_skills_clean.csv` | Notebook 01 | O*NET general skills by occupation | Supporting reference; not current recommendation input |
| `job_skills.csv` | Notebook 03 | Long-format job-skill relationships | Market analysis and modeling |
| `skill_vocabulary.csv` | Notebook 03 | Canonical skills and aliases | Skill normalization |
| `skill_stats.csv` | Notebook 04 | Counts, shares, ranks, salary, and trend fields | Skill Trends and market views |
| `job_pool.csv` | Notebook 05 | Recommendation-ready job records | Job recommendations |
| `role_profiles.csv` | Notebook 05 | Skill weights per role | Role fit and skill gap |
| `skill_idf.csv` | Notebook 05 | IDF weights for model features | Similarity and recommendation scoring |
| `dashboard_jobs.csv` | Dashboard preparation | Dashboard-specific job table | Application views; inspect its generation step if rebuilding data |

## 8. Important Python libraries and why they are used

| Library | Role in JobPulse |
|---|---|
| `pandas` | Read CSV/Excel files, clean columns, filter rows, group data, join tables, and export processed CSVs |
| `numpy` | Numerical operations, missing values, arrays, and reproducible random sampling |
| `re` | Regular expressions for cleaning text, extracting numbers, matching skills, and grouping job titles |
| `html` | Decode HTML entities in job descriptions |
| `collections` | Counters and efficient frequency aggregation |
| `itertools` | Generate combinations of tools for co-occurrence analysis |
| `matplotlib` | Notebook charts |
| `wordfreq` | Language-frequency signal used in ambiguous alias filtering |
| `scipy.sparse` | Store sparse job-skill feature matrices efficiently |
| `scikit-learn` | Classification, train/test splitting, similarity-related utilities, and evaluation metrics |
| `streamlit` | Build the interactive web dashboard |
| `plotly` / `altair` | Interactive dashboard visualizations (as listed in the app dependencies) |

## 9. Important limitations you should be able to explain

1. **Historical coverage:** the main job-post dataset covers 2014–2016, so it cannot describe today's market on its own.
2. **Undated later snapshot:** the later Wuzzuf collection has no reliable dates; do not label it as a specific year.
3. **Platform bias:** the job ads come from one platform and are concentrated in Cairo and Giza.
4. **Salary context:** historical advertised salaries are not current salary advice or verified take-home pay.
5. **Different skill collection methods:** historical skills were extracted from text; later skills are employer tags. Their percentages are not directly comparable.
6. **Rule-based components:** skill matching and role grouping rely substantially on dictionaries and rules, so false positives and missed aliases are possible.
7. **Course coverage:** some role-profile skills do not have an exact or related course in the included Coursera dataset.
8. **Simulated evaluation:** offline tests are not a real-world employment outcome study.
9. **O*NET Essential Skills:** this dataset is prepared but is not currently part of the recommendation engine.
10. **Career Tutor separation:** educational explanations from the independent tutor are not market statistics and should not be presented as if calculated from the project data.

## 10. How to explain JobPulse in a project presentation

### Short explanation (about 30 seconds)

"JobPulse is an AI and Data Science project that analyzes Egyptian digital-economy job advertisements. We clean and combine job-market, technology, and course datasets, extract skills from job descriptions using a rule-based NLP vocabulary, analyze skill demand and trends, and build recommendation components that compare a user's skills with job and role profiles. The Streamlit dashboard presents the findings through market exploration and career intelligence, while a separate AI Career Tutor provides educational explanations. The project uses historical and snapshot data, so it is an analytical tool rather than a live job board."

### Technical explanation (about 1–2 minutes)

"Our workflow starts with data cleaning in Pandas: handling missing placeholders, standardizing locations, cleaning HTML, removing duplicates, parsing experience and salary ranges, and defining the digital-economy scope. We then perform exploratory analysis to understand category, city, experience, salary, and time distributions. For skill extraction, we build a canonical vocabulary from O*NET, Coursera, and manually curated aliases, then match those aliases against historical job text and map employer tags from the later snapshot. We analyze skills by category and city, calculate co-occurrence lift, salary medians, and historical trends. Finally, we build job-skill feature matrices, classify job categories, create role profiles, recommend jobs and roles, identify skill gaps, and match gaps to courses. We evaluate recommendation behavior using simulated hidden-skill tests and communicate the dataset limitations."

### Questions you may be asked

**Q: Is JobPulse a live job-search website?**  
A: No. It analyzes collected datasets and recommends from the prepared job pool. It does not continuously scrape or guarantee current vacancies.

**Q: Why did you use O*NET?**  
A: To enrich and standardize the technology vocabulary and connect different aliases to canonical skill names.

**Q: Why did you use a dictionary-based NLP approach?**  
A: It is transparent and practical for a project where the target is to identify known skills and normalize spelling variants. It still needs careful ambiguity handling and can miss unseen expressions.

**Q: Why do you need a skill vocabulary?**  
A: The same skill can be written in several ways. A shared vocabulary lets the system count and compare those variants consistently.

**Q: What is the difference between Career Intelligence and AI Career Tutor?**  
A: Career Intelligence uses the project's datasets and recommendation logic. AI Career Tutor is an independent educational assistant that explains skills and learning topics without deriving answers from the market dataset.

**Q: Does a 70% role-fit score mean a 70% chance of getting hired?**  
A: No. It is a profile coverage/similarity score, not a hiring probability.

**Q: Why use median salary?**  
A: Median is less affected by extreme values than the mean, but it is still only a descriptive statistic from historical advertised salaries.

**Q: Why is the recent snapshot not a true trend line?**  
A: It has no dates and uses employer-provided skill tags, unlike the historical sample where skills were extracted from text.

**Q: What would improve the project next?**  
A: Add regularly updated and date-stamped job data, expand sources beyond one platform, create a manually labeled sample to measure skill-extraction precision and recall, evaluate recommendations with real users, and improve course matching with semantic similarity and course-quality checks.

## 11. Suggested way to study the project

1. Read Sections 1–5 to understand the whole system before focusing on code.
2. Open notebook 01 and trace one raw job row through cleaning into `wuzzuf_clean.csv`.
3. In notebook 02, explain what each chart or statistic tells you and what it cannot prove.
4. In notebook 03, understand aliases, canonical skills, ambiguous words, and the long-format `job_skills.csv`.
5. In notebook 04, practice explaining shares, lift, median salary, and the historical-versus-snapshot caveat.
6. In notebook 05, understand the difference between classification, role profiles, similarity-based recommendations, skill gaps, and course matching.
7. Finally, inspect `app.py` and connect each dashboard page to the processed files and functions it uses.

**Best rule for your presentation:** for every result, be ready to explain (1) which dataset it came from, (2) what calculation or model produced it, (3) what the result means, and (4) what limitation applies.
