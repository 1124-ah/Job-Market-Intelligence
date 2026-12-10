"""Reproducible offline evaluation for JobPulse recommenders.

This reproduces the notebook's simulated-user protocols:
- Job retrieval: hide 40% of a job's known skills and check whether the source
  job is recovered in the top 10.
- Role recommendation: build role profiles on 80% of historical jobs, hide
  40% of each held-out job's skills, and score top-1/top-3 role accuracy.

These are simulated offline metrics, not real-user hiring probabilities.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "experiments" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def skill_map(df):
    out = {}
    for jid, part in df.groupby("job_id"):
        out[str(jid)] = sorted(set(part.loc[~part["is_generic"].astype(str).str.lower().isin(["true", "1"]), "skill"].dropna().astype(str)))
    return out


def main():
    rng = np.random.default_rng(42)
    jobs = pd.read_csv(DATA / "dashboard_jobs.csv")
    raw = pd.read_csv(DATA / "job_skills.csv", dtype={"job_id": str})
    jobs["job_id"] = jobs["job_id"].astype(str)
    raw["job_id"] = raw["job_id"].astype(str)
    raw["skill"] = raw["skill"].fillna("").astype(str).str.strip()
    raw = raw[raw["skill"] != ""]
    by_job = skill_map(raw)
    df = jobs.drop_duplicates("job_id").copy()
    df["skills"] = df["job_id"].map(by_job).apply(lambda x: x if isinstance(x, list) else [])
    df = df[df["skills"].map(len) >= 3].reset_index(drop=True)

    # IDF is computed over the eligible job pool, matching the original method.
    document_frequency = {}
    for skills in df["skills"]:
        for skill in set(skills):
            document_frequency[skill] = document_frequency.get(skill, 0) + 1
    n_docs = len(df)
    idf = {s: float(np.log((n_docs + 1) / (freq + 1)) + 1) for s, freq in document_frequency.items()}

    # Retrieval evaluation: query is a partial skill list from a held-out job.
    n = min(400, len(df))
    targets = rng.choice(len(df), size=n, replace=False)
    hits = []
    for target in targets:
        skills = df.iloc[target]["skills"]
        hide_n = max(1, int(round(len(skills) * 0.4)))
        keep_n = max(1, len(skills) - hide_n)
        query = set(rng.permutation(skills)[:keep_n])
        qnorm = np.sqrt(sum(idf.get(s, 0.0) ** 2 for s in query))
        scores = []
        for candidate in df["skills"]:
            candidate_set = set(candidate)
            matched = candidate_set & query
            if not matched or qnorm == 0:
                scores.append(0.0)
                continue
            weights = [idf[s] for s in candidate_set]
            cnorm = np.sqrt(sum(w*w for w in weights))
            coverage = sum(idf[s] for s in matched) / max(sum(weights), 1e-12)
            cosine = sum(idf[s]**2 for s in matched) / (cnorm*qnorm + 1e-12)
            scores.append(0.5*coverage + 0.5*cosine)
        ranked = np.argsort(-np.asarray(scores))[:10]
        hits.append(bool(target in ranked))

    # Role evaluation: use a stratified random holdout and learn profiles only
    # from training ads. The job's own row is never in its role profile.
    role_df = df[df["role"].notna() & (df["role"].astype(str) != "Other")].copy()
    role_names = sorted(role_df["role"].astype(str).unique())
    train_parts, test_parts = [], []
    for role, group in role_df.groupby("role"):
        idx = rng.permutation(group.index.to_numpy())
        cut = max(1, int(round(len(idx) * 0.8)))
        train_parts.extend(idx[:cut])
        test_parts.extend(idx[cut:])
    train_df = role_df.loc[train_parts]
    test_df = role_df.loc[test_parts]
    profile = {}
    for role, group in train_df.groupby("role"):
        counts = {}
        for skills in group["skills"]:
            for skill in set(skills):
                counts[skill] = counts.get(skill, 0) + 1
        total = max(len(group), 1)
        profile[role] = {s: count / total for s, count in counts.items()}
    top1 = top3 = evaluated = 0
    for _, row in test_df.iterrows():
        skills = row["skills"]
        if len(skills) < 3:
            continue
        hide_n = max(1, int(round(len(skills) * 0.4)))
        keep_n = max(1, len(skills) - hide_n)
        query = set(rng.permutation(skills)[:keep_n])
        scores = {role: sum(weights.get(s, 0.0) for s in query) for role, weights in profile.items()}
        ranked = sorted(scores, key=lambda role: (-scores[role], role))
        if not ranked:
            continue
        actual = str(row["role"])
        evaluated += 1
        top1 += int(ranked[0] == actual)
        top3 += int(actual in ranked[:3])

    result = {
        "protocol": "seed=42; simulated profiles; hide 40% of known skills",
        "job_recommender": {
            "eligible_jobs": int(len(df)),
            "sampled_queries": int(n),
            "top10_job_retrieval_accuracy": float(np.mean(hits)) if hits else None,
            "random_top10_reference": float(min(10 / max(len(df), 1), 1.0)),
        },
        "role_recommender": {
            "training_jobs": int(len(train_df)),
            "heldout_jobs_evaluated": int(evaluated),
            "top1_role_accuracy": float(top1 / evaluated) if evaluated else None,
            "top3_role_accuracy": float(top3 / evaluated) if evaluated else None,
            "role_count": int(len(profile)),
        },
        "caution": "Simulated offline evaluation; not a real-user success or hiring probability."
    }
    (OUT / "recommender_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
