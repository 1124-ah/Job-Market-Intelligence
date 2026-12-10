"""Offline evaluation for JobPulse job and role recommenders."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "experiments" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    rng = np.random.default_rng(42)

    # Job retrieval is evaluated on the same undated snapshot used by the app.
    pool = pd.read_csv(DATA / "job_pool.csv")
    pool["skills_list"] = pool["skills"].fillna("").apply(
        lambda value: sorted(set(s.strip() for s in str(value).split("|") if s.strip()))
    )
    pool = pool[pool["skills_list"].map(len) >= 3].reset_index(drop=True)
    idf_frame = pd.read_csv(DATA / "skill_idf.csv")
    idf = dict(zip(idf_frame["skill"].astype(str), pd.to_numeric(idf_frame["idf"], errors="coerce").fillna(0.0)))
    n = min(400, len(pool))
    targets = rng.choice(len(pool), size=n, replace=False)
    hits = []
    for target in targets:
        skills = pool.iloc[target]["skills_list"]
        hide_n = max(1, int(round(len(skills) * 0.4)))
        query = set(rng.permutation(skills)[:max(1, len(skills) - hide_n)])
        qnorm = np.sqrt(sum(idf.get(s, 0.0) ** 2 for s in query))
        scores = []
        for candidate_index, candidate in enumerate(pool["skills_list"]):
            # Exclude the source job itself: otherwise retrieval is inflated by
            # allowing the exact target record to recommend itself.
            if candidate_index == target:
                scores.append(float("-inf"))
                continue
            cset = set(candidate)
            matched = cset & query
            if not matched or qnorm <= 0:
                scores.append(0.0)
                continue
            weights = [max(0.0, idf.get(s, 0.0)) for s in cset]
            cnorm = np.sqrt(sum(w*w for w in weights))
            coverage = sum(max(0.0, idf.get(s, 0.0)) for s in matched) / max(sum(weights), 1e-12)
            cosine = sum(max(0.0, idf.get(s, 0.0))**2 for s in matched) / (cnorm*qnorm + 1e-12)
            scores.append(0.5*coverage + 0.5*cosine)
        hits.append(bool(target in np.argsort(-np.asarray(scores))[:10]))

    # Role fit is evaluated on historical ads with a per-role 80/20 holdout.
    jobs = pd.read_csv(DATA / "dashboard_jobs.csv")
    skills = pd.read_csv(DATA / "job_skills.csv", dtype={"job_id": str})
    jobs["job_id"] = jobs["job_id"].astype(str)
    skills["job_id"] = skills["job_id"].astype(str)
    skills["skill"] = skills["skill"].fillna("").astype(str).str.strip()
    if "is_generic" in skills:
        skills = skills[~skills["is_generic"].astype(str).str.lower().isin(["true", "1"])]
    by_job = skills[skills["skill"] != ""].groupby("job_id")["skill"].agg(lambda x: sorted(set(x)))
    role_df = jobs.drop_duplicates("job_id").copy()
    role_df["skills_list"] = role_df["job_id"].map(by_job).apply(lambda x: x if isinstance(x, list) else [])
    role_df = role_df[role_df["role"].notna() & (role_df["role"].astype(str) != "Other")]
    train_ids, test_ids = [], []
    for _, group in role_df.groupby("role"):
        indices = rng.permutation(group.index.to_numpy())
        cut = max(1, int(round(len(indices) * 0.8)))
        train_ids.extend(indices[:cut])
        test_ids.extend(indices[cut:])
    train, test = role_df.loc[train_ids], role_df.loc[test_ids]
    profiles = {}
    for role, group in train.groupby("role"):
        counts = {}
        for row_skills in group["skills_list"]:
            for skill in set(row_skills):
                counts[skill] = counts.get(skill, 0) + 1
        profiles[str(role)] = {s: count / max(len(group), 1) for s, count in counts.items()}
    top1 = top3 = evaluated = 0
    for _, row in test.iterrows():
        row_skills = row["skills_list"]
        if len(row_skills) < 3:
            continue
        hide_n = max(1, int(round(len(row_skills) * 0.4)))
        query = set(rng.permutation(row_skills)[:max(1, len(row_skills) - hide_n)])
        ranked = sorted(profiles, key=lambda role: (-sum(profiles[role].get(s, 0.0) for s in query), role))
        actual = str(row["role"])
        evaluated += 1
        top1 += int(bool(ranked) and ranked[0] == actual)
        top3 += int(actual in ranked[:3])

    result = {
        "protocol": "seed=42; source job excluded from retrieval candidates; historical role holdout; hide 40% of known skills",
        "job_recommender": {
            "eligible_jobs": int(len(pool)), "sampled_queries": int(n),
            "top10_job_retrieval_accuracy_excluding_source": float(np.mean(hits)) if hits else None,
            "random_top10_reference": float(min(10 / max(len(pool), 1), 1.0)),
        },
        "role_recommender": {
            "training_jobs": int(len(train)), "heldout_jobs_evaluated": int(evaluated),
            "top1_role_accuracy": float(top1 / evaluated) if evaluated else None,
            "top3_role_accuracy": float(top3 / evaluated) if evaluated else None,
            "role_count": int(len(profiles)),
        },
        "caution": "Simulated offline evaluation; not a real-user success or hiring probability."
    }
    (OUT / "recommender_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
