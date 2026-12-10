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
    precision_at_10 = []
    hidden_skill_recall_at_10 = []
    random_precision_at_10 = []
    random_hidden_skill_recall_at_10 = []
    reciprocal_ranks = []
    for target in targets:
        skills = set(pool.iloc[target]["skills_list"])
        shuffled = rng.permutation(sorted(skills))
        hide_n = max(1, int(round(len(skills) * 0.4)))
        hidden = set(shuffled[:hide_n])
        query = skills - hidden
        qnorm = np.sqrt(sum(idf.get(s, 0.0) ** 2 for s in query))
        scores = []
        relevant = []
        for candidate_index, candidate in enumerate(pool["skills_list"]):
            # Never recommend the source record as its own result.
            if candidate_index == target:
                scores.append(float("-inf"))
                relevant.append(False)
                continue
            cset = set(candidate)
            matched = cset & query
            weights = {s: max(0.0, idf.get(s, 0.0)) for s in cset}
            cnorm = np.sqrt(sum(w*w for w in weights.values()))
            coverage = sum(weights[s] for s in matched) / max(sum(weights.values()), 1e-12)
            cosine = sum(weights[s] ** 2 for s in matched) / (cnorm*qnorm + 1e-12) if cnorm > 0 and qnorm > 0 else 0.0
            scores.append(0.5 * coverage + 0.5 * cosine)
            # A relevant result contains at least one skill hidden from the profile.
            relevant.append(bool(cset & hidden))

        ranked = np.argsort(-np.asarray(scores))[:10]
        ranked_relevant = [int(i) for i in ranked if relevant[int(i)]]
        recommended_hidden = set()
        for idx in ranked:
            recommended_hidden.update(set(pool.iloc[int(idx)]["skills_list"]) & hidden)
        precision_at_10.append(len(ranked_relevant) / 10.0)
        hidden_skill_recall_at_10.append(len(recommended_hidden) / max(len(hidden), 1))
        reciprocal_ranks.append(1.0 / (ranked_relevant[0] + 1) if ranked_relevant else 0.0)

        random_candidates = rng.choice([i for i in range(len(pool)) if i != target],
                                       size=min(10, max(len(pool) - 1, 1)), replace=False)
        random_relevant = [int(i) for i in random_candidates if relevant[int(i)]]
        random_hidden = set()
        for idx in random_candidates:
            random_hidden.update(set(pool.iloc[int(idx)]["skills_list"]) & hidden)
        random_precision_at_10.append(len(random_relevant) / 10.0)
        random_hidden_skill_recall_at_10.append(len(random_hidden) / max(len(hidden), 1))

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
        "protocol": "seed=42; source job excluded; retrieval relevance = candidate contains a held-out target skill; hide 40% of target skills; historical role holdout",
        "job_recommender": {
            "eligible_jobs": int(len(pool)), "sampled_queries": int(n),
            "precision_at_10": float(np.mean(precision_at_10)) if precision_at_10 else None,
            "hidden_skill_recall_at_10": float(np.mean(hidden_skill_recall_at_10)) if hidden_skill_recall_at_10 else None,
            "mean_reciprocal_rank": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else None,
            "random_precision_at_10": float(np.mean(random_precision_at_10)) if random_precision_at_10 else None,
            "random_hidden_skill_recall_at_10": float(np.mean(random_hidden_skill_recall_at_10)) if random_hidden_skill_recall_at_10 else None,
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
