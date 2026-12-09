import joblib
import numpy as np
import pandas as pd

from src.config import (
    FEEDBACK_ROLES,
    LEXICON_COLS,
    LSA_COLS,
    MODELS_DIR,
    PROCESSED_DIR,
    TABLES_DIR,
    TOXICITY_NAMES,
)
from src.crawler import fetch_live_url_dataframe
from src.feature_extractor import compute_exploratory_rbi, extract_lexicon_features, find_lexicon_matches
from src.issue_discovery import (
    compute_post_backlash_summary,
    discover_substantive_themes,
    extract_structured_feedback_items,
    generate_executive_brief_markdown,
)
from src.text_cleaner import explain_cleaning_and_slang, process_dataframe_comments
from src.weak_labeling import annotate_feedback_two_axes, assign_feedback_priority_tiers


def load_system_state():
    bundle_path = MODELS_DIR / "vietmod_pulse_bundle.joblib"
    bundle = joblib.load(bundle_path) if bundle_path.exists() else None
    df = pd.read_csv(PROCESSED_DIR / "final_detection.csv")
    posts = pd.read_csv(PROCESSED_DIR / "posts.csv")
    post_rank = pd.read_csv(TABLES_DIR / "post_backlash_ranking.csv")
    topic_pulse = pd.read_csv(TABLES_DIR / "topic_pulse_summary.csv")
    ablation = pd.read_csv(TABLES_DIR / "ablation_benchmark.csv")
    budget_eval = pd.read_csv(TABLES_DIR / "practical_budget_eval.csv")
    gold_qa = pd.read_csv(TABLES_DIR / "gold_annotation_summary.csv")
    cluster_diag = pd.read_csv(TABLES_DIR / "clustering_diagnostics.csv")
    return {
        "bundle": bundle,
        "df": df,
        "posts": posts,
        "post_rank": post_rank,
        "topic_pulse": topic_pulse,
        "ablation": ablation,
        "budget_eval": budget_eval,
        "gold_qa": gold_qa,
        "cluster_diag": cluster_diag,
    }


def build_feedback_evidence_tags(row_dict, lex_matches, decoded_pairs):
    tags = []
    role = int(row_dict.get("feedback_role", 0))
    if role == 2:
        tags.append("Reader Suggestion / Solution")
    elif role == 1:
        tags.append("Concrete Problem / Pain-Point")
    elif role == 3:
        tags.append("Information Need / Question")
    elif role == 4:
        tags.append("Lived Experience / Argument")
    else:
        tags.append("Casual / Low-Info Reaction")

    if decoded_pairs:
        pairs_str = ", ".join(f"{p['token']}→{p['normalized']}" for p in decoded_pairs[:3])
        tags.append(f"Slang ({pairs_str})")
    if "lex_constructive" in lex_matches:
        tags.append(f"Constructive ({', '.join(lex_matches['lex_constructive'][:2])})")
    if "lex_politics_social" in lex_matches:
        tags.append(f"Domain ({', '.join(lex_matches['lex_politics_social'][:2])})")
    if int(row_dict.get("toxicity_flag", 0)) == 1:
        tags.append("Tone Warning: Harsh / Hostile phrasing")
    return " | ".join(tags[:4])


def score_comments_dataframe(raw_comments_df, bundle, budget_pct=20.0):
    proc = process_dataframe_comments(raw_comments_df)
    lex_df = extract_lexicon_features(proc, out_path=None)
    for col in LEXICON_COLS:
        proc[col] = lex_df[col].values
    proc["RBI"] = compute_exploratory_rbi(proc)

    lsa_mat = bundle["text_space"].transform(proc["cleaned_content"].fillna("").tolist())
    for idx, col in enumerate(LSA_COLS):
        proc[col] = lsa_mat[:, idx]

    feat_cols = bundle["feature_cols"]
    X_scaled = bundle["scaler"].transform(proc[feat_cols].values.astype(float))

    ml_p_info = bundle["info_clf"].predict_proba(X_scaled)[:, 1]
    ml_role_probs = bundle["role_clf"].predict_proba(X_scaled)
    ml_p_tox = bundle["tox_clf"].predict_proba(X_scaled)[:, 1]

    prag_rows = [
        annotate_feedback_two_axes(txt, int(rep))
        for txt, rep in zip(proc["comment_content"].fillna(""), proc["is_reply"])
    ]
    prag_df = pd.DataFrame(prag_rows, index=proc.index)

    p_info = np.round(0.58 * ml_p_info + 0.42 * prag_df["prob_informative"].values, 4)
    p_tox = np.round(0.50 * ml_p_tox + 0.50 * prag_df["prob_toxic"].values, 4)

    role_classes = list(bundle["role_clf"].classes_)
    full_ml_roles = np.zeros((len(proc), 5), dtype=float)
    for c_idx, c_val in enumerate(role_classes):
        if 0 <= int(c_val) < 5:
            full_ml_roles[:, int(c_val)] = ml_role_probs[:, c_idx]
    prag_role_mat = np.vstack(prag_df["role_probs"].values)
    blended_roles = 0.52 * full_ml_roles + 0.48 * prag_role_mat

    roles_out = []
    for i in range(len(proc)):
        pr_r = int(prag_df["feedback_role"].iloc[i])
        if p_info[i] < 0.46 and pr_r == 0:
            roles_out.append(0)
        elif pr_r in (2, 3) and p_info[i] >= 0.48:
            roles_out.append(pr_r)
        else:
            best_sub = int(np.argmax(blended_roles[i, 1:]) + 1) if p_info[i] >= 0.50 else 0
            roles_out.append(best_sub)

    proc["feedback_role"] = np.array(roles_out, dtype=int)
    proc["feedback_role_name"] = proc["feedback_role"].map(FEEDBACK_ROLES)
    proc["is_informative"] = (proc["feedback_role"] > 0).astype(int)
    proc["prob_informative"] = p_info
    proc["toxicity_flag"] = ((p_tox >= 0.52) | (prag_df["toxicity_flag"].values == 1)).astype(int)
    proc["toxicity_name"] = proc["toxicity_flag"].map(TOXICITY_NAMES)
    proc["prob_toxic"] = p_tox
    proc["label_name"] = proc["feedback_role_name"]

    proc = assign_feedback_priority_tiers(proc, budget_pct=budget_pct)

    reasons = []
    for r in proc.itertuples(index=False):
        exp = explain_cleaning_and_slang(r.comment_content)
        l_matches = find_lexicon_matches(r.cleaned_content)
        reasons.append(build_feedback_evidence_tags(r._asdict(), l_matches, exp["decoded_pairs"]))
    proc["explanation_tags"] = reasons
    return proc.sort_values("priority_rank", ascending=True).reset_index(drop=True)


def analyze_single_comment(text, is_reply=0, likes=0, bundle=None):
    exp = explain_cleaning_and_slang(text)
    single_df = pd.DataFrame([{
        "commenter_id": "usr_live_demo",
        "anon_user_id": "usr_live_demo",
        "comment_id": "cmt_live_01",
        "parent_id": "cmt_root" if is_reply else None,
        "post_id": "post_live",
        "platform": "Live Inspector",
        "topic": "youtube_live",
        "likes": int(likes),
        "is_reply": int(is_reply),
        "thread_reply_count": 0,
        "comment_content": str(text or ""),
    }])
    scored = score_comments_dataframe(single_df, bundle=bundle, budget_pct=20.0)
    row = scored.iloc[0]
    return {
        "raw_text": exp["raw_text"],
        "cleaned_text": exp["cleaned_text"],
        "decoded_pairs": exp["decoded_pairs"],
        "stages": exp["stages"],
        "behavioural": exp["behavioural"],
        "feedback_role": int(row["feedback_role"]),
        "feedback_role_name": str(row["feedback_role_name"]),
        "is_informative": int(row["is_informative"]),
        "prob_informative": float(row["prob_informative"]),
        "utility_score": float(row["utility_score"]),
        "toxicity_flag": int(row["toxicity_flag"]),
        "toxicity_name": str(row["toxicity_name"]),
        "prob_toxic": float(row["prob_toxic"]),
        "predicted_class": str(row["feedback_role_name"]),
        "triage_tier": str(row["triage_tier"]),
        "explanation_tags": str(row["explanation_tags"]),
    }


def analyze_scope_bundle(
    scope_df,
    scope_title,
    budget_pct=20.0,
    n_themes=None,
    include_hostile_info=True,
):
    triaged = assign_feedback_priority_tiers(scope_df, budget_pct=budget_pct).copy()
    if "explanation_tags" not in triaged.columns:
        reasons = []
        for r in triaged.itertuples(index=False):
            exp = explain_cleaning_and_slang(r.comment_content)
            l_matches = find_lexicon_matches(r.cleaned_content)
            reasons.append(build_feedback_evidence_tags(r._asdict(), l_matches, exp["decoded_pairs"]))
        triaged["explanation_tags"] = reasons
    triaged = triaged.sort_values("priority_rank", ascending=True).reset_index(drop=True)

    themes, sil = discover_substantive_themes(
        triaged,
        n_themes=n_themes,
        only_informative=True,
        include_hostile_informative=include_hostile_info,
    )
    structured = extract_structured_feedback_items(triaged, top_n_per_role=30)
    brief_md = generate_executive_brief_markdown(scope_title, triaged, themes, structured_items=structured)
    post_summary = compute_post_backlash_summary(triaged)

    n = len(triaged)
    n_posts = int(triaged["post_id"].nunique()) if "post_id" in triaged.columns else 1
    n_info = int((triaged["is_informative"] == 1).sum())
    n_prob = int((triaged["feedback_role"] == 1).sum())
    n_sug = int((triaged["feedback_role"] == 2).sum())
    n_ques = int((triaged["feedback_role"] == 3).sum())
    n_exp = int((triaged["feedback_role"] == 4).sum())
    n_host = int((triaged["toxicity_flag"] == 1).sum())
    n_host_info = int(((triaged["toxicity_flag"] == 1) & (triaged["is_informative"] == 1)).sum())
    k_rev = max(1, int(np.ceil(n * (budget_pct / 100.0))))
    avg_richness = float(post_summary["feedback_density_score"].mean()) if len(post_summary) > 0 else 0.0

    kpis = {
        "scope_title": scope_title,
        "total_comments": n,
        "total_posts": n_posts,
        "informative_count": n_info,
        "informative_pct": round(100.0 * n_info / max(n, 1), 1),
        "casual_count": n - n_info,
        "casual_pct": round(100.0 * (n - n_info) / max(n, 1), 1),
        "problem_count": n_prob,
        "suggestion_count": n_sug,
        "question_count": n_ques,
        "experience_count": n_exp,
        "hostile_count": n_host,
        "hostile_informative_count": n_host_info,
        "discovered_k": len(themes),
        "theme_silhouette": sil,
        "budget_pct": budget_pct,
        "reviewed_count": k_rev,
        "richness_score": round(avg_richness, 1),
    }
    return {
        "kpis": kpis,
        "triaged_df": triaged,
        "themes": themes,
        "structured": structured,
        "brief_md": brief_md,
    }


def crawl_and_analyze_youtube_live(target_url, bundle, max_comments=180, budget_pct=20.0, include_hostile_info=True):
    post_meta, raw_df = fetch_live_url_dataframe(target_url, max_comments=max_comments, use_cache=True)
    if len(raw_df) == 0:
        raise ValueError("No public comments found at this URL.")
    scored_df = score_comments_dataframe(raw_df, bundle=bundle, budget_pct=budget_pct)
    res = analyze_scope_bundle(
        scored_df,
        scope_title=post_meta["post_content"],
        budget_pct=budget_pct,
        n_themes=None,
        include_hostile_info=include_hostile_info,
    )
    res["post_meta"] = post_meta
    return res
