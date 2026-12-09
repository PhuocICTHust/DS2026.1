import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from src.config import FEEDBACK_ROLES, RANDOM_STATE, TABLES_DIR, TOPIC_DISPLAY_NAMES

VIET_THEME_STOPWORDS = [
    "không", "được", "người", "nhiều", "số", "năm", "user_mention", "link", "media",
    "cũng", "nhưng", "rồi", "có", "cho", "với", "mình", "bạn", "tôi", "này", "đó",
    "khi", "nên", "phải", "làm", "thấy", "biết", "nói", "đi", "ra", "vào", "lại",
    "còn", "hơn", "như", "thế", "sao", "gì", "ai", "đâu", "đây", "vậy", "thôi",
    "quá", "rất", "luôn", "thật", "chỉ", "mới", "đã", "đang", "sẽ", "vẫn", "cả",
    "một", "hai", "ba", "mỗi", "mọi", "việc", "chuyện", "cách", "kiểu", "phần",
    "anh", "chị", "em", "ông", "bà", "họ", "chúng", "ta", "nó", "mày", "tao",
    "theo", "trên", "dưới", "trong", "ngoài", "trước", "sau", "lúc", "giờ", "ngày",
    "chẳng", "chưa", "đừng", "hãy", "cứ", "vừa", "đều", "vì", "do", "bị", "để",
    "hay", "hoặc", "nếu", "mà", "thì", "là", "của", "và", "từ", "đến", "về", "tại",
    "chửi_tục", "chửi_tục_mạnh", "chửi_tục_phủ_định", "quá_mức",
]


def select_adaptive_kmeans(X_tfidf, k_override=None):
    n_rows, n_feats = X_tfidf.shape
    if k_override is not None and k_override >= 2:
        k_use = min(int(k_override), n_rows - 1, n_feats)
        km = KMeans(n_clusters=k_use, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_tfidf)
        sil = float(silhouette_score(X_tfidf, labels)) if len(set(labels)) > 1 else 0.0
        return km, labels, round(sil, 4), [{"k": k_use, "silhouette": round(sil, 4)}]

    k_max = min(8, max(2, n_rows // 18), n_rows - 1, n_feats)
    if k_max <= 2:
        km = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_tfidf)
        sil = float(silhouette_score(X_tfidf, labels)) if len(set(labels)) > 1 else 0.0
        return km, labels, round(sil, 4), [{"k": 2, "silhouette": round(sil, 4)}]

    best_km = None
    best_labels = None
    best_sil = -1.0
    curve = []
    for k_cand in range(2, k_max + 1):
        km = KMeans(n_clusters=k_cand, n_init=8, random_state=RANDOM_STATE)
        lbls = km.fit_predict(X_tfidf)
        if len(set(lbls)) < 2:
            continue
        sil = float(silhouette_score(X_tfidf, lbls))
        curve.append({"k": int(k_cand), "silhouette": round(sil, 4)})
        if sil > best_sil:
            best_sil = sil
            best_km = km
            best_labels = lbls

    if best_km is None:
        best_km = KMeans(n_clusters=2, n_init=8, random_state=RANDOM_STATE)
        best_labels = best_km.fit_predict(X_tfidf)
        best_sil = 0.0
    return best_km, best_labels, round(best_sil, 4), curve


def discover_substantive_themes(
    df_subset,
    n_themes=None,
    only_informative=True,
    include_hostile_informative=True,
):
    work = df_subset.copy()
    if only_informative and "is_informative" in work.columns:
        info_sub = work[work["is_informative"] == 1].copy()
        if len(info_sub) >= 8:
            work = info_sub

    if not include_hostile_informative and "toxicity_flag" in work.columns:
        civil_sub = work[work["toxicity_flag"] == 0].copy()
        if len(civil_sub) >= 8:
            work = civil_sub

    work["cleaned_content"] = work["cleaned_content"].fillna("").astype(str)
    work = work[work["cleaned_content"].str.split().str.len() >= 4].copy()
    if len(work) < 6:
        return [], 0.0

    if len(work) < 12:
        top_sub = work.sort_values("utility_score", ascending=False).head(3)
        quotes = [
            {
                "comment_id": str(r.get("comment_id", "")),
                "post_id": str(r.get("post_id", "")),
                "likes": int(r.get("likes", 0)),
                "utility_score": round(float(r.get("utility_score", 0.6)), 3),
                "role_name": FEEDBACK_ROLES.get(int(r.get("feedback_role", 1)), "Feedback"),
                "is_hostile": int(r.get("toxicity_flag", 0)),
                "text": str(r.get("comment_content", ""))[:260],
            }
            for _, r in top_sub.iterrows()
        ]
        single_theme = [{
            "theme_id": 1,
            "theme_title": "Primary Reader Discussion",
            "keywords": ["phản ánh chung"],
            "comment_count": int(len(work)),
            "post_count": int(work["post_id"].nunique()) if "post_id" in work.columns else 1,
            "share_pct": 100.0,
            "problem_count": int((work.get("feedback_role", 0) == 1).sum()),
            "suggestion_count": int((work.get("feedback_role", 0) == 2).sum()),
            "question_count": int((work.get("feedback_role", 0) == 3).sum()),
            "hostile_count": int((work.get("toxicity_flag", 0) == 1).sum()),
            "constructive_pct": 100.0,
            "total_likes": int(work["likes"].fillna(0).sum()),
            "top_quotes": quotes,
        }]
        return single_theme, 0.0

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=900,
        min_df=2 if len(work) >= 24 else 1,
        max_df=0.82,
        stop_words=VIET_THEME_STOPWORDS,
        sublinear_tf=True,
    )
    try:
        X_tfidf = vec.fit_transform(work["cleaned_content"].tolist())
    except ValueError:
        return [], 0.0

    if X_tfidf.shape[1] < 2 or X_tfidf.shape[0] < 6:
        return [], 0.0

    km, clusters, sil, _ = select_adaptive_kmeans(X_tfidf, k_override=n_themes)
    work = work.reset_index(drop=True)
    work["theme_cluster"] = clusters

    vocab = np.array(vec.get_feature_names_out())
    total_valid = len(work)
    max_log_likes = max(float(np.log1p(work["likes"].fillna(0).clip(lower=0)).max()), 1.0)
    themes = []

    for cid in range(km.n_clusters):
        mask = clusters == cid
        if not np.any(mask):
            continue
        sub = work[mask].copy()
        sub_X = X_tfidf[mask]
        centroid = km.cluster_centers_[cid]
        c_norm = max(float(np.linalg.norm(centroid)), 1e-8)
        sims = np.asarray(sub_X.dot(centroid)).ravel() / c_norm

        p_inf = sub["prob_informative"].values if "prob_informative" in sub.columns else np.full(len(sub), 0.7)
        l_norm = np.log1p(sub["likes"].fillna(0).clip(lower=0).values) / max_log_likes
        sub["cluster_utility"] = 0.45 * sims + 0.35 * p_inf + 0.20 * l_norm

        top_idx = centroid.argsort()[::-1][:6]
        kw_list = [str(vocab[i]) for i in top_idx if centroid[i] > 0][:5]
        if not kw_list:
            kw_list = ["phản ánh độc giả"]

        title_terms = [w.replace("_", " ").title() for w in kw_list[:3]]
        theme_title = " / ".join(title_terms)

        prob_cnt = int((sub.get("feedback_role", 0) == 1).sum())
        sug_cnt = int((sub.get("feedback_role", 0) == 2).sum())
        ques_cnt = int((sub.get("feedback_role", 0) == 3).sum())
        host_cnt = int((sub.get("toxicity_flag", 0) == 1).sum())
        action_pct = round(100.0 * (prob_cnt + sug_cnt + ques_cnt) / len(sub), 1)

        top_quotes_df = sub.sort_values("cluster_utility", ascending=False).head(3)
        quotes = []
        for _, r in top_quotes_df.iterrows():
            r_id = int(r.get("feedback_role", 1))
            t_flag = int(r.get("toxicity_flag", 0))
            role_tag = FEEDBACK_ROLES.get(r_id, "Informative")
            if t_flag == 1:
                role_tag += " | Harsh Tone"
            quotes.append({
                "comment_id": str(r.get("comment_id", "")),
                "post_id": str(r.get("post_id", "")),
                "likes": int(r.get("likes", 0)),
                "utility_score": round(float(r["cluster_utility"]), 3),
                "class_name": role_tag,
                "role_name": role_tag,
                "is_hostile": t_flag,
                "text": str(r.get("comment_content", ""))[:270],
            })

        themes.append({
            "theme_id": int(cid + 1),
            "theme_title": theme_title,
            "keywords": kw_list,
            "comment_count": int(len(sub)),
            "post_count": int(sub["post_id"].nunique()) if "post_id" in sub.columns else 1,
            "share_pct": round(100.0 * len(sub) / total_valid, 1),
            "problem_count": prob_cnt,
            "suggestion_count": sug_cnt,
            "question_count": ques_cnt,
            "hostile_count": host_cnt,
            "constructive_pct": action_pct,
            "total_likes": int(sub["likes"].fillna(0).sum()),
            "top_quotes": quotes,
        })

    themes.sort(key=lambda x: (x["problem_count"] + x["suggestion_count"] + x["question_count"], x["comment_count"]), reverse=True)
    for idx, th in enumerate(themes, start=1):
        th["theme_id"] = idx
    return themes, sil


def extract_structured_feedback_items(df_subset, top_n_per_role=25):
    work = df_subset.copy()
    if "utility_score" not in work.columns:
        work["utility_score"] = work.get("prob_informative", 0.5)

    out = {}
    role_keys = [
        (1, "problems"),
        (2, "suggestions"),
        (3, "questions"),
        (4, "experiences"),
    ]
    for r_code, key_name in role_keys:
        sub = work[work["feedback_role"] == r_code].sort_values("utility_score", ascending=False).head(top_n_per_role)
        items = []
        for _, r in sub.iterrows():
            items.append({
                "comment_id": str(r.get("comment_id", "")),
                "post_id": str(r.get("post_id", "")),
                "platform": str(r.get("platform", "")),
                "topic_display": TOPIC_DISPLAY_NAMES.get(str(r.get("topic", "")), str(r.get("topic", ""))),
                "role_name": FEEDBACK_ROLES.get(r_code, ""),
                "utility_score": round(float(r.get("utility_score", 0.0)), 3),
                "likes": int(r.get("likes", 0)),
                "toxicity_flag": int(r.get("toxicity_flag", 0)),
                "text": str(r.get("comment_content", ""))[:300],
            })
        out[key_name] = items
    return out


def compute_post_backlash_summary(df, posts_df=None):
    grp = df.groupby("post_id").agg(
        topic=("topic", "first"),
        platform=("platform", "first"),
        total_comments=("comment_id", "count"),
        reply_comments=("is_reply", "sum"),
        total_likes=("likes", "sum"),
        informative_count=("is_informative", "sum"),
        problem_count=("feedback_role", lambda s: int((s == 1).sum())),
        suggestion_count=("feedback_role", lambda s: int((s == 2).sum())),
        question_count=("feedback_role", lambda s: int((s == 3).sum())),
        toxic_count=("toxicity_flag", "sum"),
        mean_utility=("utility_score", "mean"),
    ).reset_index()

    grp["informative_rate"] = np.round(grp["informative_count"] / grp["total_comments"].clip(lower=1), 4)
    grp["actionable_rate"] = np.round(
        (grp["problem_count"] + grp["suggestion_count"] + grp["question_count"]) / grp["total_comments"].clip(lower=1), 4
    )
    grp["toxic_rate"] = np.round(grp["toxic_count"] / grp["total_comments"].clip(lower=1), 4)
    grp["reply_ratio"] = np.round(grp["reply_comments"] / grp["total_comments"].clip(lower=1), 4)

    richness = (
        52.0 * grp["informative_rate"]
        + 30.0 * grp["actionable_rate"]
        + 18.0 * np.log1p(grp["total_comments"]) / np.log1p(grp["total_comments"].max() + 1)
    )
    grp["feedback_density_score"] = np.round(np.clip(richness, 0.0, 100.0), 1)
    grp["backlash_score"] = grp["feedback_density_score"]
    grp["risk_level"] = np.where(
        grp["feedback_density_score"] >= 58.0,
        "High Feedback Richness",
        np.where(grp["feedback_density_score"] >= 38.0, "Moderate Feedback", "Casual / Low-Info"),
    )

    if posts_df is not None and "post_content" in posts_df.columns:
        meta = posts_df[["post_id", "post_content"]].drop_duplicates("post_id")
        grp = grp.merge(meta, on="post_id", how="left")
    else:
        grp["post_content"] = grp["post_id"]

    grp["topic_display"] = grp["topic"].map(lambda t: TOPIC_DISPLAY_NAMES.get(t, t))
    return grp.sort_values(["feedback_density_score", "total_comments"], ascending=False).reset_index(drop=True)


def compute_topic_pulse_table(df):
    t_grp = df.groupby("topic").agg(
        posts=("post_id", "nunique"),
        comments=("comment_id", "count"),
        replies=("is_reply", "sum"),
        likes=("likes", "sum"),
        informative_pct=("is_informative", lambda s: round(100.0 * s.mean(), 2)),
        problem_pct=("feedback_role", lambda s: round(100.0 * (s == 1).mean(), 2)),
        suggestion_pct=("feedback_role", lambda s: round(100.0 * (s == 2).mean(), 2)),
        question_pct=("feedback_role", lambda s: round(100.0 * (s == 3).mean(), 2)),
        experience_pct=("feedback_role", lambda s: round(100.0 * (s == 4).mean(), 2)),
        casual_pct=("feedback_role", lambda s: round(100.0 * (s == 0).mean(), 2)),
        hostile_pct=("toxicity_flag", lambda s: round(100.0 * s.mean(), 2)),
    ).reset_index()
    t_grp["topic_display"] = t_grp["topic"].map(lambda t: TOPIC_DISPLAY_NAMES.get(t, t))
    t_grp = t_grp.sort_values("informative_pct", ascending=False).reset_index(drop=True)
    t_grp.to_csv(TABLES_DIR / "topic_pulse_summary.csv", index=False, encoding="utf-8")
    return t_grp


def generate_executive_brief_markdown(scope_title, df_scope, themes, structured_items=None):
    n = len(df_scope)
    if n == 0:
        return "# Public Feedback Synthesis Report\nNo comments available."
    n_posts = int(df_scope["post_id"].nunique()) if "post_id" in df_scope.columns else 1
    n_info = int((df_scope["is_informative"] == 1).sum())
    n_prob = int((df_scope["feedback_role"] == 1).sum())
    n_sug = int((df_scope["feedback_role"] == 2).sum())
    n_ques = int((df_scope["feedback_role"] == 3).sum())
    n_exp = int((df_scope["feedback_role"] == 4).sum())
    n_host = int((df_scope["toxicity_flag"] == 1).sum())
    n_host_info = int(((df_scope["toxicity_flag"] == 1) & (df_scope["is_informative"] == 1)).sum())

    lines = [
        f"# VietPulse Public Feedback Report: {scope_title}",
        "",
        "## 1. Corpus & Actionable Feedback Breakdown",
        f"- **Scope:** {n:,} public comments across **{n_posts:,}** articles/videos",
        f"- **Informative Comments Retained:** {n_info:,} ({100.0 * n_info / n:.1f}%)",
        f"  - **Problem / Pain-Point Reports:** {n_prob:,} ({100.0 * n_prob / n:.1f}%)",
        f"  - **Actionable Reader Suggestions:** {n_sug:,} ({100.0 * n_sug / n:.1f}%)",
        f"  - **Unanswered Reader Questions:** {n_ques:,} ({100.0 * n_ques / n:.1f}%)",
        f"  - **Personal Experiences & Arguments:** {n_exp:,} ({100.0 * n_exp / n:.1f}%)",
        f"- **Casual / Non-informative Chatter Filtered:** {n - n_info:,} ({100.0 * (n - n_info) / n:.1f}%)",
        f"- **Hostile Tone Tag (Auxiliary):** {n_host:,} total ({n_host_info:,} still contain informative feedback and were preserved)",
        "",
        f"## 2. Adaptively Discovered Issue Clusters (k = {len(themes)})",
    ]
    if not themes:
        lines.append("- Insufficient multi-comment overlap to form distinct clusters.")
    else:
        for th in themes:
            lines.append(
                f"### Issue #{th['theme_id']}: {th['theme_title']} "
                f"({th['comment_count']} comments across {th['post_count']} posts | "
                f"Problems: {th['problem_count']}, Suggestions: {th['suggestion_count']}, Questions: {th['question_count']})"
            )
            lines.append(f"- **Key Terms:** `{', '.join(th['keywords'])}`")
            for q in th["top_quotes"][:2]:
                lines.append(f"  - *[{q['role_name']} | Utility={q['utility_score']} | Likes={q['likes']}]* \"{q['text']}\"")
            lines.append("")

    if structured_items:
        if structured_items.get("suggestions"):
            lines.append("## 3. Top Extracted Reader Suggestions")
            for it in structured_items["suggestions"][:4]:
                lines.append(f"- *(Post {it['post_id']} | Utility={it['utility_score']})* \"{it['text']}\"")
            lines.append("")
        if structured_items.get("questions"):
            lines.append("## 4. Top Unanswered Reader Questions")
            for it in structured_items["questions"][:4]:
                lines.append(f"- *(Post {it['post_id']} | Utility={it['utility_score']})* \"{it['text']}\"")
            lines.append("")

    lines.extend([
        "## 5. Methodological Scope & Limitations",
        "- *Findings summarize themes and reader feedback within collected public comments on sampled VnExpress articles and YouTube videos; self-selected online commenters do not represent a demographic census of the general Vietnamese population.*",
    ])
    return "\n".join(lines)
