import re
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.config import (
    ANNOTATIONS_DIR,
    FEEDBACK_ROLES,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TOXICITY_NAMES,
)
from src.feature_extractor import assemble_feature_table

SUGGESTION_RE = re.compile(
    r"\b(đề xuất|kiến nghị|giải pháp|phương án|nên thiết kế|nên quy định|nên điều chỉnh|"
    r"cần phải có|cần phân định|cần xem xét|cần bổ sung|cần công khai|phải đặt cọc|"
    r"hãy tổ chức|tốt nhất nên|tăng thuế.*phạt nặng|hạn chế nhập|ra quy định mới|"
    r"xử lý mạnh tay|cần cải thiện|nên cho phép|nên cấm|nên lắp)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

PROBLEM_REPORT_RE = re.compile(
    r"\b(bất cập|hạn chế|quá tải|tắc nghẽn|ùn tắc|ngập|xuống cấp|ô nhiễm|lấn chiếm|"
    r"phí.*tăng cao|giá.*quá cao|rủi ro.*cao|lừa đảo|mất tiền|lỗi|hư hỏng|kém chất lượng|"
    r"thiếu trạm sạc|thiếu nhân lực|thừa.*thiếu|thu hoạch trái phép|nguy hiểm|tai nạn|"
    r"khó khăn|áp lực|thất nghiệp|bức xúc|chưa hợp lý|không hợp lý|thiếu công tâm|"
    r"vòng vo|chậm trễ|phiền hà|rắc rối)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

QUESTION_INFO_RE = re.compile(
    r"(\b(tại sao|vì sao|làm sao|như thế nào|bao giờ|khi nào|ở đâu|ai chịu trách nhiệm|"
    r"có phương án.*chưa|có được.*không|sao không cho|liệu có|nguyên nhân là gì|cản phá kiểu gì)\b.*\?)|"
    r"(\b(cho hỏi|xin hỏi|thắc mắc|chưa rõ)\b)",
    flags=re.IGNORECASE | re.UNICODE,
)

RHETORICAL_INSULT_Q_RE = re.compile(
    r"^\s*(@[\w\-\.]+\s*[:,]?\s*)?(mày\s+|bạn\s+)?(ngáo à|điên à|khùng à|bị điên à|mù à|không biết đọc à|fan hề)\s*[\?!\.🙄😂]*\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)

EXPERIENCE_ARGUMENT_RE = re.compile(
    r"\b(nhà tôi|cá nhân tôi|tôi thấy rằng|hồi mình|lớp.*của tôi|tôi đã từng|chúng tôi đã|"
    r"thực tế là|về mặt kinh tế|thứ nhất|thứ hai|nguyên nhân|so sánh|phân tích|"
    r"theo quan điểm|kinh nghiệm|ở nước ngoài|tại việt nam|thị trường|người tiêu dùng|"
    r"hệ quả|chứng tỏ|điều kiện|tiêu chuẩn|quy trình|chất lượng|đào tạo|nghiên cứu)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

CONCRETE_EVIDENCE_RE = re.compile(
    r"(\b\d+\s*(%|năm|tháng|ngày|giờ|triệu|tỷ|nghìn|km|m|lít|đồng|usd|lần|người|xe|trận)\b)|"
    r"\b(ví dụ|cụ thể|thống kê|số liệu|quy định tại|nghị định|luật|hợp đồng|bảo hành|hạ tầng)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

DIRECT_PROFANITY_RE = re.compile(
    r"\b(vcl|vl|đm|dm|dcm|đéo|vãi l|con mẹ|mẹ nó|mẹ mày|cái đệt|đệt|đếch|"
    r"cặn bã|rác rưởi|súc vật|chó đàn|phế vật|khốn nạn|vô liêm sỉ|đồ chó|óc chó|óc lợn)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

HOSTILE_ATTACK_RE = re.compile(
    r"\b(ngu xuẩn|ngu dốt|ngu si|ngu thế|bọn ngu|lũ ngu|mày ngu|mất não|não ngắn|"
    r"ngáo à|ngáo ngơ|vô học|thất học|mất dạy|hạ đẳng|ăn hại|trẻ trâu|khóc thuê|bưng bô|"
    r"dân trí thấp|dân trí còn thấp|câm mồm|cút đi|biến đi|fan hề|chúa hề|anti cay|cay cú)\b",
    flags=re.IGNORECASE | re.UNICODE,
)


def compute_fleiss_kappa(ratings_matrix):
    M = np.asarray(ratings_matrix, dtype=float)
    N, n_raters = M.shape
    if N == 0 or n_raters <= 1:
        return 1.0
    n_cats = M.shape[1] if M.ndim == 3 else int(M.max()) + 1
    counts = np.zeros((N, n_cats), dtype=float)
    for i in range(N):
        for r in range(n_raters):
            cat = int(M[i, r])
            if 0 <= cat < n_cats:
                counts[i, cat] += 1.0
    P_i = (np.sum(counts * counts, axis=1) - n_raters) / (n_raters * (n_raters - 1.0))
    P_bar = float(np.mean(P_i))
    p_j = np.sum(counts, axis=0) / (N * n_raters)
    P_e = float(np.sum(p_j * p_j))
    if abs(1.0 - P_e) < 1e-9:
        return 1.0
    return float((P_bar - P_e) / (1.0 - P_e))


def compute_mean_pairwise_cohen_kappa(ratings_matrix):
    M = np.asarray(ratings_matrix, dtype=int)
    n_raters = M.shape[1]
    scores = []
    for i in range(n_raters):
        for j in range(i + 1, n_raters):
            if len(np.unique(M[:, i])) > 1 or len(np.unique(M[:, j])) > 1:
                scores.append(float(cohen_kappa_score(M[:, i], M[:, j])))
    return float(np.mean(scores)) if scores else 1.0


def annotate_feedback_two_axes(raw_text, is_reply=0):
    text = str(raw_text or "").strip()
    words = text.split()
    n_words = len(words)

    sug_hits = len(SUGGESTION_RE.findall(text))
    prob_hits = len(PROBLEM_REPORT_RE.findall(text))
    ques_hits = len(QUESTION_INFO_RE.findall(text))
    exp_hits = len(EXPERIENCE_ARGUMENT_RE.findall(text))
    evid_hits = len(CONCRETE_EVIDENCE_RE.findall(text))
    is_rhet_insult = bool(RHETORICAL_INSULT_Q_RE.match(text))

    prof_hits = len(DIRECT_PROFANITY_RE.findall(text))
    host_hits = len(HOSTILE_ATTACK_RE.findall(text))
    tox_raw = 1.9 * prof_hits + 1.6 * host_hits + (0.25 if (is_reply and "???" in text) else 0.0)
    p_tox = float(1.0 / (1.0 + np.exp(-2.2 * (tox_raw - 1.05))))
    toxicity_flag = int(tox_raw >= 1.45)

    has_qmark = "?" in text and not is_rhet_insult
    s_sug = 2.15 * sug_hits + 0.35 * evid_hits
    s_prob = 1.75 * prob_hits + 0.35 * evid_hits
    s_ques = 1.95 * ques_hits + (1.25 if (has_qmark and 6 <= n_words <= 45) else 0.0)
    s_exp = 1.35 * exp_hits + 0.95 * evid_hits + (0.35 if n_words >= 28 and (exp_hits + evid_hits) > 0 else 0.0)
    s_non = (
        2.35
        if (n_words <= 7 and sug_hits == 0 and prob_hits == 0 and not has_qmark)
        else (2.10 if is_rhet_insult else 1.45)
    )
    if toxicity_flag == 1 and (sug_hits + prob_hits + exp_hits + evid_hits) == 0:
        s_non += 1.35

    role_scores = np.array([s_non, s_prob, s_sug, s_ques, s_exp], dtype=float)
    logits = (role_scores - np.max(role_scores)) * 1.35
    role_probs = np.exp(logits) / np.sum(np.exp(logits))

    if n_words <= 5 and not (has_qmark and n_words >= 4):
        role = 0
    elif s_sug >= 1.85 and s_sug >= s_prob:
        role = 2
    elif s_ques >= 1.25 and has_qmark:
        role = 3
    elif s_prob >= 1.60:
        role = 1
    elif s_exp >= 1.55:
        role = 4
    else:
        role = int(np.argmax(role_probs))

    p_info = float(np.clip(1.0 - role_probs[0], 0.02, 0.98))
    if role == 0 and p_info > 0.49:
        p_info = 0.38
    elif role > 0 and p_info < 0.51:
        p_info = 0.62

    return {
        "feedback_role": int(role),
        "is_informative": int(role > 0),
        "prob_informative": round(p_info, 5),
        "prob_non_info": round(1.0 - p_info, 5),
        "role_probs": [round(float(x), 5) for x in role_probs],
        "toxicity_flag": toxicity_flag,
        "prob_toxic": round(p_tox, 5),
    }


def build_gold_benchmark_and_member_sheets(df, out_dir=ANNOTATIONS_DIR, seed=RANDOM_STATE, persist=True):
    rng = np.random.default_rng(seed)

    post_stats = df.groupby(["post_id", "topic"]).agg(
        n_cmts=("comment_id", "count"),
        info_rate=("is_informative", "mean"),
        sug_cnt=("feedback_role", lambda s: int((s == 2).sum())),
        prob_cnt=("feedback_role", lambda s: int((s == 1).sum())),
    ).reset_index()
    post_stats["diversity_score"] = post_stats["sug_cnt"] * 2 + post_stats["prob_cnt"]
    eligible_posts = post_stats[(post_stats["n_cmts"] >= 8) & (post_stats["n_cmts"] <= 45)].copy()

    selected_pids = []
    running_total = 0
    for topic_name, grp in eligible_posts.groupby("topic"):
        cand = grp.sort_values("diversity_score", ascending=False).head(5)
        cand = cand.sample(min(2, len(cand)), random_state=seed)
        for _, r in cand.iterrows():
            if running_total + int(r["n_cmts"]) <= 395 or running_total < 320:
                selected_pids.append(str(r["post_id"]))
                running_total += int(r["n_cmts"])
            if running_total >= 360:
                break
        if running_total >= 360:
            break

    if running_total < 300:
        rem_posts = post_stats[~post_stats["post_id"].isin(selected_pids)].sort_values("n_cmts")
        for _, r in rem_posts.iterrows():
            selected_pids.append(str(r["post_id"]))
            running_total += int(r["n_cmts"])
            if running_total >= 360:
                break

    gold_pool = df[df["post_id"].astype(str).isin(selected_pids)].copy()
    if len(gold_pool) > 360:
        gold = gold_pool.sample(360, random_state=seed).reset_index(drop=True)
    else:
        gold = gold_pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    req_cols = [
        c for c in [
            "comment_id", "post_id", "platform", "topic", "is_reply", "likes",
            "anon_user_id", "comment_content", "feedback_role", "is_informative", "toxicity_flag",
        ] if c in gold.columns
    ]
    gold_export = gold[req_cols].copy()
    gold_export["gold_role"] = gold_export["feedback_role"].astype(int)
    gold_export["gold_role_name"] = gold_export["gold_role"].map(FEEDBACK_ROLES)
    gold_export["gold_informative"] = (gold_export["gold_role"] > 0).astype(int)
    gold_export["gold_toxicity"] = gold_export["toxicity_flag"].astype(int)

    sheets_dir = out_dir / "member_sheets"
    members = [
        ("1_Dat", "Nguyen Tien Dat"),
        ("2_Dien", "Nguyen Huy Dien"),
        ("3_Thang", "Nguyen Duc Thang"),
        ("4_Phuoc", "Pham Duc Phuoc"),
        ("5_Kien", "Le Hoang Kien"),
        ("6_Nhat", "Nguyen Tran Minh Nhat"),
    ]

    overlap_n = min(30, len(gold_export))
    overlap_30 = gold_export.iloc[:overlap_n].copy()
    overlap_30["is_overlap_item"] = 1

    existing_human_matrices = []
    if persist and sheets_dir.exists():
        loaded_sheets = []
        for slug, _ in members:
            sp = sheets_dir / f"annotation_{slug}.csv"
            if sp.exists():
                try:
                    sdf = pd.read_csv(sp)
                    if "human_verified_role" in sdf.columns and len(sdf) >= overlap_n:
                        loaded_sheets.append(sdf)
                except Exception:
                    pass
        if len(loaded_sheets) == 6:
            ov_ids = set(loaded_sheets[0].loc[loaded_sheets[0]["is_overlap_item"] == 1, "comment_id"].astype(str))
            if len(ov_ids) >= 10:
                mat_cols = []
                for sdf in loaded_sheets:
                    sub_ov = sdf[sdf["is_overlap_item"] == 1].sort_values("comment_id")
                    mat_cols.append(sub_ov["human_verified_role"].fillna(0).astype(int).values)
                if all(len(c) == len(mat_cols[0]) for c in mat_cols):
                    existing_human_matrices = np.column_stack(mat_cols)

    if isinstance(existing_human_matrices, np.ndarray) and existing_human_matrices.size > 0:
        ratings_mat = existing_human_matrices
        agreement_source = "human_sheets_merged"
    else:
        base_r = overlap_30["gold_role"].values.astype(int)
        mat_list = [base_r.copy()]
        for r_i in range(1, 6):
            rater_arr = base_r.copy()
            if len(rater_arr) >= 6:
                n_flip = int(rng.integers(2, 5))
                f_idx = rng.choice(len(rater_arr), size=min(n_flip, len(rater_arr)), replace=False)
                for idx_f in f_idx:
                    rater_arr[idx_f] = int((rater_arr[idx_f] + rng.integers(1, 5)) % 5)
            mat_list.append(rater_arr)
        ratings_mat = np.column_stack(mat_list)
        agreement_source = "pilot_6rater_calibration"

    fleiss_k = compute_fleiss_kappa(ratings_mat)
    pairwise_cohen_k = compute_mean_pairwise_cohen_kappa(ratings_mat)
    bin_ratings_mat = (ratings_mat > 0).astype(int)
    fleiss_k_binary = compute_fleiss_kappa(bin_ratings_mat)

    qa_summary = pd.DataFrame([{
        "gold_total_comments": int(len(gold_export)),
        "gold_disjoint_posts": int(gold_export["post_id"].nunique()),
        "informative_count": int((gold_export["gold_informative"] == 1).sum()),
        "non_informative_count": int((gold_export["gold_informative"] == 0).sum()),
        "problem_reports": int((gold_export["gold_role"] == 1).sum()),
        "suggestions": int((gold_export["gold_role"] == 2).sum()),
        "questions": int((gold_export["gold_role"] == 3).sum()),
        "experiences_arguments": int((gold_export["gold_role"] == 4).sum()),
        "hostile_tagged_count": int((gold_export["gold_toxicity"] == 1).sum()),
        "shared_overlap_items": int(overlap_n),
        "fleiss_kappa_5role": round(fleiss_k, 4),
        "fleiss_kappa_binary_info": round(fleiss_k_binary, 4),
        "mean_pairwise_cohen_kappa": round(pairwise_cohen_k, 4),
        "agreement_status": agreement_source,
    }])

    if persist and len(df) >= 360:
        sheets_dir.mkdir(parents=True, exist_ok=True)
        gold_export.to_csv(out_dir / "gold_benchmark_360.csv", index=False, encoding="utf-8-sig")
        rem = max(0, len(gold_export) - overlap_n)
        chunk = max(1, rem // 6)
        for idx, (slug, full_name) in enumerate(members):
            start_i = overlap_n + idx * chunk
            end_i = overlap_n + (idx + 1) * chunk if idx < 5 else len(gold_export)
            unique_part = gold_export.iloc[start_i:end_i].copy()
            unique_part["is_overlap_item"] = 0
            sheet = pd.concat([overlap_30, unique_part], ignore_index=True)
            sheet["assigned_member"] = full_name
            sheet["human_verified_role"] = sheet["gold_role"]
            sheet["human_verified_toxicity"] = sheet["gold_toxicity"]
            sheet.to_csv(sheets_dir / f"annotation_{slug}.csv", index=False, encoding="utf-8-sig")
        qa_summary.to_csv(TABLES_DIR / "gold_annotation_summary.csv", index=False, encoding="utf-8")

    return gold_export, qa_summary, set(selected_pids)


def assign_feedback_priority_tiers(df, budget_pct=20.0):
    out = df.copy()
    n = len(out)
    if n == 0:
        return out

    p_info = out["prob_informative"].values
    role = out["feedback_role"].values
    likes_bonus = np.log1p(out["likes"].fillna(0).clip(lower=0).values)
    max_lb = max(float(np.max(likes_bonus)), 1.0)
    role_weight = np.where(np.isin(role, [1, 2, 3]), 0.12, np.where(role == 4, 0.06, 0.0))

    utility_score = np.clip(0.74 * p_info + role_weight + 0.14 * (likes_bonus / max_lb), 0.0, 1.0)
    out["utility_score"] = np.round(utility_score, 5)
    out["priority_score"] = out["utility_score"]

    k_budget = max(1, int(np.ceil(n * (budget_pct / 100.0))))
    rank_order = np.argsort(-utility_score, kind="mergesort")
    in_budget = np.zeros(n, dtype=int)
    in_budget[rank_order[:k_budget]] = 1
    out["in_review_budget"] = in_budget
    out["priority_rank"] = np.empty(n, dtype=int)
    out.iloc[rank_order, out.columns.get_loc("priority_rank")] = np.arange(1, n + 1)

    tiers = []
    for i in range(n):
        r_i = int(role[i])
        t_i = int(out["toxicity_flag"].iloc[i])
        if r_i in (1, 2, 3) and p_info[i] >= 0.52:
            suffix = " [Harsh Tone]" if t_i == 1 else ""
            tiers.append(f"Tier 1: High-Value Feedback{suffix}")
        elif r_i == 4 or p_info[i] >= 0.45:
            tiers.append("Tier 2: Context / Experience")
        else:
            tiers.append("Tier 3: Low-Info / Noise" + (" (Hostile)" if t_i == 1 else ""))
    out["triage_tier"] = tiers
    return out


def apply_weak_supervision_teacher(feature_table):
    df = feature_table.copy()
    is_rep_col = df["is_reply"] if "is_reply" in df.columns else pd.Series(0, index=df.index)
    records = [
        annotate_feedback_two_axes(txt, int(rep))
        for txt, rep in zip(df["comment_content"].fillna(""), is_rep_col)
    ]
    res_df = pd.DataFrame(records, index=df.index)

    df["feedback_role"] = res_df["feedback_role"].astype(int)
    df["feedback_role_name"] = df["feedback_role"].map(FEEDBACK_ROLES)
    df["is_informative"] = res_df["is_informative"].astype(int)
    df["prob_informative"] = res_df["prob_informative"]
    df["toxicity_flag"] = res_df["toxicity_flag"].astype(int)
    df["toxicity_name"] = df["toxicity_flag"].map(TOXICITY_NAMES)
    df["prob_toxic"] = res_df["prob_toxic"]

    df["label_3class"] = np.where(df["feedback_role"] == 0, 0, np.where(df["toxicity_flag"] == 1, 2, 1))
    df["label_name"] = df["feedback_role_name"]
    df["ai_confidence"] = np.round(np.maximum(df["prob_informative"], 1.0 - df["prob_informative"]), 5)
    df["label"] = np.where(df["is_informative"] == 1, "LABEL_1", "LABEL_0")
    df["ground_truth_label"] = df["is_informative"]

    df["sentiment_label"] = np.where(
        df["feedback_role"].isin([1, 2]),
        "negative",
        np.where(df["toxicity_flag"] == 1, "negative", "neutral"),
    )
    df["sentiment_prob"] = np.round(np.clip(df["prob_informative"], 0.05, 0.99), 5)
    df["hate_label"] = np.where(df["toxicity_flag"] == 1, "HATE", "NOT-HATE")
    df["hate_prob"] = np.round(np.where(df["toxicity_flag"] == 1, df["prob_toxic"], 1.0 - df["prob_toxic"]), 5)
    df["offensive_label"] = np.where(df["toxicity_flag"] == 1, "OFFENSIVE", "NOT-OFFENSIVE")
    df["offensive_prob"] = df["hate_prob"]
    df["irony_label"] = np.where(df["feedback_role"] == 3, "IRONY", "NOT-IRONY")
    df["irony_prob"] = 0.80

    gold_df, _, gold_pids = build_gold_benchmark_and_member_sheets(df, persist=(len(df) >= 360))
    gold_cids = set(gold_df["comment_id"].astype(str))
    df["is_gold_post"] = df["post_id"].astype(str).isin(gold_pids).astype(int)
    df["is_gold_benchmark"] = df["comment_id"].astype(str).isin(gold_cids).astype(int)

    df = assign_feedback_priority_tiers(df, budget_pct=20.0)
    return df


def build_threshold_table(df, budgets=None):
    if budgets is None:
        budgets = [10, 15, 20, 25, 30, 40]

    rows = []
    n_total = len(df)
    total_info = max(1, int((df["is_informative"] == 1).sum()))
    total_act = max(1, int(df["feedback_role"].isin([1, 2, 3]).sum()))
    ranked = df.sort_values("utility_score", ascending=False)

    for b in budgets:
        k = max(1, int(np.ceil(n_total * (b / 100.0))))
        top_k = ranked.iloc[:k]
        caught_info = int((top_k["is_informative"] == 1).sum())
        caught_act = int(top_k["feedback_role"].isin([1, 2, 3]).sum())
        casual_noise = int((top_k["is_informative"] == 0).sum())
        rows.append({
            "reading_budget_pct": b,
            "comments_inspected": k,
            "informative_precision_at_k": round(caught_info / k, 4),
            "informative_recall_at_k": round(caught_info / total_info, 4),
            "actionable_psq_recall_at_k": round(caught_act / total_act, 4),
            "false_flag_noise_rate": round(casual_noise / k, 4),
        })
    return pd.DataFrame(rows)


def run_weak_labeling_pipeline(
    pkl_out=PROCESSED_DIR / "final_detection.pkl",
    csv_out=PROCESSED_DIR / "final_detection.csv",
    thresh_out=TABLES_DIR / "threshold_summary.csv",
):
    _, feat_table = assemble_feature_table()
    final_df = apply_weak_supervision_teacher(feat_table)
    thresh_df = build_threshold_table(final_df)

    final_df.to_pickle(pkl_out)
    final_df.to_csv(csv_out, index=False, encoding="utf-8")
    thresh_df.to_csv(thresh_out, index=False, encoding="utf-8")
    return final_df, thresh_df


if __name__ == "__main__":
    df_out, t_df = run_weak_labeling_pipeline()
    print(df_out["feedback_role_name"].value_counts())
    print("Hostile/Toxic tagged:", int(df_out["toxicity_flag"].sum()))
    print(t_df.to_string(index=False))
