import io
import pandas as pd
import streamlit as st

from src.app_service import (
    analyze_scope_bundle,
    analyze_single_comment,
    crawl_and_analyze_youtube_live,
    load_system_state,
    score_comments_dataframe,
)
from src.config import FEEDBACK_ROLES, FIGURES_DIR, TOPIC_DISPLAY_NAMES

st.set_page_config(
    page_title="VietPulse | Mining Actionable Public Feedback",
    page_icon="📡",
    layout="wide",
)


@st.cache_resource
def get_cached_state():
    return load_system_state()


state = get_cached_state()
df_all = state["df"]
posts_df = state["posts"]
post_rank_df = state["post_rank"]
topic_pulse_df = state["topic_pulse"]
ablation_df = state["ablation"]
budget_eval_df = state["budget_eval"]
gold_qa_df = state["gold_qa"]
cluster_diag_df = state["cluster_diag"]
bundle = state["bundle"]

st.title("📡 VietPulse: Mining Actionable Public Feedback from Vietnamese Online Media")
st.caption(
    "Group 10 (IT4142E) — Extract, structure, and cluster reader Problem Reports, Suggestions, and Unanswered Questions "
    "from multi-article public discussions, with orthogonal tone/toxicity filtering."
)

with st.sidebar:
    st.header("⚙️ Feedback Mining Controls")
    source_mode = st.radio(
        "Select Discussion Scope",
        [
            "Multi-Article Domain (VnExpress + YouTube)",
            "Single Article / Video Thread",
            "Live URL Miner (VnExpress / YouTube / Reddit)",
            "Upload Custom Comments CSV",
        ],
    )
    budget_pct = st.slider("Analyst Reading Budget K (%)", min_value=10, max_value=40, value=20, step=5)
    keep_hostile = st.checkbox("Preserve harsh/angry comments if informative", value=True)
    st.divider()
    st.markdown(f"**Primary Classifier:** `{bundle['model_name']}`")
    st.markdown(f"**Corpus:** `{len(df_all):,}` public comments across `{len(posts_df)}` posts")

active_res = None

if source_mode == "Multi-Article Domain (VnExpress + YouTube)":
    topic_keys = [k for k in TOPIC_DISPLAY_NAMES.keys() if k != "youtube_live"] + ["ALL_TOPICS"]
    chosen_topic = st.sidebar.selectbox(
        "Choose Domain",
        topic_keys,
        format_func=lambda k: f"All 10 Sampled Domains ({len(df_all):,} cmts)" if k == "ALL_TOPICS" else TOPIC_DISPLAY_NAMES.get(k, k),
    )
    if chosen_topic == "ALL_TOPICS":
        sub_df = df_all.copy()
        title_str = "All 10 Sampled Vietnamese Domains"
    else:
        sub_df = df_all[df_all["topic"] == chosen_topic].copy()
        title_str = TOPIC_DISPLAY_NAMES.get(chosen_topic, chosen_topic)
    active_res = analyze_scope_bundle(sub_df, scope_title=title_str, budget_pct=budget_pct, include_hostile_info=keep_hostile)

elif source_mode == "Single Article / Video Thread":
    top_posts = post_rank_df[post_rank_df["total_comments"] >= 15].copy()
    post_choices = top_posts["post_id"].tolist()
    label_map = {
        r.post_id: f"[{r.risk_level} | {r.total_comments} cmts] {str(r.post_content)[:68]}"
        for r in top_posts.itertuples()
    }
    chosen_pid = st.sidebar.selectbox("Select Thread", post_choices, format_func=lambda p: label_map.get(p, p))
    sub_df = df_all[df_all["post_id"] == chosen_pid].copy()
    p_title = str(top_posts.loc[top_posts["post_id"] == chosen_pid, "post_content"].iloc[0])[:110]
    active_res = analyze_scope_bundle(sub_df, scope_title=p_title, budget_pct=budget_pct, include_hostile_info=keep_hostile)

elif source_mode == "Live URL Miner (VnExpress / YouTube / Reddit)":
    yt_url = st.sidebar.text_input("Paste VnExpress (.html) / YouTube URL", value="https://www.youtube.com/watch?v=cWcPlbQ6G9U")
    max_cmts = st.sidebar.slider("Max Comments to Fetch", 50, 300, 180, 25)
    if st.sidebar.button("🚀 Crawl & Mine Public Feedback", type="primary"):
        with st.spinner("Crawling public comments and extracting structured issues..."):
            try:
                st.session_state["live_vp_res"] = crawl_and_analyze_youtube_live(
                    yt_url, bundle=bundle, max_comments=max_cmts, budget_pct=budget_pct, include_hostile_info=keep_hostile
                )
            except Exception as exc:
                st.error(f"Live crawl error: {exc}")
    active_res = st.session_state.get("live_vp_res")
    if active_res is None:
        sub_df = df_all[df_all["topic"] == "traffic_policy"].copy()
        active_res = analyze_scope_bundle(sub_df, scope_title="Urban Traffic & Auto Policy", budget_pct=budget_pct, include_hostile_info=keep_hostile)

else:
    up_file = st.sidebar.file_uploader("Upload CSV (requires `comment_content`)", type=["csv"])
    if up_file is not None:
        raw_up = pd.read_csv(up_file)
        if "comment_content" not in raw_up.columns:
            st.error("CSV must include a `comment_content` column.")
        else:
            for col, default in [
                ("commenter_id", "usr_csv"),
                ("anon_user_id", "usr_csv"),
                ("comment_id", [f"csv_{i}" for i in range(len(raw_up))]),
                ("parent_id", None),
                ("post_id", "uploaded_batch"),
                ("platform", "CSV Upload"),
                ("topic", "youtube_live"),
                ("likes", 0),
            ]:
                if col not in raw_up.columns:
                    raw_up[col] = default
            scored_up = score_comments_dataframe(raw_up, bundle=bundle, budget_pct=budget_pct)
            active_res = analyze_scope_bundle(scored_up, scope_title=up_file.name, budget_pct=budget_pct, include_hostile_info=keep_hostile)
    if active_res is None:
        active_res = analyze_scope_bundle(df_all.head(300), scope_title="Sample Batch (300 comments)", budget_pct=budget_pct, include_hostile_info=keep_hostile)

kpis = active_res["kpis"]
triaged_df = active_res["triaged_df"]
themes = active_res["themes"]
brief_md = active_res["brief_md"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Comments / Sources", f"{kpis['total_comments']:,}", f"Across {kpis['total_posts']} articles/videos")
c2.metric("Informative Feedback", f"{kpis['informative_count']:,}", f"{kpis['informative_pct']}% substantive yield")
c3.metric("🔴 Problem Reports", f"{kpis['problem_count']:,}", f"{kpis['casual_pct']}% casual chatter filtered")
c4.metric("🟢 Suggestions & 🟡 Qs", f"{kpis['suggestion_count'] + kpis['question_count']:,}", f"{kpis['suggestion_count']} suggestions · {kpis['question_count']} questions")
c5.metric("Discovered Issues (k*)", f"{kpis['discovered_k']}", f"Silhouette = {kpis['theme_silhouette']}")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 1. Discovered Issue Clusters",
    "💡 2. Problems, Suggestions & Questions",
    "🧪 3. Live 2-Axis Comment Inspector",
    "📊 4. Evaluation, Methodology & Scope",
])

with tab1:
    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.subheader(f"Adaptively Discovered Issues (k* = {kpis['discovered_k']}) — {kpis['scope_title']}")
        st.info(
            "**Method:** Non-informative chatter is filtered out first; optimal cluster count `k*` is selected automatically via "
            "TF-IDF Silhouette maximization; quotes are ranked by **Information Utility** (centroid relevance + informativeness + log-likes)."
        )
        for th in themes:
            with st.expander(
                f"Issue #{th['theme_id']}: {th['theme_title']} ({th['comment_count']} cmts / {th['post_count']} posts | "
                f"🔴 {th['problem_count']} problems · 🟢 {th['suggestion_count']} suggestions · 🟡 {th['question_count']} questions)",
                expanded=(th["theme_id"] <= 3),
            ):
                st.markdown(f"**Key Terms:** `{', '.join(th['keywords'])}`")
                for q in th["top_quotes"]:
                    st.markdown(f"- **[{q['role_name']} | Utility={q['utility_score']} | 👍 {q['likes']}]** {q['text']}")
    with col_r:
        st.subheader("📄 Structured Synthesis Report")
        st.download_button(
            "📥 Download Report (.md)",
            data=brief_md.encode("utf-8"),
            file_name="vietpulse_feedback_report.md",
            mime="text/markdown",
        )
        st.code(brief_md, language="markdown")

    st.divider()
    st.subheader("🌐 Cross-Domain Feedback Composition (10 Sampled Domains)")
    st.dataframe(topic_pulse_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Structured Actionable Feedback Repository")
    f1, f2, f3 = st.columns([2, 1, 1])
    selected_roles = f1.multiselect(
        "Filter by Feedback Category",
        options=[1, 2, 3, 4, 0],
        default=[1, 2, 3],
        format_func=lambda r: FEEDBACK_ROLES[r],
    )
    tone_opt = f2.selectbox("Auxiliary Tone Filter", ["All Tones", "Civil Only", "Harsh / Hostile Only"])
    kw_query = f3.text_input("Keyword Search", value="")

    view_df = triaged_df[triaged_df["feedback_role"].isin(selected_roles)].copy()
    if tone_opt == "Civil Only":
        view_df = view_df[view_df["toxicity_flag"] == 0]
    elif tone_opt == "Harsh / Hostile Only":
        view_df = view_df[view_df["toxicity_flag"] == 1]
    if kw_query.strip():
        view_df = view_df[view_df["comment_content"].str.contains(kw_query.strip(), case=False, na=False)]

    show_cols = [
        "priority_rank", "feedback_role_name", "utility_score", "toxicity_name",
        "likes", "post_id", "comment_content", "explanation_tags",
    ]
    st.dataframe(view_df[show_cols].head(300), use_container_width=True, hide_index=True)

    csv_buf = io.StringIO()
    view_df[show_cols].to_csv(csv_buf, index=False, encoding="utf-8-sig")
    st.download_button(
        "📥 Export Structured Feedback (CSV)",
        data=csv_buf.getvalue().encode("utf-8-sig"),
        file_name="vietpulse_structured_feedback.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("🧪 Live 2-Axis Comment Inspector (Informativeness + Auxiliary Tone)")
    presets = {
        "1. Actionable Policy Suggestion (Civil + High Utility)": "Tôi đề xuất cá nhân khi tham gia đấu giá phải đặt cọc 20% giá khởi điểm, trúng mà bỏ cọc thì cấm tham gia 5 năm.",
        "2. Harsh/Angry Comment That STILL Reports a Real Problem (Preserved!)": "Đoạn đường này mưa tí là ngập vcl, cống thoát nước tắc cả tháng gây tai nạn liên tục mà chưa thấy đơn vị nào xử lý!",
        "3. Unanswered Reader Question / Info Need": "Truyền động bằng dây đai thì êm rồi, nhưng sao nhà sản xuất không thiết kế hộp kín chống bụi và ngập nước ở VN nhỉ?",
        "4. Polite Casual Praise (Civil, but Non-informative -> Filtered)": "Cảm ơn báo đã chia sẻ bài viết rất hay, chúc mọi người cuối tuần vui vẻ nhé ạ!",
        "5. Pure Personal Attack Without Topic Info (Hostile + Non-informative)": "@manhpham6354 mày ngáo à, fan hề bớt xàm đi!!!",
    }
    p_key = st.selectbox("Select Test Case (or type custom Vietnamese comment)", list(presets.keys()))
    u_txt = st.text_area("Reader Comment", value=presets[p_key], height=90)
    is_rep = st.checkbox("Nested @reply context", value=("@" in u_txt))

    res_s = analyze_single_comment(u_txt, is_reply=int(is_rep), likes=5, bundle=bundle)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Axis 1: Feedback Role", res_s["feedback_role_name"])
    m2.metric("Informativeness P(Info)", f"{res_s['prob_informative']:.1%}")
    m3.metric("Information Utility", f"{res_s['utility_score']*100:.0f}/100")
    m4.metric("Axis 2: Auxiliary Tone", res_s["toxicity_name"])

    st.markdown(f"**Extracted Signals:** `{res_s['explanation_tags']}`")
    st.markdown(f"**Normalized Text:** `{res_s['cleaned_text']}`")
    if res_s["decoded_pairs"]:
        st.table(pd.DataFrame(res_s["decoded_pairs"]))

with tab4:
    st.subheader("📊 Rigorous Discovery Evaluation, Non-Circular Ablation & Limitations")
    st.warning(
        "**Scope & Representativeness Disclaimer:** Results summarize reader feedback within collected public comments on sampled "
        "VnExpress articles and YouTube videos. Online commenters are self-selected and subject to platform visibility/moderation policies; "
        "findings do not represent a census of the general Vietnamese population."
    )
    st.markdown("### 1. Discovery Workflow Comparison on Disjoint Held-Out Gold Posts (`200-Seed Monte Carlo Random`)")
    st.dataframe(budget_eval_df[budget_eval_df["Budget_Pct"].isin([15, 20, 30])], use_container_width=True, hide_index=True)

    st.markdown("### 2. Non-Circular Feature Ablation (Stage S2 = Pure Bag-of-Words TF-IDF/LSA Without Lexicons)")
    st.dataframe(ablation_df, use_container_width=True, hide_index=True)

    c_qa, c_cl = st.columns(2)
    with c_qa:
        st.markdown("### 3. 6-Rater Gold Annotation Agreement (Fleiss' Kappa)")
        st.dataframe(gold_qa_df, use_container_width=True, hide_index=True)
    with c_cl:
        st.markdown("### 4. Filtered vs. Raw Clustering Coherence")
        st.dataframe(cluster_diag_df, use_container_width=True, hide_index=True)

    fig6_path = FIGURES_DIR / "fig6_modeling_ablation_and_importance.png"
    if fig6_path.exists():
        st.image(str(fig6_path), use_container_width=True)
