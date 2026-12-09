import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / "outputs"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    ANNOTATIONS_DIR,
    BEHAVIOURAL_COLS,
    CONTEXT_COLS,
    FEEDBACK_ROLES,
    FIGURES_DIR,
    LEXICON_COLS,
    LSA_COLS,
    MODELS_DIR,
    N_LSA_DIMS,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)
from src.feature_extractor import LeakageFreeTextSpace

PURE_METADATA_COLS = [
    "is_reply",
    "log_likes",
    "log_thread_replies",
    "num_emojis",
    "num_text_emojis",
    "num_caps_words",
    "contains_media",
    "contains_link",
    "num_tagged_people",
    "used_slang",
]


def evaluate_ranking_at_budgets(y_info, y_role, scores, budgets=(10, 15, 20, 30)):
    n = len(y_info)
    tot_info = max(1, int(y_info.sum()))
    is_psq = np.isin(y_role, [1, 2, 3]).astype(int)
    tot_psq = max(1, int(is_psq.sum()))

    order = np.argsort(-scores, kind="mergesort")
    rows = []
    for b in budgets:
        k = max(1, int(np.ceil(n * (b / 100.0))))
        top_idx = order[:k]
        got_info = int(y_info[top_idx].sum())
        got_psq = int(is_psq[top_idx].sum())
        noise_cnt = int((y_info[top_idx] == 0).sum())
        rec_info = got_info / tot_info
        prec_info = got_info / k
        rec_psq = got_psq / tot_psq
        false_flag = noise_cnt / k
        rows.append({
            "Budget_Pct": b,
            "Reviewed_K": k,
            "Info_Recall_at_K": round(float(rec_info), 4),
            "Info_Recall_Std": 0.0,
            "Info_Precision_at_K": round(float(prec_info), 4),
            "Actionable_PSQ_Recall_at_K": round(float(rec_psq), 4),
            "Lift_vs_Expected_Random": round(float(rec_info / (b / 100.0)), 2),
            "False_Flag_Noise_Rate": round(float(false_flag), 4),
        })
    return rows


def evaluate_monte_carlo_random_baseline(y_info, y_role, budgets=(10, 15, 20, 30), n_seeds=200):
    all_runs = {b: [] for b in budgets}
    for s in range(n_seeds):
        rng = np.random.default_rng(RANDOM_STATE + s)
        rand_scores = rng.random(len(y_info))
        res = evaluate_ranking_at_budgets(y_info, y_role, rand_scores, budgets=budgets)
        for r in res:
            all_runs[r["Budget_Pct"]].append(r)

    summary_rows = []
    for b in budgets:
        runs = all_runs[b]
        mean_rec = float(np.mean([x["Info_Recall_at_K"] for x in runs]))
        std_rec = float(np.std([x["Info_Recall_at_K"] for x in runs]))
        mean_prec = float(np.mean([x["Info_Precision_at_K"] for x in runs]))
        mean_psq = float(np.mean([x["Actionable_PSQ_Recall_at_K"] for x in runs]))
        mean_ff = float(np.mean([x["False_Flag_Noise_Rate"] for x in runs]))
        summary_rows.append({
            "Budget_Pct": b,
            "Reviewed_K": runs[0]["Reviewed_K"],
            "Info_Recall_at_K": round(mean_rec, 4),
            "Info_Recall_Std": round(std_rec, 4),
            "Info_Precision_at_K": round(mean_prec, 4),
            "Actionable_PSQ_Recall_at_K": round(mean_psq, 4),
            "Lift_vs_Expected_Random": round(mean_rec / (b / 100.0), 2),
            "False_Flag_Noise_Rate": round(mean_ff, 4),
        })
    return summary_rows


def run_ablation_and_practical_eval(df):
    gold_csv = ANNOTATIONS_DIR / "gold_benchmark_360.csv"
    if gold_csv.exists():
        gold_tbl = pd.read_csv(gold_csv)
        gold_pids = set(gold_tbl["post_id"].astype(str))
        gold_role_map = dict(zip(gold_tbl["comment_id"].astype(str), gold_tbl["gold_role"].astype(int)))
        gold_tox_map = dict(zip(gold_tbl["comment_id"].astype(str), gold_tbl["gold_toxicity"].astype(int)))
    else:
        gold_pids = set(df.loc[df["is_gold_post"] == 1, "post_id"].astype(str))
        gold_role_map = {}
        gold_tox_map = {}

    train_df = df[~df["post_id"].astype(str).isin(gold_pids)].copy().reset_index(drop=True)
    test_df = df[df["comment_id"].astype(str).isin(gold_role_map.keys())].copy().reset_index(drop=True)
    if len(test_df) < 50:
        test_df = df[df["post_id"].astype(str).isin(gold_pids)].copy().reset_index(drop=True)

    if gold_role_map:
        test_df["eval_role"] = test_df["comment_id"].astype(str).map(gold_role_map).fillna(test_df["feedback_role"]).astype(int)
        test_df["eval_tox"] = test_df["comment_id"].astype(str).map(gold_tox_map).fillna(test_df["toxicity_flag"]).astype(int)
    else:
        test_df["eval_role"] = test_df["feedback_role"].astype(int)
        test_df["eval_tox"] = test_df["toxicity_flag"].astype(int)
    test_df["eval_info"] = (test_df["eval_role"] > 0).astype(int)

    text_space = LeakageFreeTextSpace(n_components=N_LSA_DIMS, max_features=2200, random_state=RANDOM_STATE)
    X_lsa_tr = pd.DataFrame(text_space.fit_transform(train_df["cleaned_content"]), columns=LSA_COLS)
    X_lsa_te = pd.DataFrame(text_space.transform(test_df["cleaned_content"]), columns=LSA_COLS)

    for col in LSA_COLS:
        train_df[col] = X_lsa_tr[col].values
        test_df[col] = X_lsa_te[col].values

    stage_defs = [
        ("S1: Metadata & Interaction Only", PURE_METADATA_COLS),
        ("S2: Pure Bag-of-Words TF-IDF/LSA (No Lexicons)", PURE_METADATA_COLS + LSA_COLS),
        ("S3: Full VietPulse Discourse + Semantic Space", BEHAVIOURAL_COLS + CONTEXT_COLS + LSA_COLS + LEXICON_COLS + ["RBI"]),
    ]

    models_factory = {
        "Logistic Regression": lambda: LogisticRegression(
            C=0.6, max_iter=1200, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=220, max_depth=11, min_samples_leaf=3, class_weight="balanced_subsample", random_state=RANDOM_STATE
        ),
        "Gradient Boosting": lambda: HistGradientBoostingClassifier(
            max_iter=130, max_depth=5, learning_rate=0.06, random_state=RANDOM_STATE
        ),
    }

    y_tr_bin = train_df["is_informative"].values.astype(int)
    y_te_bin = test_df["eval_info"].values.astype(int)
    y_te_role = test_df["eval_role"].values.astype(int)
    sw_bin = compute_sample_weight(class_weight="balanced", y=y_tr_bin)

    ablation_rows = []
    budget_rows = []

    for r in evaluate_monte_carlo_random_baseline(y_te_bin, y_te_role, n_seeds=200):
        budget_rows.append({"Method": "Random Baseline (200-Seed Mean)", **r})

    likes_scores = test_df["likes"].fillna(0).values.astype(float) + 1e-4 * np.arange(len(test_df))[::-1]
    for r in evaluate_ranking_at_budgets(y_te_bin, y_te_role, likes_scores):
        budget_rows.append({"Method": "Most-Liked First (Sort by Likes)", **r})

    best_info_clf = None
    best_info_scaler = None
    best_model_name = ""
    best_pr_auc = -1.0
    best_rf_for_imp = None
    full_feat_cols = stage_defs[-1][1]

    for stage_name, feat_cols in stage_defs:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(train_df[feat_cols].values.astype(float))
        X_te_s = scaler.transform(test_df[feat_cols].values.astype(float))

        for model_name, builder in models_factory.items():
            clf = builder()
            if model_name == "Gradient Boosting":
                clf.fit(X_tr_s, y_tr_bin, sample_weight=sw_bin)
            else:
                clf.fit(X_tr_s, y_tr_bin)

            preds = clf.predict(X_te_s)
            probs_info = clf.predict_proba(X_te_s)[:, 1]

            act_clf = LogisticRegression(C=0.6, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
            y_tr_psq = train_df["feedback_role"].isin([1, 2, 3]).astype(int).values
            act_clf.fit(X_tr_s, y_tr_psq)
            probs_psq = act_clf.predict_proba(X_te_s)[:, 1]
            rank_utility = 0.55 * probs_info + 0.45 * probs_psq

            acc = float(accuracy_score(y_te_bin, preds))
            macro_f1 = float(f1_score(y_te_bin, preds, average="macro"))
            pr_auc = float(average_precision_score(y_te_bin, probs_info))
            roc_auc = float(roc_auc_score(y_te_bin, probs_info))

            b_res = evaluate_ranking_at_budgets(y_te_bin, y_te_role, rank_utility, budgets=(15, 20))
            ablation_rows.append({
                "Stage": stage_name,
                "Model": model_name,
                "Train_Posts": int(train_df["post_id"].nunique()),
                "Gold_Test_Posts": int(test_df["post_id"].nunique()),
                "Gold_Test_Rows": int(len(test_df)),
                "Accuracy": round(acc, 4),
                "Macro_F1": round(macro_f1, 4),
                "PR_AUC": round(pr_auc, 4),
                "ROC_AUC": round(roc_auc, 4),
                "Info_Precision_at_20pct": b_res[1]["Info_Precision_at_K"],
                "Actionable_Recall_at_20pct": b_res[1]["Actionable_PSQ_Recall_at_K"],
            })

            if stage_name == stage_defs[1][0] and model_name == "Logistic Regression":
                for br in evaluate_ranking_at_budgets(y_te_bin, y_te_role, rank_utility):
                    budget_rows.append({"Method": "Pure TF-IDF LogReg (No Lexicons)", **br})

            if stage_name == stage_defs[-1][0]:
                for br in evaluate_ranking_at_budgets(y_te_bin, y_te_role, rank_utility):
                    budget_rows.append({"Method": f"VietPulse ({model_name})", **br})

                if model_name == "Random Forest":
                    best_rf_for_imp = clf

                if pr_auc > best_pr_auc:
                    best_pr_auc = pr_auc
                    best_model_name = f"VietPulse ({model_name})"
                    best_info_clf = clf
                    best_info_scaler = scaler

    X_tr_full = best_info_scaler.transform(train_df[full_feat_cols].values.astype(float))
    X_te_full = best_info_scaler.transform(test_df[full_feat_cols].values.astype(float))

    role_clf = RandomForestClassifier(
        n_estimators=220, max_depth=12, min_samples_leaf=2, class_weight="balanced_subsample", random_state=RANDOM_STATE
    )
    role_clf.fit(X_tr_full, train_df["feedback_role"].values.astype(int))
    role_preds = role_clf.predict(X_te_full)

    tox_clf = LogisticRegression(C=0.7, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    tox_clf.fit(X_tr_full, train_df["toxicity_flag"].values.astype(int))

    present_roles = sorted(np.unique(np.concatenate([y_te_role, role_preds])))
    report_str = classification_report(
        y_te_role,
        role_preds,
        labels=present_roles,
        target_names=[FEEDBACK_ROLES[r] for r in present_roles],
        zero_division=0,
    )

    best_bundle = {
        "model_name": best_model_name,
        "info_clf": best_info_clf,
        "role_clf": role_clf,
        "tox_clf": tox_clf,
        "scaler": best_info_scaler,
        "text_space": text_space,
        "feature_cols": full_feat_cols,
        "test_report": report_str,
    }

    ablation_df = pd.DataFrame(ablation_rows)
    budget_df = pd.DataFrame(budget_rows)

    ablation_df.to_csv(TABLES_DIR / "ablation_benchmark.csv", index=False, encoding="utf-8")
    budget_df.to_csv(TABLES_DIR / "practical_budget_eval.csv", index=False, encoding="utf-8")
    joblib.dump(best_bundle, MODELS_DIR / "vietmod_pulse_bundle.joblib")
    return ablation_df, budget_df, best_bundle, best_rf_for_imp, full_feat_cols


def plot_practical_evaluation(budget_df, rf_model, feature_names):
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 4.8))

    styles = [
        ("Random Baseline (200-Seed Mean)", "#8C8C8C", "--", "x"),
        ("Most-Liked First (Sort by Likes)", "#E07A5F", "-.", "d"),
        ("Pure TF-IDF LogReg (No Lexicons)", "#4C72B0", ":", "o"),
        ("VietPulse (Random Forest)", "#2D8A61", "-", "s"),
        ("VietPulse (Gradient Boosting)", "#1E5F8C", "-", "^"),
    ]
    for method, color, ls, mk in styles:
        sub = budget_df[budget_df["Method"] == method]
        if len(sub) == 0:
            continue
        axes[0].plot(
            sub["Budget_Pct"],
            sub["Actionable_PSQ_Recall_at_K"] * 100.0,
            linestyle=ls,
            marker=mk,
            linewidth=2.1,
            color=color,
            label=method,
        )
    axes[0].set_xlabel("Analyst Reading Budget K (%)")
    axes[0].set_ylabel("Problems + Suggestions + Questions Found (%)")
    axes[0].set_title("Actionable Discovery Recall@K (Gold Benchmark Posts)")
    axes[0].legend(fontsize=7.5, loc="lower right")

    b20 = budget_df[budget_df["Budget_Pct"] == 20].copy()
    keep_m = [m for m, _, _, _ in styles if m in b20["Method"].values]
    b20 = b20.set_index("Method").loc[keep_m].reset_index()
    short_m = ["Random\n(200 seeds)", "Most-Liked\nOnly", "Pure TF-IDF\n(No Lex)", "VietPulse\n(RF)", "VietPulse\n(GB)"]
    bar_c = [c for m, c, _, _ in styles if m in keep_m]
    axes[1].bar(range(len(b20)), b20["False_Flag_Noise_Rate"] * 100.0, color=bar_c, edgecolor="black", width=0.55)
    axes[1].set_xticks(range(len(b20)))
    axes[1].set_xticklabels(short_m[: len(b20)], fontsize=8)
    axes[1].set_ylabel("Casual Chatter in Top-20% Queue (%)")
    axes[1].set_title("False-Flag Noise Rate @ 20% Budget (Lower = Cleaner)")

    if rf_model is not None and hasattr(rf_model, "feature_importances_"):
        importances = pd.Series(rf_model.feature_importances_, index=feature_names)
        top12 = importances.sort_values(ascending=True).tail(12)
        top12_df = top12.sort_values(ascending=False).reset_index()
        top12_df.columns = ["feature", "importance"]
        top12_df.to_csv(TABLES_DIR / "top15_feature_importance.csv", index=False)
        axes[2].barh(top12.index, top12.values, color="#2B5C8F", edgecolor="black")
        axes[2].set_xlabel("Gini Importance")
        axes[2].set_title("Top 12 Features for Informative Feedback")
    else:
        top12_df = pd.DataFrame()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_modeling_ablation_and_importance.png")
    plt.close(fig)
    return top12_df


def run_modeling_pipeline(pkl_path=PROCESSED_DIR / "final_detection.pkl"):
    df = pd.read_pickle(pkl_path)
    ablation_df, budget_df, best_bundle, rf_model, feat_names = run_ablation_and_practical_eval(df)
    top_imp_df = plot_practical_evaluation(budget_df, rf_model, feat_names)
    return ablation_df, budget_df, top_imp_df, best_bundle["test_report"]


if __name__ == "__main__":
    abl_df, bud_df, _, report = run_modeling_pipeline()
    print(abl_df.to_string(index=False))
    print("\n--- DISCOVERY WORKFLOW BENCHMARK (DISJOINT GOLD POSTS) ---")
    print(bud_df[bud_df["Budget_Pct"].isin([15, 20, 30])].to_string(index=False))
    print("\n--- 5-ROLE REPORT ON HELD-OUT GOLD POSTS ---")
    print(report)
