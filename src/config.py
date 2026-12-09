from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_JSON_DIR = DATA_DIR / "raw_json"
PROCESSED_DIR = DATA_DIR / "processed"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"

for d in [RAW_JSON_DIR, PROCESSED_DIR, ANNOTATIONS_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEEDBACK_ROLES = {
    0: "Non-informative / Casual",
    1: "Problem / Pain-Point Report",
    2: "Actionable Suggestion",
    3: "Question / Info Need",
    4: "Experience / Argument",
}

TOXICITY_NAMES = {
    0: "Civil",
    1: "Hostile / Toxic",
}

CLASS_NAMES = FEEDBACK_ROLES

TOPIC_DISPLAY_NAMES = {
    "showbiz_drama": "Entertainment & Cultural Debate",
    "football_vleague": "Sports & Football Governance",
    "tech_ai_jobs": "Tech, AI & IT Workforce",
    "traffic_policy": "Urban Traffic & Auto Policy",
    "education_exam": "Education & Exam Reform",
    "food_review": "Consumer & Lifestyle Reviews",
    "cinema_viet": "Law, Public Order & Media",
    "esports_gaming": "Current Affairs & Digital Youth",
    "workplace_genz": "Public Opinion & Workplace",
    "crypto_finance": "Finance, Housing & Anti-Fraud",
    "youtube_live": "Live Crawled Discussion",
}

STRUCTURAL_COLS = [
    "commenter_id",
    "anon_user_id",
    "comment_id",
    "parent_id",
    "post_id",
    "platform",
    "topic",
    "likes",
    "is_reply",
    "thread_reply_count",
    "comment_content",
    "cleaned_content",
]

BEHAVIOURAL_COLS = [
    "num_emojis",
    "num_text_emojis",
    "num_caps_words",
    "num_unicode_chars",
    "contains_media",
    "contains_link",
    "num_tagged_people",
    "used_slang",
    "num_exclamations",
    "word_count",
    "has_second_person_target",
    "has_question_mark",
]

CONTEXT_COLS = [
    "is_reply",
    "log_likes",
    "log_thread_replies",
]

LEXICON_COLS = [
    "lex_aggression",
    "lex_profanity",
    "lex_insult",
    "lex_politeness",
    "lex_constructive",
    "lex_sarcasm",
    "lex_politics_social",
    "lex_emotional_intensity",
]

AFFECT_PROB_COLS = [
    "sentiment_prob",
    "irony_prob",
    "hate_prob",
    "offensive_prob",
]

AFFECT_LABEL_COLS = [
    "sentiment_label",
    "irony_label",
    "hate_label",
    "offensive_label",
]

LABEL_COLS = [
    "is_informative",
    "feedback_role",
    "feedback_role_name",
    "toxicity_flag",
    "toxicity_name",
    "label",
    "ai_confidence",
    "ground_truth_label",
]

N_LSA_DIMS = 30
LSA_COLS = [f"lsa_dim_{i}" for i in range(N_LSA_DIMS)]
