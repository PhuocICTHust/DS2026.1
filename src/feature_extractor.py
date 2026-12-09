import re
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    BEHAVIOURAL_COLS,
    CONTEXT_COLS,
    LEXICON_COLS,
    LSA_COLS,
    N_LSA_DIMS,
    PROCESSED_DIR,
    RANDOM_STATE,
)

PSYCH_LEXICONS = {
    "lex_aggression": [
        "cút", "câm", "biến đi", "xéo", "đập", "tẩn", "vả", "cắn",
        "xé xác", "hủy diệt", "ném đá", "chửi", "phang", "bắn bỏ",
        "đánh chết", "xử đẹp", "láo toét", "mất nết", "ngông nghênh", "bất hảo",
    ],
    "lex_profanity": [
        "chửi_tục_mạnh", "chửi_tục", "chửi_tục_phủ_định", "xúc_phạm_trí_tuệ",
        "cặn bã", "rác rưởi", "súc vật", "chó đàn", "phế vật", "khốn nạn",
        "vô liêm sỉ", "mặt dày", "bẩn tính", "tởm lợm", "đồ chó", "mẹ mày",
    ],
    "lex_insult": [
        "ngu", "ngốc", "dốt", "mất não", "não ngắn", "ngáo", "vô học",
        "hạ đẳng", "mất dạy", "đạo đức giả", "rẻ tiền", "hãm", "ích kỷ",
        "hẹp hòi", "kém hiểu biết", "ăn hại", "trẻ_trâu", "trẻ trâu",
        "ảo tưởng", "dân trí còn thấp", "dân trí thấp", "bán độ", "bịp",
        "lố bịch", "vô dụng", "thất học", "khóc thuê", "bưng bô",
        "ngớ ngẩn", "vớ vẩn", "tào lao", "nhảm nhí", "xàm", "thiển cận",
        "phiến diện", "vô ý thức", "vô cảm", "khệnh khạng", "ngáo giá",
    ],
    "lex_politeness": [
        "cảm ơn", "xin phép", "dạ", "vâng", "chúc mừng", "chúc", "mong",
        "lịch sự", "văn minh", "tôn trọng", "ngưỡng mộ", "nhẹ nhàng",
        "chân thành", "chia sẻ", "cảm thông", "bình an", "tuyệt vời",
    ],
    "lex_constructive": [
        "hợp lý", "chưa hợp lý", "khách quan", "đa chiều", "bình tĩnh",
        "lắng nghe", "giải pháp", "đề xuất", "kiến nghị", "góp ý",
        "cải thiện", "cần phân định", "cần xem xét", "bất cập", "hạn chế",
        "nên thiết kế", "quy định", "chính sách", "kinh nghiệm", "theo quan điểm",
        "theo tôi", "tuy nhiên", "vấn đề là", "đồng thời", "phát triển",
    ],
    "lex_sarcasm": [
        "thông minh nhất vũ trụ", "thiên tài", "bái phục", "tự hào khoe",
        "ngụy biện", "văn vở", "câu view", "câu tương tác", "đi vào lòng đất",
        "hiểu gì đâu", "biết gì mà nói", "chưa xem bóng sao biết", "làm giàu cho thần tượng",
        "hồi quang phản chiếu", "khập khiễng", "ông tướng", "mẹ thiên hạ",
        "fan hề", "chúa hề", "trò hề", "anti cay", "cay thế", "cay cú",
        "xưng thánh", "tỏ ra nguy hiểm", "tự nhục", "sính ngoại", "ở đó mà",
        "ông già bạn", "chịu trách nhiệm à",
    ],
    "lex_politics_social": [
        "cộng đồng", "xã hội", "quy định", "xử phạt", "giáo dục", "pháp luật",
        "nhà nước", "ngân hàng", "bất động sản", "giao thông", "người dân",
        "thị trường", "dư luận", "cơ quan", "an toàn", "môi trường",
    ],
    "lex_emotional_intensity": [
        "quá", "rất", "cực kỳ", "cực", "thật sự", "hoàn toàn", "nhất",
        "kinh khủng", "đau lòng", "bức xúc", "phẫn nộ", "hoang mang", "quá_mức",
    ],
}


def find_lexicon_matches(cleaned_text):
    t = f" {str(cleaned_text or '').lower()} "
    matched = {}
    for col_name, phrases in PSYCH_LEXICONS.items():
        hits = []
        for p in phrases:
            if re.search(rf"\b{re.escape(p)}\b", t):
                hits.append(p)
        if hits:
            matched[col_name] = hits
    return matched


def compute_lexicon_row(cleaned_text):
    t = str(cleaned_text or "").lower()
    words = t.split()
    denom = max(len(words), 3)
    matched = find_lexicon_matches(t)
    row_scores = {}
    for col_name in LEXICON_COLS:
        hits = len(matched.get(col_name, []))
        row_scores[col_name] = round(hits / denom * 6.0, 4)
    return row_scores


def extract_lexicon_features(comments_df, out_path=PROCESSED_DIR / "lexicon_features.csv"):
    texts = comments_df["cleaned_content"].fillna("").astype(str).tolist()
    rows = [compute_lexicon_row(t) for t in texts]
    lex_df = pd.DataFrame(rows, columns=LEXICON_COLS, index=comments_df.index)
    if out_path is not None:
        lex_df.to_csv(out_path, index=False, encoding="utf-8")
    return lex_df


def compute_exploratory_rbi(df):
    def col_or_zero(c):
        return df[c].values if c in df.columns else np.zeros(len(df))

    agg = col_or_zero("lex_aggression")
    prof = col_or_zero("lex_profanity")
    ins = col_or_zero("lex_insult")
    sarc = col_or_zero("lex_sarcasm")
    caps = np.log1p(np.clip(col_or_zero("num_caps_words"), 0, None))
    excl = np.log1p(np.clip(col_or_zero("num_exclamations"), 0, None))
    sec = col_or_zero("has_second_person_target")
    raw_rbi = (0.9 * prof + 0.85 * ins + 0.75 * agg + 0.70 * sarc) * (1.0 + 0.25 * caps + 0.22 * excl + 0.35 * sec)
    return np.round(np.clip(raw_rbi, 0.0, 3.0), 5)


class LeakageFreeTextSpace:
    def __init__(self, n_components=N_LSA_DIMS, max_features=1800, random_state=RANDOM_STATE):
        self.n_components = n_components
        self.max_features = max_features
        self.random_state = random_state
        self.vectorizer = None
        self.svd = None
        self.actual_components = 0

    def fit(self, texts):
        clean_texts = [str(t or "") for t in texts]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_features,
            min_df=2,
            sublinear_tf=True,
        )
        tfidf = self.vectorizer.fit_transform(clean_texts)
        self.actual_components = max(1, min(self.n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=self.actual_components, random_state=self.random_state)
        self.svd.fit(tfidf)
        return self

    def transform(self, texts):
        clean_texts = [str(t or "") for t in texts]
        tfidf = self.vectorizer.transform(clean_texts)
        lsa = self.svd.transform(tfidf)
        if self.actual_components < self.n_components:
            pad = np.zeros((lsa.shape[0], self.n_components - self.actual_components))
            lsa = np.hstack([lsa, pad])
        return np.round(lsa, 5)

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)


def extract_lsa_features(
    comments_df,
    n_components=N_LSA_DIMS,
    out_path=PROCESSED_DIR / "lsa_features.csv",
):
    texts = comments_df["cleaned_content"].fillna("").astype(str).tolist()
    space = LeakageFreeTextSpace(n_components=n_components, random_state=RANDOM_STATE)
    lsa_matrix = space.fit_transform(texts)
    lsa_df = pd.DataFrame(lsa_matrix, columns=LSA_COLS, index=comments_df.index)
    if out_path is not None:
        lsa_df.to_csv(out_path, index=False, encoding="utf-8")
    return lsa_df


def get_non_text_feature_cols():
    return BEHAVIOURAL_COLS + CONTEXT_COLS + LEXICON_COLS + ["RBI"]


def assemble_feature_table(
    comments_path=PROCESSED_DIR / "processed_comments.csv",
    lexicon_path=PROCESSED_DIR / "lexicon_features.csv",
    lsa_path=PROCESSED_DIR / "lsa_features.csv",
):
    comments = pd.read_csv(comments_path)
    if not lexicon_path.exists():
        extract_lexicon_features(comments, lexicon_path)
    if not lsa_path.exists():
        extract_lsa_features(comments, N_LSA_DIMS, lsa_path)

    lexicon_df = pd.read_csv(lexicon_path)
    lsa_df = pd.read_csv(lsa_path)

    aligned = len(comments) == len(lexicon_df) == len(lsa_df)
    if not aligned:
        raise ValueError("Row count mismatch")

    feature_table = pd.concat(
        [comments.reset_index(drop=True), lexicon_df.reset_index(drop=True), lsa_df.reset_index(drop=True)],
        axis=1,
    )
    feature_table["RBI"] = compute_exploratory_rbi(feature_table)
    return aligned, feature_table


if __name__ == "__main__":
    comments_df = pd.read_csv(PROCESSED_DIR / "processed_comments.csv")
    extract_lexicon_features(comments_df)
    extract_lsa_features(comments_df)
    aligned, feat_table = assemble_feature_table()
    print(aligned, feat_table.shape)
