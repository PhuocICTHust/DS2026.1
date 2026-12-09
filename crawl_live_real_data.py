import json
import sys

from src.config import RAW_JSON_DIR
from src.crawler import (
    crawl_live_vnexpress_rss_batch,
    crawl_youtube_video_comments,
    fetch_live_url_dataframe,
)

RSS_TARGETS = [
    ("topic_01_showbiz_drama.json", "showbiz_drama", "https://vnexpress.net/rss/giai-tri.rss", 4),
    ("topic_02_football_vleague.json", "football_vleague", "https://vnexpress.net/rss/the-thao.rss", 4),
    ("topic_03_tech_ai_jobs.json", "tech_ai_jobs", "https://vnexpress.net/rss/so-hoa.rss", 4),
    ("topic_04_traffic_policy.json", "traffic_policy", "https://vnexpress.net/rss/oto-xe-may.rss", 5),
    ("topic_05_education_exam.json", "education_exam", "https://vnexpress.net/rss/giao-duc.rss", 5),
    ("topic_06_food_review.json", "food_review", "https://vnexpress.net/rss/doi-song.rss", 4),
    ("topic_07_cinema_viet.json", "cinema_viet", "https://vnexpress.net/rss/phap-luat.rss", 4),
    ("topic_08_esports_gaming.json", "esports_gaming", "https://vnexpress.net/rss/thoi-su.rss", 5),
    ("topic_09_workplace_genz.json", "workplace_genz", "https://vnexpress.net/rss/goc-nhin.rss", 5),
    ("topic_10_crypto_finance.json", "crypto_finance", "https://vnexpress.net/rss/kinh-doanh.rss", 4),
]

YOUTUBE_LIVE_TARGETS = [
    ("topic_01_showbiz_drama.json", "showbiz_drama", "https://www.youtube.com/watch?v=cWcPlbQ6G9U"),
    ("topic_02_football_vleague.json", "football_vleague", "https://www.youtube.com/watch?v=dJ2YsxofQ0U"),
    ("topic_05_education_exam.json", "education_exam", "https://www.youtube.com/watch?v=-y4N5aXLbDo"),
    ("topic_06_food_review.json", "food_review", "https://www.youtube.com/watch?v=TUVipEntCMM"),
    ("topic_08_esports_gaming.json", "esports_gaming", "https://www.youtube.com/watch?v=YJEGMxyQS7M"),
]


def count_tree_comments(post_obj):
    total = 0
    for c in post_obj.get("replies_content") or []:
        total += 1 + len(c.get("replies_content") or [])
    return total


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    added_posts = 0
    added_comments = 0

    for fname, topic_slug, rss_url, max_art in RSS_TARGETS:
        jpath = RAW_JSON_DIR / fname
        existing = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else []
        seen_ids = {str(p.get("post_id")) for p in existing}

        new_posts = crawl_live_vnexpress_rss_batch(
            rss_url, topic_slug=topic_slug, max_articles=max_art, max_comments_per_article=140
        )
        topic_added_p = 0
        topic_added_c = 0
        for p in new_posts:
            pid = str(p.get("post_id"))
            if pid not in seen_ids:
                existing.append(p)
                seen_ids.add(pid)
                c_cnt = count_tree_comments(p)
                added_posts += 1
                added_comments += c_cnt
                topic_added_p += 1
                topic_added_c += c_cnt

        jpath.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[VnExpress Live] {topic_slug}: +{topic_added_p} posts, +{topic_added_c} real comments")

    for fname, topic_slug, yt_url in YOUTUBE_LIVE_TARGETS:
        try:
            post_meta, df_yt = fetch_live_url_dataframe(yt_url, max_comments=180, use_cache=False)
            print(f"[YouTube Live Cache] {yt_url} -> {len(df_yt)} real comments cached")
            jpath = RAW_JSON_DIR / fname
            existing = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else []
            seen_urls = {str(p.get("url", "")) for p in existing}
            if yt_url not in seen_urls and len(df_yt) >= 10:
                p_obj = crawl_youtube_video_comments(yt_url, output_json_path=None, max_comments=180)
                p_obj["topic"] = topic_slug
                existing.append(p_obj)
                jpath.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
                c_cnt = count_tree_comments(p_obj)
                added_posts += 1
                added_comments += c_cnt
        except Exception as exc:
            print(f"[YouTube Live Skip] {yt_url}: {exc}")

    print(f"=== TOTAL NEWLY CRAWLED TODAY: +{added_posts} real posts, +{added_comments} real comments ===")


if __name__ == "__main__":
    main()
