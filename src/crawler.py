import hashlib
import hmac
import json
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_JSON_DIR, TOPIC_DISPLAY_NAMES

TOPIC_CONFIGS = [
    ("topic_01_showbiz_drama", "real_vnexpress_giaitri.json", "Entertainment & Showbiz"),
    ("topic_02_football_vleague", "real_vnexpress_thethao.json", "Sports & Football"),
    ("topic_03_tech_ai_jobs", "real_vnexpress_sohoa.json", "Tech, AI & IT Jobs"),
    ("topic_04_traffic_policy", "real_vnexpress_otoxemay.json", "Traffic & Auto Policy"),
    ("topic_05_education_exam", "real_vnexpress_giaoduc.json", "Education & Exams"),
    ("topic_06_food_review", "real_vnexpress_doisong.json", "Lifestyle & Food Reviews"),
    ("topic_07_cinema_viet", "real_vnexpress_phapluat.json", "Law, Social Order & Cinema"),
    ("topic_08_esports_gaming", "real_vnexpress_thoisu.json", "Current Affairs & Esports"),
    ("topic_09_workplace_genz", "real_vnexpress_gocnhin.json", "Opinion, Society & Workplace"),
    ("topic_10_crypto_finance", "real_vnexpress_kinhdoanh.json", "Finance, Business & Markets"),
]

LIVE_CACHE_DIR = PROCESSED_DIR / "live_cache"
LIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def anonymize_user_id(username):
    raw = str(username or "anon").strip().lower().encode("utf-8")
    secret = os.environ.get("VIETPULSE_PSEUDO_SALT", "vietpulse_hust_2026_local").encode("utf-8")
    digest = hmac.new(secret, raw, hashlib.sha256).hexdigest()[:12]
    return f"usr_{digest}"


def parse_vote_count(raw_votes):
    s = str(raw_votes or "0").strip().upper()
    if not s:
        return 0
    mult = 1
    if "K" in s or "N" in s:
        mult = 1000
        s = s.replace("K", "").replace("N", "")
    elif "M" in s or "TR" in s:
        mult = 1000000
        s = s.replace("M", "").replace("TR", "")
    s_clean = re.sub(r"[^\d\.,]", "", s).replace(",", ".")
    try:
        return int(float(s_clean) * mult)
    except ValueError:
        digits = re.sub(r"\D", "", s)
        return int(digits) if digits else 0


def crawl_reddit_thread_json(thread_url, output_json_path):
    import requests

    clean_url = thread_url.rstrip("/")
    if not clean_url.endswith(".json"):
        clean_url += ".json"

    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(clean_url, headers=headers, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    post_meta = payload[0]["data"]["children"][0]["data"]
    root_post_id = f"post_{post_meta.get('id', '001')}"

    def parse_tree(children, depth=1, max_depth=3):
        if depth > max_depth:
            return []
        nodes = []
        for item in children:
            if item.get("kind") != "t1":
                continue
            cdata = item.get("data", {})
            cid = f"cmt_{cdata.get('id')}"
            replies_raw = cdata.get("replies")
            sub_children = []
            if isinstance(replies_raw, dict):
                sub_children = replies_raw.get("data", {}).get("children", [])
            nodes.append({
                "comment_id": cid,
                "username": cdata.get("author", "anon_user"),
                "content": cdata.get("body", ""),
                "likes": int(cdata.get("ups", 0)),
                "replies_content": parse_tree(sub_children, depth + 1, max_depth),
            })
        return nodes

    comment_listing = payload[1]["data"]["children"]
    post_obj = {
        "post_id": root_post_id,
        "username": post_meta.get("author", "topic_host"),
        "topic": post_meta.get("subreddit", "general"),
        "url": thread_url,
        "content": f"{post_meta.get('title', '')} - {post_meta.get('selftext', '')}".strip(),
        "likes": int(post_meta.get("ups", 0)),
        "replies_content": parse_tree(comment_listing, depth=1, max_depth=3),
    }

    with open(output_json_path, "w", encoding="utf-8") as fh:
        json.dump([post_obj], fh, ensure_ascii=False, indent=2)
    return post_obj


def crawl_youtube_video_comments(video_url, output_json_path, max_comments=250):
    from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR

    downloader = YoutubeCommentDownloader()
    generator = downloader.get_comments_from_url(video_url, sort_by=SORT_BY_POPULAR)

    root_map = {}
    orphan_replies = []

    count = 0
    for c in generator:
        if count >= max_comments:
            break
        cid = str(c.get("cid", f"yt_{count}"))
        node = {
            "comment_id": f"cmt_{cid}",
            "username": c.get("author", "yt_user"),
            "content": c.get("text", ""),
            "likes": parse_vote_count(c.get("votes", "0")),
            "replies_content": [],
        }
        if "." in cid:
            parent_cid = cid.split(".")[0]
            if parent_cid in root_map:
                root_map[parent_cid]["replies_content"].append(node)
            else:
                orphan_replies.append((parent_cid, node))
        else:
            root_map[cid] = node
        count += 1

    for parent_cid, node in orphan_replies:
        if parent_cid in root_map:
            root_map[parent_cid]["replies_content"].append(node)
        else:
            root_map[f"orphan_{len(root_map)}"] = node

    vid_hash = hashlib.md5(video_url.encode("utf-8")).hexdigest()[:8]
    post_obj = {
        "post_id": f"yt_live_{vid_hash}",
        "username": "youtube_channel",
        "topic": "youtube_live",
        "url": video_url,
        "content": f"[Live YouTube Video] {video_url}",
        "likes": sum(int(n.get("likes", 0)) for n in root_map.values()),
        "replies_content": list(root_map.values()),
    }
    if output_json_path is not None:
        with open(output_json_path, "w", encoding="utf-8") as fh:
            json.dump([post_obj], fh, ensure_ascii=False, indent=2)
    return post_obj


def crawl_vnexpress_article_comments(article_url, output_json_path=None, max_comments=250, topic_override="youtube_live"):
    import html as html_lib
    import requests

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
        "Referer": "https://vnexpress.net/",
    }
    clean_url = article_url.split("?")[0].strip()
    page_resp = requests.get(clean_url, headers=headers, timeout=15)
    page_resp.raise_for_status()
    page_html = page_resp.text

    m_id = re.search(r'name="tt_article_id"\s+content="(\d+)"', page_html)
    if not m_id:
        m_id = re.search(r"-(\d+)\.html", clean_url)
    if not m_id:
        raise ValueError(f"Cannot extract VnExpress article_id from URL: {clean_url}")
    article_id = m_id.group(1)

    m_site = re.search(r'name="tt_site_id"\s+content="(\d+)"', page_html)
    site_id = m_site.group(1) if m_site else "1000000"

    m_type = re.search(r'name="tt_page_type"\s+content="article"', page_html)
    obj_type = 1 if m_type else 1

    m_title = re.search(r"<title>(.*?)</title>", page_html, flags=re.DOTALL | re.IGNORECASE)
    title = html_lib.unescape(m_title.group(1)).replace("- VnExpress", "").strip() if m_title else clean_url

    roots = []
    total_fetched = 0
    offset = 0
    limit = 50

    while total_fetched < max_comments:
        api_url = (
            f"https://usi-saas.vnexpress.net/index/get"
            f"?offset={offset}&limit={limit}&frommobile=0&sort=like&is_onload=1"
            f"&objectid={article_id}&objecttype={obj_type}&siteid={site_id}"
        )
        api_resp = requests.get(api_url, headers=headers, timeout=15)
        api_resp.raise_for_status()
        payload = api_resp.json()
        items = (payload.get("data") or {}).get("items") or []
        if not items:
            break

        for it in items:
            if total_fetched >= max_comments:
                break
            cid = f"cmt_{it.get('comment_id')}"
            raw_txt = html_lib.unescape(re.sub(r"<[^>]+>", " ", str(it.get("content", "")))).strip()
            sub_items = ((it.get("replys") or {}).get("items")) or []
            sub_nodes = []
            for sub in sub_items:
                if total_fetched + 1 + len(sub_nodes) >= max_comments:
                    break
                sub_txt = html_lib.unescape(re.sub(r"<[^>]+>", " ", str(sub.get("content", "")))).strip()
                sub_nodes.append({
                    "comment_id": f"cmt_{sub.get('comment_id')}",
                    "username": str(sub.get("full_name") or "vne_reader"),
                    "content": sub_txt,
                    "likes": int(sub.get("userlike") or 0),
                    "replies_content": [],
                })
            roots.append({
                "comment_id": cid,
                "username": str(it.get("full_name") or "vne_reader"),
                "content": raw_txt,
                "likes": int(it.get("userlike") or 0),
                "replies_content": sub_nodes,
            })
            total_fetched += 1 + len(sub_nodes)

        if len(items) < limit:
            break
        offset += limit

    post_obj = {
        "post_id": f"post_{article_id}",
        "username": "vnexpress_editorial",
        "topic": topic_override,
        "url": clean_url,
        "content": title,
        "likes": sum(int(r.get("likes", 0)) for r in roots),
        "replies_content": roots,
    }
    if output_json_path is not None:
        with open(output_json_path, "w", encoding="utf-8") as fh:
            json.dump([post_obj], fh, ensure_ascii=False, indent=2)
    return post_obj


def crawl_live_vnexpress_rss_batch(rss_url, topic_slug, max_articles=6, max_comments_per_article=100):
    import requests
    import xml.etree.ElementTree as ET

    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(rss_url, headers=headers, timeout=15)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    links = []
    for item in root.findall(".//item/link"):
        href = (item.text or "").strip()
        if href.endswith(".html") and "vnexpress.net" in href and "/video/" not in href:
            links.append(href)

    collected = []
    for url in links:
        if len(collected) >= max_articles:
            break
        try:
            post_obj = crawl_vnexpress_article_comments(
                url, output_json_path=None, max_comments=max_comments_per_article, topic_override=topic_slug
            )
            if len(post_obj.get("replies_content") or []) >= 3:
                collected.append(post_obj)
        except Exception:
            continue
    return collected


def flatten_single_post_obj(post):
    post_id = str(post.get("post_id", "post_unknown"))
    topic = str(post.get("topic", "general"))
    platform = "YouTube" if post_id.startswith("yt_") else "VNExpress"
    post_meta = {
        "post_id": post_id,
        "author": post.get("username", "unknown"),
        "platform": platform,
        "topic": topic,
        "topic_display": TOPIC_DISPLAY_NAMES.get(topic, topic),
        "url": post.get("url", ""),
        "post_content": post.get("content", ""),
        "likes": int(post.get("likes", 0)),
    }

    comment_rows = []

    def traverse_comments(children, parent_comment_id=None, root_reply_cnt=0):
        for c in children:
            cid = c.get("comment_id")
            sub_replies = c.get("replies_content") or []
            this_reply_cnt = len(sub_replies) if parent_comment_id is None else root_reply_cnt
            uname = c.get("username", "anon")
            pseudo_id = anonymize_user_id(uname)
            comment_rows.append({
                "commenter_id": pseudo_id,
                "anon_user_id": pseudo_id,
                "comment_id": cid,
                "parent_id": parent_comment_id,
                "post_id": post_id,
                "platform": platform,
                "topic": topic,
                "likes": int(c.get("likes", 0)),
                "is_reply": int(parent_comment_id is not None),
                "thread_reply_count": int(this_reply_cnt),
                "comment_content": c.get("content", ""),
                "ground_truth_label": c.get("gt_label", np.nan),
                "category": c.get("category", "unknown"),
            })
            if sub_replies:
                traverse_comments(sub_replies, parent_comment_id=cid, root_reply_cnt=this_reply_cnt)

    traverse_comments(post.get("replies_content") or [], parent_comment_id=None, root_reply_cnt=0)
    return post_meta, comment_rows


def fetch_live_youtube_dataframe(video_url, max_comments=180, use_cache=True):
    return fetch_live_url_dataframe(video_url, max_comments=max_comments, use_cache=use_cache)


def fetch_live_url_dataframe(target_url, max_comments=180, use_cache=True):
    clean_target = target_url.strip()
    url_hash = hashlib.md5(f"{clean_target}_{max_comments}".encode("utf-8")).hexdigest()[:10]
    cache_path = LIVE_CACHE_DIR / f"live_{url_hash}.json"
    if use_cache and cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        post_obj = data[0] if isinstance(data, list) else data
    else:
        lower_u = clean_target.lower()
        if "vnexpress.net" in lower_u:
            post_obj = crawl_vnexpress_article_comments(clean_target, cache_path, max_comments=max_comments)
        elif "reddit.com" in lower_u:
            post_obj = crawl_reddit_thread_json(clean_target, cache_path)
        else:
            post_obj = crawl_youtube_video_comments(clean_target, cache_path, max_comments=max_comments)
    post_meta, comment_rows = flatten_single_post_obj(post_obj)
    return post_meta, pd.DataFrame(comment_rows)


def crawl_discussion_tree_json(category_url, output_json_path, max_posts=20):
    import urllib.request

    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(category_url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as r:
        payload = json.loads(r.read().decode("utf-8"))

    with open(output_json_path, "w", encoding="utf-8") as fh:
        json.dump(payload[:max_posts], fh, ensure_ascii=False, indent=2)
    return payload[:max_posts]


def generate_seed_social_trees(raw_dir=RAW_JSON_DIR):
    saved_files = []
    backup_dir = Path(__file__).resolve().parent.parent.parent / "packages_for_members" / "FULL_BACKUP" / "data" / "raw_json"
    yt_cache = Path(__file__).resolve().parent.parent.parent / "scraped_youtube_comments.json"

    yt_data = {}
    if yt_cache.exists():
        with open(yt_cache, "r", encoding="utf-8") as fh:
            yt_data = json.load(fh)

    for slug, backup_name, _ in TOPIC_CONFIGS:
        out_path = raw_dir / f"{slug}.json"
        if out_path.exists():
            saved_files.append(out_path)
            continue

        src_backup = backup_dir / backup_name
        if src_backup.exists():
            with open(src_backup, "r", encoding="utf-8") as fh:
                posts = json.load(fh)
        else:
            posts = []

        topic_clean = slug.split("_", 2)[-1]
        for p in posts:
            p["topic"] = topic_clean

        if slug in yt_data and yt_data[slug].get("replies_content"):
            yt_post = yt_data[slug]
            yt_post["topic"] = topic_clean
            posts.append(yt_post)

        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(posts, fh, ensure_ascii=False, indent=2)
        saved_files.append(out_path)

    return saved_files


def describe_node(node, depth=0, max_depth=2):
    if depth > max_depth:
        return
    kids = node.get("replies_content") or []
    prefix = "  " * depth
    content = str(node.get("content", ""))[:58].replace("\n", " ")
    print(f"{prefix}- @{node.get('username')} | likes={node.get('likes')} | {content!r}")
    for child in kids[:2]:
        describe_node(child, depth + 1, max_depth)


def flatten_trees_to_csv(
    json_dir=RAW_JSON_DIR,
    posts_out=PROCESSED_DIR / "posts.csv",
    comments_out=PROCESSED_DIR / "raw_comments.csv",
):
    post_rows = []
    comment_rows = []

    json_files = sorted(json_dir.glob("*.json"))
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as fh:
            posts_data = json.load(fh)

        for post in posts_data:
            p_meta, c_rows = flatten_single_post_obj(post)
            post_rows.append(p_meta)
            comment_rows.extend(c_rows)

    posts_df = pd.DataFrame(post_rows).drop_duplicates(subset=["post_id"], keep="first")
    comments_df = pd.DataFrame(comment_rows).drop_duplicates(subset=["comment_id"], keep="first")

    posts_df.to_csv(posts_out, index=False, encoding="utf-8")
    comments_df.to_csv(comments_out, index=False, encoding="utf-8")
    return posts_df, comments_df


if __name__ == "__main__":
    generate_seed_social_trees()
    posts_df, comments_df = flatten_trees_to_csv()
    print(f"Posts: {len(posts_df)}, Comments: {len(comments_df)}, Replies: {int(comments_df['is_reply'].sum())}")
