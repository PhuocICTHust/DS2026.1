import ast
import json
import unittest
import urllib.parse
import pandas as pd

from src.config import BASE_DIR, PROCESSED_DIR
from web_app import dispatch_get_request


class EndToEndWebAppTests(unittest.TestCase):
    def test_zero_comments_and_zero_docstrings_in_python_sources(self):
        for pyf in sorted(BASE_DIR.rglob("*.py")):
            src = pyf.read_text(encoding="utf-8")
            for idx, line in enumerate(src.splitlines(), start=1):
                stripped = line.lstrip()
                self.assertFalse(
                    stripped.startswith("#"),
                    f"Comment line found in {pyf}:{idx}",
                )
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.assertIsNone(ast.get_docstring(node), f"Docstring found in {pyf}")

    def test_pseudonymized_usernames_in_exported_csvs(self):
        raw_df = pd.read_csv(PROCESSED_DIR / "raw_comments.csv")
        self.assertTrue(raw_df["commenter_id"].astype(str).str.startswith("usr_").all())
        self.assertTrue(raw_df["anon_user_id"].astype(str).str.startswith("usr_").all())

    def test_live_http_endpoints_and_two_axis_inspector(self):
        status, _, html_bytes = dispatch_get_request("/")
        self.assertEqual(status, 200)
        self.assertIn("VietPulse", html_bytes.decode("utf-8"))

        status, _, init_bytes = dispatch_get_request("/api/init")
        self.assertEqual(status, 200)
        init_data = json.loads(init_bytes.decode("utf-8"))
        self.assertGreaterEqual(init_data["total_comments"], 7000)
        self.assertIn("gold_qa", init_data)
        self.assertIn("fleiss_kappa_5role", init_data["gold_qa"][0])

        status, _, scope_bytes = dispatch_get_request("/api/scope?mode=topic&topic=traffic_policy&budget=20&keep_hostile=1")
        self.assertEqual(status, 200)
        scope_data = json.loads(scope_bytes.decode("utf-8"))
        self.assertGreater(scope_data["kpis"]["total_comments"], 500)
        self.assertGreaterEqual(len(scope_data["themes"]), 2)
        self.assertIn("VietPulse Public Feedback Report", scope_data["brief_md"])

        q_sug = urllib.parse.quote("Tôi đề xuất cá nhân tham gia đấu giá phải đặt cọc 20% giá khởi điểm, trúng mà bỏ cọc thì phạt.")
        _, _, sug_bytes = dispatch_get_request(f"/api/sandbox?text={q_sug}&is_reply=0")
        res_sug = json.loads(sug_bytes.decode("utf-8"))
        self.assertEqual(res_sug["feedback_role_name"], "Actionable Suggestion")
        self.assertEqual(res_sug["is_informative"], 1)
        self.assertEqual(res_sug["toxicity_flag"], 0)

        q_harsh_prob = urllib.parse.quote("Đoạn đường này mưa tí là ngập vcl, cống tắc cả tháng gây tai nạn mà chưa ai xử lý!")
        _, _, hp_bytes = dispatch_get_request(f"/api/sandbox?text={q_harsh_prob}&is_reply=0")
        res_hp = json.loads(hp_bytes.decode("utf-8"))
        self.assertEqual(res_hp["is_informative"], 1)
        self.assertEqual(res_hp["toxicity_flag"], 1)

        q_casual = urllib.parse.quote("Cảm ơn báo rất hay quá ạ!")
        _, _, cas_bytes = dispatch_get_request(f"/api/sandbox?text={q_casual}&is_reply=0")
        res_cas = json.loads(cas_bytes.decode("utf-8"))
        self.assertEqual(res_cas["is_informative"], 0)


if __name__ == "__main__":
    unittest.main()
