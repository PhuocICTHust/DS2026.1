# Guideline Gán Nhãn Chuẩn 2 Trục Độc Lập (Gold Benchmark 360 Bình Luận) — VietPulse (Nhóm 10)

Mỗi thành viên mở file CSV của mình trong thư mục `data/annotations/member_sheets/annotation_<Ten>.csv` (gồm **30 câu chung** để đo độ đồng thuận đa người chấm **Fleiss' Kappa** + **55 câu riêng** = 85 câu/người).

Khác với cách gộp chung cũ, hệ thống **VietPulse** tách rạch ròi **2 trục độc lập** (vì một bình luận lịch sự có thể không mang thông tin gì, ngược lại một bình luận bức xúc/gay gắt vẫn có thể phản ánh đúng một bất cập thực tế!):

- Cột 1 cần kiểm tra/điền: **`human_verified_role`** (`0`, `1`, `2`, `3`, hoặc `4`)
- Cột 2 cần kiểm tra/điền: **`human_verified_toxicity`** (`0` hoặc `1`)

---

## TRỤC 1 (TRỌNG TÂM): `human_verified_role` — Giá trị & Loại thông tin phản hồi

### `0` — `Non-informative / Casual` (Xã giao, Cảm thán ngắn, Khen/Chê rỗng, Chửi đổng không thông tin)
- Bình luận ngắn cảm thán, khen xã giao, đùa cợt, hoặc chỉ chửi bới cá nhân mà **không nêu được vấn đề, câu hỏi hay lập luận cụ thể nào về chủ đề bài viết**.
  - *Ví dụ:* `"Cảm ơn báo, bài viết hay quá!"`, `"Đt mất sóng rồi :))"`, `"@user mày ngáo à bớt xàm đi"`.

### `1` — `Problem / Pain-Point Report` (Phản ánh bất cập, khó khăn, lỗi hoặc rủi ro thực tế)
- Chỉ ra một vấn đề cụ thể, điểm nghẽn, chi phí bất hợp lý, nguy cơ mất an toàn, lỗi sản phẩm/quy định đang xảy ra.
  - *Ví dụ:* `"Phí trông giữ ôtô tăng cao khiến nhiều người phải cất xe hoặc bán xe, hạ tầng bãi đỗ quá thiếu."`
  - *Ví dụ (kể cả khi lời lẽ gay gắt):* `"Đoạn đường này mưa tí là ngập vcl, cống tắc cả tháng gây tai nạn mà chưa ai xử lý!"` -> `human_verified_role = 1` (vẫn là phản ánh vấn đề!), đồng thời đánh dấu `human_verified_toxicity = 1`.

### `2` — `Actionable Suggestion` (Đề xuất giải pháp, kiến nghị chính sách/cải tiến)
- Đưa ra phương án giải quyết, đề xuất quy định hoặc cách khắc phục cụ thể (*"đề xuất, kiến nghị, nên, cần phải, giải pháp..."*).
  - *Ví dụ:* `"Tôi đề xuất cá nhân tham gia đấu giá phải đặt cọc 20% giá khởi điểm, trúng mà bỏ cọc thì cấm tham gia 5 năm."`

### `3` — `Question / Info Need` (Câu hỏi thực chất cần giải đáp)
- Đặt câu hỏi tìm hiểu thông tin, thắc mắc về cơ chế/quy định/kỹ thuật chưa được bài viết giải đáp *(Lưu ý: câu hỏi tu từ dùng để chửi kiểu `"mày bị điên à?"` thì xếp vào `0`, KHÔNG xếp vào `3`)*.
  - *Ví dụ:* `"Truyền động bằng dây đai thì êm rồi, nhưng sao nhà sản xuất không thiết kế hộp kín chống bụi chống nước nhỉ?"`

### `4` — `Experience / Argument` (Trải nghiệm thực tế hoặc lập luận có nội dung)
- Chia sẻ câu chuyện/trải nghiệm cá nhân liên quan trực tiếp đến chủ đề hoặc phân tích lập luận nhiều chiều có thông tin tham khảo.
  - *Ví dụ:* `"Nhà tôi ở gần dãy đá vôi Ninh Bình chứng kiến cảnh khai thác nhiều năm nay làm biến dạng cảnh quan rất đáng tiếc."`

---

## TRỤC 2 (PHỤ TRỢ): `human_verified_toxicity` — Sắc thái ngôn từ

- **`0` (`Civil`):** Ngôn từ văn minh, lịch sự hoặc tranh luận/phê bình bình thường không xúc phạm nhân phẩm, không chửi tục.
- **`1` (`Hostile / Toxic`):** Có chứa từ chửi tục/teencode tục (`vcl, vl, đm, đéo...`), lăng mạ cá nhân (`ngu, ngáo, vô học, dân trí thấp...`) hoặc mỉa mai hạ nhục trực diện người khác.

---

## Lưu ý khi lưu file
- Giữ nguyên định dạng **CSV UTF-8**, không xóa dòng hay đổi tên cột.
- Ngay sau khi cả 6 thành viên lưu file vào `data/annotations/member_sheets/`, chạy lại `python run_pipeline.py` hệ thống sẽ **tự động đọc 6 file đã sửa để tính Fleiss' Kappa thật của cả 6 người**!
