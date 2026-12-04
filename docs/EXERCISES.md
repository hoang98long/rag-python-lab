# Bài tập

1. (2đ) Dùng cùng câu hỏi và cùng context để so prompt cơ bản/grounded. Đánh giá đúng, có căn cứ, citation hỗ trợ hay không, và từ chối hợp lý. Chụp output thật.
2. (2đ) Đổi chunk size 200/350/500, k=1/3/5. Chạy 12_chunk_experiments.py, chọn cấu hình trên dev và giải thích tradeoff. Không tune trên test.
3. (2đ) So sánh dense/BM25/MMR/hybrid ở cùng k. Thử truy vấn có `json.loads`, `ensure_ascii=False`, và câu diễn đạt gián tiếp. Đo Hit/MRR/Evidence trên dev.
4. (2đ) Rerank top-10 -> top-3. So sánh với top-3 trước rerank từ cùng candidate pool; nếu model thật không dùng được, trình bày giới hạn, không bịa kết quả.
5. (2đ) Viết lại truy vấn và chạy Corrective workflow. Thử một câu ngoài phạm vi, một câu nhiều vế. Giải thích trace; ghi nhận latency và đề xuất cải tiến.

Nộp: code thay đổi, lệnh chạy, kết quả raw và nhận xét. Với dữ liệu mới bổ sung metadata/source và câu hỏi tham chiếu. Benchmark test chỉ chạy sau khi khóa cấu hình. Thêm bài tùy chọn: thử cost FP/FN bằng 11_tune_threshold.py; trình bày cổng từ chối không đồng nghĩa chất lượng LLM.

Bài bổ sung ChromaDB: chạy `01_index.py` hai lần, kiểm tra `added=0` lần thứ hai; xem `13_inspect_db.py`, sau đó đổi `--size 200 --overlap 40` và giải thích vì sao có collection mới. Kiểm tra metadata filter và phân biệt cosine distance với cosine similarity.
