# Giáo án giảng viên — 16:25–17:20

Chuẩn bị trước: Python 3.11, thư viện, OpenAI API key riêng, tạo ChromaDB với `01_index.py`, kiểm tra `00_prepare.py`, kiểm tra `quickstart.py`, `06_rerank.py`, `07_rewrite.py`, `08_corrective.py`. Nếu không có mạng hoặc API, trình chiếu kết quả thật đã chuẩn bị trước; `13_inspect_db.py` vẫn xem dữ liệu đã lưu không cần gọi API.

| Giờ | Hoạt động | File mở |
|---|---|---|
| 16:25–16:30 | Nhắc indexing/retrieval/generation, Document, metadata, Chroma collection và persistence | 01_index.py, 13_inspect_db.py |
| 16:30–16:40 | Chạy LCEL, so sánh hai câu hỏi có và không RAG cùng LLM | quickstart.py, 02_basic.py |
| 16:40–16:50 | So sánh prompt cơ bản và có ràng buộc, kiểm tra căn cứ, ID nguồn và câu ngoài phạm vi | 03_prompt.py, src/generation.py |
| 16:50–16:57 | Đổi size/overlap/k, collection mới, cosine distance → similarity, MMR, lọc nguồn | 04_retrieval.py, src/retrieval.py |
| 16:57–17:04 | Dense + BM25 + RRF; truy vấn có tên API | 05_hybrid.py, src/algorithms.py |
| 17:04–17:10 | Top-10 ứng viên -> rerank -> Top-3, đối chiếu thứ hạng | 06_rerank.py |
| 17:10–17:15 | Viết lại query, Multi-Query, kiểm tra giữ ý định | 07_rewrite.py |
| 17:15–17:20 | Graph có điều kiện, giới thiệu Self-RAG, GraphRAG, Agentic RAG; demo đã chạy sẵn | 08_corrective.py, src/workflow.py |

Điều hành: chọn tối đa một câu hỏi cho từng demo chính nếu mạng chậm. Cross-encoder tải trước, ưu tiên LLM reranking để giảm cài đặt trong lớp. Dành 09–12 cho bài tập hoặc demo kết quả chuẩn bị trước, không chạy toàn bộ benchmark API trong 55 phút.

Câu hỏi kiểm tra: vector store có huấn luyện LLM không? MMR khác reranking ở mục tiêu nào? Vì sao không cộng trực tiếp BM25 và cosine? Reranker có thể tìm lại chunk không có trong candidate pool không? Prompt có bảo đảm không hallucinate không? Query rewriting có thể làm sai ý định không?
