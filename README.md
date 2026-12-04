# Advanced RAG — LangChain + ChromaDB + OpenAI (55 phút)

Dùng lại 5 bản diễn giải tiếng Việt từ tài liệu Python 3.11 công khai và 18 câu hỏi dev/test của lab RAG from Scratch. Nguồn ở `data/raw/sources.json`. Không phải bản sao nguyên văn tài liệu Python; không chứa tài liệu nội bộ. Có thể thêm TXT/PDF có lớp văn bản (PDF scan cần OCR trước).

## Cài đặt trước buổi học (Python 3.11)

```bash
python -m venv .venv
# Windows CMD: .venv\Scripts\activate.bat
# PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Tạo `.env` từ `.env.example` (`copy .env.example .env` trên CMD hoặc `cp .env.example .env` trên Linux). Điền `OPENAI_API_KEY`. Mặc định cả embedding và LLM dùng OpenAI; không cần Ollama. Model LLM mặc định `gpt-5.4-mini` (đổi `OPENAI_CHAT_MODEL` nếu tài khoản không hỗ trợ); embedding mặc định `text-embedding-3-small`. Chỉ dùng tài liệu công khai, vì nội dung và câu hỏi được gửi đến API. Không commit key; mỗi sinh viên dùng key riêng hoặc gateway có kiểm soát. API tính phí riêng. LangSmith tùy chọn, không bật mặc định.

```bash
python -m pytest -q
python 01_index.py
python 13_inspect_db.py
python 00_prepare.py
python quickstart.py
```

## ChromaDB — lưu trữ và sử dụng lại

`01_index.py` đọc TXT/PDF, chia chunk, gọi OpenAI Embeddings cho chunk chưa có, lưu văn bản, metadata và vector vào `chroma_db/`. `00_prepare.py` kiểm tra thêm embedding câu hỏi và LLM. Các demo tự mở collection phù hợp; nếu chạy lại với cùng nội dung, tham số và model, `added=0` và không gọi lại embedding tài liệu. Embedding câu hỏi và LLM vẫn gọi API.

Mỗi collection có tên `rag_lab_<hash>` từ nội dung chunk, metadata, size, overlap và embedding model/endpoint. Đổi dữ liệu hoặc cấu hình tạo collection mới, không xóa collection trước; các thử nghiệm không trộn vector. BM25 dùng chính danh sách chunk tương ứng. Đây là thiết kế cho lab một người/một tiến trình, không phải quy trình đồng bộ tài liệu đa người dùng. Có thể cấu hình `CHROMA_DIR` (đường dẫn tương đối tính từ project). Không commit thư mục DB; nếu đổi đường dẫn hãy thêm nó vào `.gitignore`. Nếu cần tạo mới hoàn toàn, dùng một `CHROMA_DIR` khác hoặc tự sao lưu rồi xóa DB khi mọi chương trình đã đóng.

`13_inspect_db.py` xem collection, số chunk, metadata và số chiều vector mà không gọi API. Chroma tự lưu xuống đĩa, không cần `.persist()` hay Docker. Với cosine distance: `similarity = 1 - distance`. Distance nhỏ hơn là tốt hơn; similarity lớn hơn là tốt hơn. Ngưỡng `--threshold` và benchmark tiếp tục dùng similarity, không dùng distance gốc. Filter metadata dạng dict, ví dụ `{'source': 'venv.txt'}`.

## Thứ tự chạy

| File | Nội dung |
|---|---|
| `quickstart.py` | RAG LCEL tối giản, đọc code trực tiếp |
| `01_index.py` | Loader, chunking theo ký tự, ingest ChromaDB |
| `02_basic.py` | So sánh cùng LLM có/không RAG |
| `03_prompt.py` | Prompt cơ bản và grounded; ngoài phạm vi; kiểm tra ID nguồn |
| `04_retrieval.py` | Cosine, MMR, metadata filter, threshold tùy chọn |
| `05_hybrid.py` | BM25, dense, RRF |
| `06_rerank.py` | Rerank ứng viên; mặc định LLM, tùy chọn cross-encoder |
| `07_rewrite.py` | Query rewriting và multi-query |
| `08_corrective.py` | LangGraph: grade, rewrite tối đa một lần, refuse |
| `09_evaluate.py` | Benchmark retrieval trên dev/test |
| `10_chat.py` | Trợ lý CLI hybrid |
| `11_tune_threshold.py` | Chọn threshold trên dev theo chi phí, báo cáo test |
| `12_chunk_experiments.py` | 12 tổ hợp chunk/overlap/top-k trên dev |
| `13_inspect_db.py` | Xem collection, metadata, kích thước embedding |

Các file 01–10 là entrypoint; code chính tập trung ở `src/lab.py`, `src/retrieval.py`, `src/generation.py` và `src/workflow.py`. `quickstart.py` dùng Index chung và có pipeline LCEL ngắn để giảng trực tiếp; xem `src/retrieval.py` khi giảng indexing. Mỗi entrypoint có `--help`.

```bash
python 01_index.py
python 02_basic.py
python 03_prompt.py
python 04_retrieval.py --k 3 --source venv.txt
python 05_hybrid.py --question "Làm thế nào tránh SQL injection khi execute?"
python 06_rerank.py --fetch-k 10 --k 3
python 07_rewrite.py --question "Muốn mang danh sách gói sang máy khác thì làm sao?"
python 08_corrective.py
python 09_evaluate.py --split dev
python 09_evaluate.py --split test
python 10_chat.py
```

Thử chunk/k:
```bash
python 01_index.py --size 200 --overlap 40
python 04_retrieval.py --size 200 --overlap 40 --k 5
python 12_chunk_experiments.py
python 11_tune_threshold.py --cost-fp 2 --cost-fn 1
```

Với cross-encoder tùy chọn, chuẩn bị trước (torch/model có thể lớn):
```bash
python -m pip install -r requirements-rerank.txt
python 06_rerank.py --reranker cross --fetch-k 10 --k 3
python 09_evaluate.py --split dev --include-rerank --reranker cross
```
`06_rerank.py --reranker llm`, `07_rewrite.py`, `08_corrective.py` yêu cầu LLM thật. Cross-encoder là tùy chọn; embedding và sinh đáp án trong các demo vẫn dùng OpenAI. Không gọi LLM trong benchmark mặc định, nhưng embedding câu hỏi vẫn gọi OpenAI. Có thể thêm `--include-rerank --reranker llm` để đo thứ hạng sau LLM rerank; phát sinh API calls. Thay đổi `--folder` thì phải tự cập nhật gold labels nếu đánh giá. `--threshold` chỉ áp dụng cho dense cosine, không dùng chung cho BM25/RRF/reranker. Threshold script là cổng cho qua câu hỏi, không đảm bảo câu trả lời đúng. Không dùng test để chọn tham số.

## Giới hạn và kiểm thử

Xem `docs/TEACHER_GUIDE.md`, `docs/EXERCISES.md`, `docs/TECHNIQUES.md`, `docs/TEST_STATUS.md`. Dữ liệu nhỏ, không đủ để kết luận thuật toán nào vượt trội trong production. Không có số benchmark mô hình thật được giả lập. Đo chỉ số citation ID không xác nhận nội dung citation đúng. LangGraph demo lấy cảm hứng từ corrective RAG, không tái hiện đầy đủ bài báo CRAG; không có web fallback. Chat CLI không có conversational memory. Các dải version trong requirements chưa được resolve trong môi trường soạn thảo; chạy pip check và lưu pip freeze sau khi kiểm thử trên máy giảng dạy.
