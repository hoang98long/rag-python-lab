# RAG Teaching v3 — Naive RAG → Advanced RAG

Bài thực hành 55 phút (16:25–17:20) sau phần lý thuyết LLM. **VietTree chỉ là nguồn tài liệu giả định**. Không xây dựng chatbot web, API, Docker hoặc nghiệp vụ ngân hàng. Mục tiêu: hiểu pipeline RAG cơ bản thật kỹ, demo nhanh các kỹ thuật nâng cao, truy vết nguồn và đo chất lượng. Toàn bộ code thật, không có kết quả API hoặc benchmark giả.

## 1. Bắt đầu nhanh (Python 3.11)

Giải nén ZIP, mở thư mục `rag-teaching-v3` trong PyCharm/VS Code hoặc terminal. Dùng Python 3.11. Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-notebook.txt
python -m pip check
Copy-Item .env.example .env
```

Nếu PowerShell không cho activate, dùng `.venv\Scripts\python.exe` thay `python` hoặc CMD (`.venv\Scripts\activate.bat`). Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
python -m pip check
cp .env.example .env
```

**Mở `.env` tại thư mục gốc, điền OpenAI API key.** Ví dụ:

```dotenv
OPENAI_API_KEY=sk-proj-THAY_BANG_KEY_CUA_BAN
OPENAI_CHAT_MODEL=gpt-4.1-mini
OPENAI_EMBED_MODEL=text-embedding-3-small
RAG_PROFILE=viettree
```

Model chat mặc định là lựa chọn cho demo nhanh, có thể đổi theo quyền truy cập API của bạn. Không lưu key vào notebook, Git, output hay chia sẻ `.env`. OpenAI API có phí, phải có mạng; ChromaDB lưu local không có nghĩa RAG hoàn toàn offline. Chỉ dùng dữ liệu công khai/giả định. Các biến môi trường đã đặt trong hệ điều hành ưu tiên hơn `.env` (dotenv mặc định).

```bash
python 00_prepare.py
python quickstart.py
python -m pytest -q
python -m notebook
```

Mở `Naive_to_Advanced_RAG.ipynb`, chọn kernel của `.venv`. Nếu kernel chưa xuất hiện, chạy `python -m ipykernel install --user --name rag-teaching-v3 --display-name "Python (RAG v3)"` và chọn kernel đó. Chạy cell theo thứ tự. `00_prepare.py` kiểm tra embedding/LLM và tạo index trước giờ học; `--index-only` bỏ lời gọi LLM kiểm tra. Lần chạy lại cùng cấu hình/corpus tái sử dụng vector đã lưu. `artifacts/versions.json` lưu phiên bản thực tế; nên `python -m pip freeze > requirements-lock.txt` sau khi chạy thử thành công. Dải version là các họ API dự kiến tương thích, chưa resolve/test trong môi trường bàn giao (xem TEST_STATUS).

## 2. Dữ liệu và cấu hình

PDF VietTree 50 trang đã có sẵn trong `data/viettree/raw/` — không cần tải thêm. Bỏ bìa và mục lục trang 1–3 khi index, giữ số trang vật lý 1-based (47 trang nội dung). PDF có lớp text; không OCR, không suy đoán cấu trúc bảng mất cột. Tài liệu chứa dữ liệu giả định, không dùng cho giao dịch. Dữ liệu Python gốc (5 TXT và 18 câu hỏi) giữ nguyên ở `data/raw` và `data/eval`.

| Profile | Chunk size | Overlap | Top-K | Fetch-K | Gold |
|---|---:|---:|---:|---:|---|
| viettree (mặc định) | 800 | 150 | 5 | 20 | 8 dev + 8 test (mỗi tập 6 trong, 2 ngoài phạm vi) |
| python | 350 | 60 | 3 | 10 | 9 dev + 9 test (mỗi tập 6 trong, 3 ngoài) |

Đây là cấu hình khởi điểm, không phải kết quả tối ưu. `.env` có các override `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_FETCH_K`, `RAG_CHROMA_DIR`. CLI dùng `--profile python`, notebook đổi `RAG_PROFILE` trong `.env` rồi restart kernel. Các override toàn cục áp cho cả 2 profile, bỏ override nếu muốn dùng mặc định từng profile. `--k` và `--fetch-k` áp cho các script hỏi đáp. `01_index.py --size 400 --overlap 80` tạo cấu hình thử; benchmark ngoài giờ mới đổi chunk size.

Chroma dùng cấu hình HNSW cosine, kiểm tra metric thực, ID theo nguồn/trang/offset/text; collection theo fingerprint profile + model + chunk config + ID + splitter version. Lưu tại `chroma_db/<profile>/`. Không xóa collection khác; nếu thay dữ liệu/model, tạo collection mới. Có thể bổ sung phần index còn thiếu khi chạy lại cùng fingerprint. Không phải incremental indexing xuyên phiên bản, không dùng nhiều tiến trình ghi DB cùng lúc. Khi đổi embedding backend/model alias, nên dùng model ID rõ ràng hoặc DB directory mới. Thư viện Chroma nhận vector từ OpenAIEmbeddings, không tự tải model embedding mặc định.

## 3. Giáo án 55 phút

| Thời gian | Thực hành | File chính |
|---|---|---|
| 16:25–16:28 | Tại sao cần RAG | Notebook 1 |
| 16:28–16:38 | Loading, chunking, embedding, Chroma | Notebook 2–4; 01_index.py |
| 16:38–16:47 | LLM thuần vs Naive RAG; context, LCEL | Notebook 5; 02_basic.py |
| 16:47–16:52 | Citation và vị trí tài liệu | Notebook 6; 02_basic.py |
| 16:52–16:56 | Basic vs grounded prompt | Notebook 7; 03_prompt.py |
| 16:56–17:01 | K, cosine, MMR, filter/threshold | Notebook 8; 04_retrieval.py |
| 17:01–17:06 | Dense vs BM25 vs Hybrid RRF | Notebook 9; 05_hybrid.py |
| 17:06–17:10 | Rerank cùng candidate pool | Notebook 10; 06_rerank.py |
| 17:10–17:14 | Rewrite + Advanced RAG | Notebook 11; 07_rewrite.py, 14_advanced.py |
| 17:14–17:20 | Evaluation, tổng kết | Notebook 12; 09_evaluate.py |

27 phút nền tảng (bao gồm citation) + 28 phút cải tiến/đánh giá. Notebook 24 cell (12 markdown + 12 code). Mỗi phần có câu hỏi và đáp án ngắn. `docs/TEACHER_GUIDE.md` có kịch bản chi tiết. Dành thời gian đọc từng dòng Naive; các phần nâng cao chỉ demo nhanh. Chuẩn bị index và benchmark trước giờ. Nếu mạng chậm, dùng output thực đã lưu từ lần chạy trước, ghi rõ thời điểm/config; không tạo kết quả giả. Có thể chỉ chạy 1 câu cho mỗi demo, bỏ demo threshold/filter nếu thiếu thời gian.

## 4. File thực hành độc lập

```bash
python 01_index.py
python 02_basic.py
python 03_prompt.py
python 04_retrieval.py
python 05_hybrid.py
python 06_rerank.py
python 07_rewrite.py
python 13_inspect_db.py
python 14_advanced.py --mode all
python 10_chat.py --mode advanced
python 10_chat.py --mode grounded --question "GreenSave kỳ hạn 12 tháng lãi suất bao nhiêu?"
```

Mỗi script có `--help`. `quickstart.py` là pipeline ngắn có citation. `02_basic.py` so sánh LLM thuần, basic và cited; `03_prompt.py` mặc định câu ngoài tài liệu. `04_retrieval.py` in distance, similarity=1-distance, MMR, threshold minh họa và metadata filter. `05_hybrid.py` dùng BM25Retriever + EnsembleRetriever (RRF), không tự code thuật toán BM25. `06_rerank.py` mặc định LLM structured output, kiểm tra danh sách IDs; tùy chọn cross-encoder nếu đã cài `requirements-rerank.txt` và tải model trước giờ (không bắt buộc): `python 06_rerank.py --reranker cross --cross-model BAAI/bge-reranker-v2-m3`. Mặc định không tải model, local_files_only=True. `07_rewrite.py` giữ query gốc; `14_advanced.py` tích hợp và so sánh naive, grounded dense, advanced. `10_chat.py` hỏi đáp terminal từng lượt, không chat memory. Không gọi LLM judge mặc định.

Advanced = Rewrite → Hybrid (dense+BM25+RRF) cho cả query gốc và query mới → RRF dedup → Top-Fetch-K → LLM rerank → Top-K → grounded prompt → answer + citations. Cùng model và K khi so sánh. Không đảm bảo advanced luôn thắng. Lỗi reranker/rewrite phải hiển thị, không thay bằng kết quả giả. Source metadata gồm `source`, `page_number`, `section_id`, `chunk_id`, `start_index` (0-based trong text đã trích xuất). ID [S1] chỉ có giá trị trong một lần truy xuất. Nguồn cite và retrieved khác nhau; ID hợp lệ không đảm bảo câu trả lời đúng. `page_number=0` nghĩa TXT không có trang. Không có tọa độ highlight PDF. MMR, metadata filter, threshold là demo riêng, không gộp tất cả vào advanced một cách tùy tiện.

## 5. Evaluation (chạy trước buổi học)

```bash
# Retrieval-only, dense/MMR/BM25/hybrid. Embedding API vẫn được gọi.
python 09_evaluate.py --split dev
# Thêm LLM reranking và rewrite, phát sinh chi phí:
python 09_evaluate.py --split dev --include-llm
# Chốt tham số trên dev, rồi báo cáo held-out test:
python 09_evaluate.py --split test --include-llm
# Generation thực tế, mặc định 2 câu; --limit 0 là toàn bộ split, có phí:
python 16_evaluate_pipeline.py --split dev --include-llm --limit 2
```

File JSON/CSV trong `artifacts/` có fingerprint, timestamp, model, K, chunk size, số mẫu, kết quả và lỗi. Notebook đọc kết quả dev đầy đủ có cấu hình phù hợp nếu đã chạy trước; nếu chưa thì chỉ hiển thị đánh giá một câu demo thật. Các phương pháp dùng cùng grounded prompt khi đo generation để so retrieval. Gold VietTree gồm những đoạn bằng chứng đã đối chiếu PDF theo trang/điều khoản; một gold unit có thể có các đoạn thay thế tương đương. Hit@K có ít nhất một unit đúng, MRR@K nghịch đảo rank đầu tiên đúng, Evidence Coverage tỷ lệ unit tìm được. So khớp literal đã chuẩn hóa NFC, case và khoảng trắng, đúng vị trí; nếu span bị chia giữa 2 chunk hoặc có cách diễn đạt khác, có thể bị tính thấp. Đây là proxy bảo thủ, không phải toàn bộ semantic relevance. Ngoài phạm vi không tính vào mẫu số retrieval. Latency retrieval bao gồm query embedding/rerank/rewrite (nếu dùng), không gồm index; total latency gồm generation. Số lỗi được báo riêng, metric chỉ lấy lần chạy thành công, không bỏ qua errors khi so sánh.

`16_evaluate_pipeline.py` tạo file `_manual.csv` có cột correctness và faithfulness để trống. Giảng viên tự chấm 0/1: correctness = câu trả lời đầy đủ/đúng với gold (bao gồm điều kiện quan trọng); faithfulness = mọi mệnh đề được hỗ trợ bởi retrieved evidence, từ chối hợp lý nếu thiếu nguồn. Đọc JSON để xem các chunk. Có thể tính `pd.read_csv(...).groupby('method')[['correctness','faithfulness']].mean()` sau khi chấm. Citation validity/refusal rate báo riêng; refusal dùng câu chuẩn, có thể bỏ sót cách từ chối tương đương. Không bịa accuracy. Test không dùng để tune.

Ngoài giờ: `python 11_tune_threshold.py` (gate cosine trên dev rồi test; cost FP=2/FN=1 chỉ minh họa), `python 12_chunk_experiments.py --sizes 400 800 --overlap 100` (tạo index khác, có phí embedding). Không chạy trong 55 phút. Không triển khai mới Corrective/LangGraph, HyDE, GraphRAG, incremental sync, API hoặc UI. Các phần đó thuộc project v2 cũ, không cần chạy hay gộp vào v3. Bản v3 là bản độc lập, không ghi đè bản cũ.

## 6. Cấu trúc và nguồn tham khảo

- `Naive_to_Advanced_RAG.ipynb`: notebook chính; `00_prepare.py`, `quickstart.py`, `01`–`07`, `09`–`14`, `16`: script giảng/demos; số file cố ý giữ theo v2 để dễ đối chiếu.
- `src/config.py`, `indexing.py`: config/index; `utils.py`, `display.py`: ID, citations, metrics; `generation.py`, `retrieval.py`, `pipeline.py`: LCEL, retrieval/rerank, pipeline; `evaluation.py`, `cli.py`: benchmark/CLI.
- `data/`: 2 corpora và gold riêng; `docs/`: giáo án, câu hỏi, kiểm thử; `tests/`: unit và integration fake embeddings; `artifacts/`: output thật khi chạy.

API tham khảo: https://reference.langchain.com/python/langchain-chroma/vectorstores/Chroma ; https://reference.langchain.com/python/langchain-classic/retrievers/ensemble/EnsembleRetriever ; https://reference.langchain.com/python/langchain-community/retrievers/bm25/BM25Retriever ; https://cookbook.chromadb.dev/core/configuration/ ; https://docs.langchain.com/oss/python/integrations/chat/openai .

## 7. Trạng thái kiểm thử và khắc phục lỗi

Đã kiểm tra 50 trang PDF, gold spans, ID/citation/metrics, compile và cấu trúc notebook. Không có package LangChain/ChromaDB trong môi trường soạn thảo; pip không tìm được bản phân phối. Chưa chạy embedding, retrieval, LLM, reranker hay notebook end-to-end; integration test bỏ qua. Trước giờ giảng, cần thực hiện `00_prepare.py`, `quickstart.py`, `python -m pytest -q`, `14_advanced.py --mode all` bằng API key thật. Xem `docs/TEST_STATUS.md`. Không tuyên bố production-ready.

Lỗi key: kiểm tra `.env`/kernel; 401: key/quyền; 429: quota hoặc rate limit; model not found: đổi `OPENAI_CHAT_MODEL`; import error: kiểm tra kernel và `pip check`; lỗi Chroma config: không dùng collection L2, giữ DB cũ và đặt `RAG_CHROMA_DIR` mới nếu cần. Không chạy đồng thời indexing từ nhiều process. Nếu PDF scan, loader không có text: cần OCR riêng. Nếu câu trả lời không đúng, xem nguồn trước khi đổi prompt; không cố ép kết quả.
