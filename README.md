# Retrieval-Augmented Generation (RAG)

Xây dựng hệ thống hỏi đáp dựa trên tài liệu sử dụng LangChain, OpenAI API và ChromaDB. Project triển khai Naive RAG, Advanced RAG và so sánh kết quả với LLM không sử dụng RAG.

## 1. Yêu cầu môi trường

- Python 3.11
- Git, Jupyter Notebook hoặc JupyterLab
- OpenAI API key và kết nối Internet

## 2. Cài đặt

Clone repository:

```bash
git clone <repository-url>
cd <repository-folder>
```

Thay `<repository-url>` và `<repository-folder>` bằng URL và tên thư mục thực tế.

Tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt môi trường:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Cài đặt JupyterLab:

```bash
python -m pip install --upgrade pip
python -m pip install jupyterlab ipykernel
```

## 3. Cấu hình API key và dữ liệu

Tạo file `.env` tại thư mục gốc của project:

```env
OPENAI_API_KEY=your_openai_api_key
```

Có thể tạo API key tại https://platform.openai.com/api-keys. Không commit file `.env` lên Git.

Đặt tài liệu PDF, TXT hoặc MD vào thư mục `data/viettree/raw/`, hoặc sửa `DATA_PATH` trong notebook để sử dụng tài liệu khác. PDF cần có lớp văn bản; nếu là bản scan, cần OCR trước.

Cấu trúc thư mục tối thiểu:

```text
project/
├── RAG_Practice.ipynb
├── README.md
├── .env
├── data/
│   └── viettree/
│       └── raw/
│           └── document.pdf
└── chroma_db/          # Tự tạo khi lập chỉ mục
```

## 4. Chạy chương trình

Tại thư mục gốc của project, chạy:

```bash
jupyter lab
```

1. Mở `RAG_Practice.ipynb` và chọn kernel thuộc môi trường Python vừa tạo.
2. Tại phần **0. Cài đặt thư viện**, bỏ dấu `#` trước hai lệnh `%pip` và chạy cell để cài đặt dependencies (chỉ cần thực hiện khi chưa cài). Khởi động lại kernel sau khi cài đặt.
3. Kiểm tra cấu hình ở phần **1. Khai báo cấu hình và khởi tạo model**.
4. Chạy các cell lần lượt từ trên xuống (Run All sau khi đã cài đặt thư viện).
5. Quan sát kết quả truy xuất, câu trả lời, trích dẫn nguồn và thời gian xử lý.

ChromaDB lưu vector trên ổ đĩa và tái sử dụng index khi dữ liệu và cấu hình lập chỉ mục không thay đổi.

## 5. Cấu hình chính

Các tham số được khai báo ở đầu notebook:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `DATA_PATH` | `data/viettree/raw` | Đường dẫn tài liệu |
| `DB_PATH` | `chroma_db/notebook` | Thư mục lưu vector database |
| `CHAT_MODEL` | `gpt-4.1-mini` | Mô hình sinh câu trả lời |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Mô hình embedding |
| `CHUNK_SIZE` | `800` | Kích thước chunk (ký tự) |
| `CHUNK_OVERLAP` | `150` | Độ chồng lấn chunk (ký tự) |
| `TOP_K` | `5` | Số chunk cuối cùng |
| `FETCH_K` | `20` | Số ứng viên truy xuất |
| `QUESTION` | Câu hỏi mẫu | Câu hỏi cần xử lý |

Để thử nghiệm với dữ liệu khác, thay `DATA_PATH`, `QUESTION`, `SEARCH_QUESTION` và `OUTSIDE_QUESTION`, sau đó chạy lại notebook từ phần cấu hình. Nếu cần đánh giá trên dữ liệu mới, cập nhật bộ nhãn `GOLD` và `EVAL_SOURCE` tương ứng.

## 6. Quy trình xử lý

**Indexing:**

```text
Document Loading → Chunking → Embedding → ChromaDB
```

**Naive RAG:**

```text
Question → Query Embedding → Dense Search → Top-K Chunks
         → Context + Prompt → LLM → Answer
```

**Advanced RAG:**

```text
Question → Query Rewriting (giữ cả truy vấn gốc)
         → Hybrid Search (Dense + BM25) → RRF Fusion
         → Reranking → Top-K Chunks → Grounded Prompt
         → LLM → Answer + Citations
```

Notebook cũng hỗ trợ Similarity Threshold, MMR, Metadata Filtering, Prompt Engineering và đánh giá retrieval.

## 7. Đánh giá (tùy chọn)

Bật các tham số sau ở đầu notebook khi cần:

```python
RUN_BENCHMARK = True
RUN_LLM_BENCHMARK = True
RUN_ANSWER_JUDGE = True
```

Các tùy chọn này mặc định là `False` để hạn chế chi phí API. Chỉ bật những phần cần sử dụng. Các chỉ số đánh giá gồm Hit@K, MRR@K, Evidence Coverage, Correctness, Faithfulness và Latency; cần có nhãn tham chiếu phù hợp với tài liệu và câu hỏi.

## 8. Lưu ý

- ChromaDB chạy local nhưng embedding và LLM sử dụng OpenAI API, vì vậy hệ thống không hoạt động hoàn toàn offline.
- Chỉ sử dụng tài liệu được phép gửi đến API bên ngoài. Các lượt gọi API có thể phát sinh chi phí.
- Nên thêm `.env`, `.venv/`, `chroma_db/` và `.ipynb_checkpoints/` vào `.gitignore`.
