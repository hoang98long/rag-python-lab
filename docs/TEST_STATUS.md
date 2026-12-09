# Kiểm thử tại thời điểm bàn giao

- Python môi trường soạn thảo: 3.13.5; mục tiêu chạy lớp: Python 3.11.
- `python -m pytest -q`: 6 passed, 1 skipped (integration module thiếu LangChain/ChromaDB).
- `python -m compileall -q .`: PASS.
- `nbformat.validate` và compile từng code cell: PASS, 24 cell, chưa chạy cell API.
- PDF: 50 trang, lớp văn bản, toàn bộ gold spans VietTree đối chiếu bằng pypdf, giữ nguyên 18 câu Python cũ và kiểm tra các span gốc.
- Không chạy OpenAI API (không có key), không kiểm thử runtime ChromaDB/LangChain/LLM reranker, không có benchmark thật. Thử pip dry-run không tìm được bản phân phối langchain-core trong môi trường này. Dải dependency cần được resolve trên máy thật.
- Test integration dùng fake embeddings, không được coi là benchmark semantic; chạy lại sau cài requirements.

Trước giờ: cài bằng Python 3.11; pip check; pytest; 00_prepare; quickstart; notebook từng cell; 14_advanced; benchmark dev. Lưu output/versions thực tế. Không điền số liệu chưa chạy.
