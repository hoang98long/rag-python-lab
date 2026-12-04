# Trạng thái kiểm thử phiên bản ChromaDB + OpenAI

- Compileall toàn bộ Python: thành công.
- Unit test pure Python: 3 passed.
- Bộ test tích hợp LangChain/Chroma: skipped (1 module; môi trường thiếu package, pip không tìm được bản phân phối). Bổ sung test mở lại DB, không embedding lại, isolation theo chunk/model, cosine và metadata filter. Chưa chạy runtime các test này.
- Chưa kiểm thử OpenAI API (không có key), ChromaDB thực tế, LangGraph hoặc Cross-Encoder; không có benchmark thực tế được tuyên bố.
- Đã đối chiếu constructor Chroma, collection_configuration và cosine distance với tài liệu: https://reference.langchain.com/python/langchain-chroma/vectorstores/Chroma và https://cookbook.chromadb.dev/core/collections/.
- Chọn gpt-5.4-mini thay cho gpt-4.1-mini đã được đánh dấu deprecated: https://developers.openai.com/api/docs/models/gpt-4.1-mini và https://developers.openai.com/api/docs/models/gpt-5.4-mini. Có thể đổi model trong .env.
- Giữ 5 tài liệu và 18 câu hỏi của lab cũ. Không kèm API key hay DB sinh sẵn.
- Trước buổi học: Python 3.11, pip install -r requirements.txt, pip check, pytest -q (cần không có skip do thiếu package), chạy 01_index.py hai lần (lần 2 added=0), 13_inspect_db.py, 00_prepare.py, quickstart.py và các demo. Sau khi thành công có thể khóa phiên bản bằng pip freeze > requirements-lock.txt.
