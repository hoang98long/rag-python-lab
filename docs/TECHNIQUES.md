# Các kỹ thuật tối ưu RAG

- Recursive chunking: chia ưu tiên ranh giới đoạn/câu, size tính theo ký tự trong lab, overlap là mục tiêu không bảo đảm đúng số ký tự ở mọi ranh giới. Production có thể chia theo token, heading, semantic boundary, parent-child.
- ChromaDB: persistent local vector store, mỗi collection tách theo corpus/config/model. HNSW cosine distance nhỏ hơn tốt hơn; lab đổi về similarity = 1 - distance. Metadata filter dạng dict. Không gọi lại embedding tài liệu đã lưu, nhưng vẫn embedding câu hỏi.
- Dense retrieval: cosine vector cùng model, không phải xác suất. BM25: từ khóa, term frequency, IDF, độ dài; tokenize đơn giản theo Unicode trong lab, tiếng Việt có thể dùng word segmentation tốt hơn.
- MMR: chọn ứng viên cân bằng relevance và novelty, lambda=1 thiên relevance, lambda=0 thiên đa dạng; không phải cross-encoder.
- Hybrid RRF: score(d) = sum_i w_i/(60+rank_i(d)). Rank từ 1, không góp điểm nếu vắng. Không cộng trực tiếp cosine và BM25 vì khác thang đo.
- Rerank: retrieve nhiều ứng viên rồi xếp lại. LLM reranking trả thứ tự ID, không có điểm số. Cross-encoder đọc cặp query/chunk cùng nhau, model BAAI/bge-reranker-v2-m3 đa ngôn ngữ; không coi logit là xác suất. Không khôi phục được tài liệu chưa được retrieve. Có thêm latency/compute.
- Prompt: role, scope, context, question, output format, refusal và citations. Context là dữ liệu, không phải lệnh. Không bảo đảm chống injection/hallucination; kiểm tra ID chỉ là kiểm tra cú pháp, cần xác minh bằng chứng thủ công.
- Query rewriting: diễn đạt lại để retrieve tốt hơn; Multi-query tạo truy vấn bổ sung, giữ cả truy vấn gốc và fuse. HyDE tạo đáp án giả định chỉ để embedding tìm kiếm, không sử dụng như bằng chứng. Query decomposition chia câu hỏi nhiều vế.
- Contextual compression: trích phần liên quan, tránh bỏ mất dữ kiện. Parent-child: tìm đoạn nhỏ nhưng lấy đoạn cha rộng hơn. Metadata filtering: giới hạn nguồn, quyền truy cập phải thực thi phía hệ thống (không chỉ prompt).
- Corrective RAG: đánh giá bằng chứng, sửa truy vấn hoặc đổi nguồn; lab giới hạn một lần rewrite, rồi refuse, không có external search.
- Self-RAG: mô hình học cơ chế quyết định retrieval và phản tư về kết quả; không đồng nhất với prompt tự kiểm tra.
- Agentic RAG: agent chọn công cụ, truy vấn và số bước; kiểm soát vòng lặp, chi phí, quyền truy cập. Adaptive RAG: định tuyến giữa không retrieval, một bước hoặc nhiều bước theo độ phức tạp.
- GraphRAG: khai thác quan hệ thực thể/đồ thị và có thể tổng hợp theo cộng đồng; phù hợp câu hỏi quan hệ/tổng quan, chi phí indexing cao hơn. Long-context: có thể đưa tài liệu nhỏ trực tiếp vào context; không phải RAG nếu không retrieval.
- Đánh giá: Hit@K, MRR và Recall@K ở cấp tài liệu gốc, Evidence Coverage kiểm tra cụm từ trong từng chunk; không phải độ đúng đáp án. Đo answer correctness, faithfulness, citation support, refusal, latency và token cost riêng. Chọn tham số dev, test độc lập; không lấy số liệu nhỏ làm kết luận production.

## Nguồn tham khảo
- LangChain RAG: https://docs.langchain.com/oss/python/langchain/rag
- LangChain Chroma vector store: https://reference.langchain.com/python/langchain-chroma/vectorstores/Chroma
- BM25: https://reference.langchain.com/python/langchain-community/retrievers/bm25/BM25Retriever
- Agentic RAG LangGraph: https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_agentic_rag/
- Reranker: https://huggingface.co/BAAI/bge-reranker-v2-m3
