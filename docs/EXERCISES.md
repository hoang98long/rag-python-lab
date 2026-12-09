# Bài tập ngắn và câu hỏi tương tác

1. In Document, metadata và 2 chunk. Đổi chunk size trong bài thực nghiệm ngoài giờ. Giải thích vì sao overlap không bảo đảm đúng N ký tự. Đáp án: splitter ưu tiên ranh giới văn bản; overlap chỉ là mục tiêu.
2. So LLM thuần và Naive trên cùng model/câu hỏi. RAG có train lại LLM? Không, thêm context khi inference.
3. In vector và số chiều. Vì sao dùng cùng embedding model? Để query/document ở cùng không gian; cùng dimension chưa đủ.
4. In citation ID, trang và đoạn trích. Có thể nhờ LLM tự đoán số trang? Không, metadata phải đi cùng chunk. ID hợp lệ không chứng minh faithfulness.
5. Thử prompt basic/grounded trên câu ngoài tài liệu. Nếu Naive vẫn đúng hoặc cùng từ chối, ghi kết quả thật, không buộc baseline sai.
6. Thử K=1, K=5 và MMR. Tăng K luôn tốt? Không, nhiễu và chi phí tăng. MMR cân bằng liên quan/đa dạng.
7. Tìm mã VT-TT-05 với dense/BM25/hybrid. Tại sao RRF không cộng score? Vì mỗi retriever có thang điểm khác nhau.
8. In cùng candidate pool trước/sau rerank. Rerank có tìm lại chunk không có trong pool? Không.
9. Rewrite một câu giữ số, ngày, điều kiện. Có thể làm giảm chất lượng? Có, vì vậy giữ query gốc.
10. Đánh giá dev trên cùng K, model; chấm 2 câu theo gold/evidence. Advanced luôn tốt hơn? Không, phải đo cả chất lượng và latency.

Nộp notebook output thật, bảng retrieval và nhận xét. Không nộp API key. Có thể nộp trạng thái chưa chạy nếu không có key, không giả lập kết quả.
