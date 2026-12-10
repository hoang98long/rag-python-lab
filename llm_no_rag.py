# -*- coding: utf-8 -*-
"""Hỏi đáp bằng LLM không RAG (baseline so sánh với rag_faiss.py).
Chạy từ thư mục chứa .env: python llm_no_rag.py
Cài đặt nếu cần: python -m pip install langchain-core langchain-openai python-dotenv
"""

import os
from time import perf_counter
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def main():
    # 1. Cấu hình giống phiên bản RAG
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Chưa tìm thấy OPENAI_API_KEY trong .env")

    LLM_MODEL = os.getenv("OPENAI_MODEL") or "gpt-5.4-mini"

    # 2. Prompt tiếng Việt (không cung cấp context từ tài liệu)
    template = """Bạn là trợ lý hỏi đáp bằng tiếng Việt.
Hãy trả lời rõ ràng, ngắn gọn dựa trên kiến thức sẵn có của bạn.
Nếu không biết hoặc không chắc chắn, hãy nói rõ.
Không bịa đặt thông tin hoặc nguồn trích dẫn."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", template),
        ("human", "Câu hỏi: {question}"),
    ])

    # 3. Khởi tạo LLM và chain (LCEL)
    llm = ChatOpenAI(model=LLM_MODEL)
    llm_chain = prompt | llm | StrOutputParser()
    print(f"LLM không RAG đã sẵn sàng. Model: {LLM_MODEL}")

    # 4. Hỏi đáp độc lập, không truy xuất tài liệu hoặc lưu lịch sử
    while True:
        question = input("\nNhập câu hỏi (exit để thoát): ").strip()
        if question.lower() in {"exit", "quit", "thoát"}:
            break
        if not question:
            continue

        start = perf_counter()
        answer = llm_chain.invoke({"question": question})
        elapsed = perf_counter() - start
        print("\nTrả lời:\n", answer)
        print(f"\nThời gian phản hồi: {elapsed:.2f} giây")


if __name__ == "__main__":
    main()
