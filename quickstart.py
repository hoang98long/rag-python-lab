"""Minimal complete RAG, with citations. Open this first for live coding."""
from src.config import config, require_key
from src.indexing import load_pages, label_chunks, open_index
from src.generation import GROUNDED
from src.utils import format_context, citation_report
from src.display import show_answer
from src.cli import parser

def main():
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain_core.output_parsers import StrOutputParser
    args = parser(__doc__).parse_args()
    cfg = config(args.profile,k=args.k,fetch_k=args.fetch_k)
    require_key()
    pages = load_pages(cfg)
    splitter = RecursiveCharacterTextSplitter(chunk_size=cfg.chunk_size,chunk_overlap=cfg.overlap,add_start_index=True)
    chunks = label_chunks(splitter.split_documents(pages),cfg)
    embeddings = OpenAIEmbeddings(model=cfg.embed_model)
    store, info = open_index(cfg,chunks,embeddings)
    print(info)
    q = args.question or ('GreenSave 12 tháng lãi suất bao nhiêu?' if cfg.profile=='viettree' else 'Khối finally dùng để làm gì?')
    docs = store.similarity_search(q,k=cfg.k)
    llm = ChatOpenAI(model=cfg.chat_model,temperature=0)
    answer = (GROUNDED | llm | StrOutputParser()).invoke({'context':format_context(docs),'question':q})
    show_answer(answer,citation_report(answer,docs))

if __name__ == '__main__': main()
