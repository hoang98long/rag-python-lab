"""Shared CLI pipeline; the notebook also shows the core steps explicitly."""
from time import perf_counter
from .config import require_key
from .indexing import load_pages, split_pages, open_index
from .generation import BASIC, CITED, GROUNDED, generate, rewrite
from .retrieval import make_search, mmr, rerank, rewritten_pool


class Lab:
    def __init__(self, cfg):
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        require_key()
        self.cfg = cfg
        self.pages = load_pages(cfg)
        self.chunks = split_pages(self.pages, cfg)
        self.embeddings = OpenAIEmbeddings(model=cfg.embed_model, max_retries=2)
        self.store, self.info = open_index(cfg, self.chunks, self.embeddings)
        self.llm = ChatOpenAI(model=cfg.chat_model, temperature=0, timeout=60, max_retries=2)
        self.dense, self.bm25, self.hybrid = make_search(self.store, self.chunks, cfg.fetch_k)

    def retrieve(self, q, method='dense'):
        k, fetch = self.cfg.k, self.cfg.fetch_k
        trace = {'query': q, 'method': method}
        if method == 'dense':
            docs = self.store.similarity_search(q, k=k)
        elif method == 'mmr':
            docs = mmr(self.store, q, k, fetch)
        elif method == 'bm25':
            docs = self.bm25.invoke(q)[:k]
        elif method == 'hybrid':
            docs = self.hybrid.invoke(q)[:k]
        elif method == 'rerank':
            pool = self.hybrid.invoke(q)[:fetch]
            docs = rerank(self.llm, q, pool, k)
            trace['pool_ids'] = [d.metadata['chunk_id'] for d in pool]
        elif method == 'advanced':
            new_q = rewrite(self.llm, q)
            pool = rewritten_pool(self.hybrid, q, new_q, fetch)
            docs = rerank(self.llm, q, pool, k)
            trace.update(rewritten_query=new_q, pool_ids=[d.metadata['chunk_id'] for d in pool])
        else:
            raise ValueError(f'Method không hỗ trợ: {method}')
        return docs, trace

    def ask(self, q, mode='naive'):
        start = perf_counter()
        method, prompt = {'naive': ('dense', BASIC), 'cited': ('dense', CITED),
                          'grounded': ('dense', GROUNDED), 'advanced': ('advanced', GROUNDED)}[mode]
        docs, trace = self.retrieve(q, method)
        answer, citations = generate(self.llm, q, docs, prompt, with_ids=mode != 'naive')
        return dict(answer=answer, mode=mode, trace=trace,
                    latency_ms=round((perf_counter()-start)*1000, 1), **citations)
