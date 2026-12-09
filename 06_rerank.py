from src.cli import parser, init, question
from src.display import show_docs
from src.retrieval import rerank, cross_rerank
if __name__ == '__main__':
    p=parser('Rerank the same candidate pool'); p.add_argument('--reranker',choices=['llm','cross'],default='llm')
    p.add_argument('--cross-model',default='BAAI/bge-reranker-v2-m3'); args=p.parse_args(); lab=init(args); q=question(args,lab,'multi')
    pool=lab.hybrid.invoke(q)[:lab.cfg.fetch_k]; print('Before:',len(pool)); show_docs(pool[:lab.cfg.k])
    if args.reranker=='cross':
        from sentence_transformers import CrossEncoder
        model=CrossEncoder(args.cross_model,local_files_only=True)
        ranked=cross_rerank(model,q,pool,lab.cfg.k)
    else: ranked=rerank(lab.llm,q,pool,lab.cfg.k)
    print('After:'); show_docs(ranked)
