from src.cli import parser, init, question
from src.generation import rewrite
from src.retrieval import rewritten_pool
from src.display import show_docs
if __name__ == '__main__':
    args=parser('Query rewriting: original + rewritten query').parse_args(); lab=init(args); q=question(args,lab,'multi')
    new= rewrite(lab.llm,q); print('Original:',q,'\nRewritten:',new)
    print('Original hybrid:'); show_docs(lab.hybrid.invoke(q)[:lab.cfg.k])
    print('Fused:'); show_docs(rewritten_pool(lab.hybrid,q,new,lab.cfg.fetch_k)[:lab.cfg.k])
