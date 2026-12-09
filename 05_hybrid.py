from src.cli import parser, init, question
from src.display import show_docs
if __name__ == '__main__':
    args=parser('Dense, BM25 and Hybrid RRF').parse_args(); lab=init(args); q=question(args,lab,'keyword')
    for name in ['dense','bm25','hybrid']:
        print('\n',name); docs,_=lab.retrieve(q,name); show_docs(docs)
