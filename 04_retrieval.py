from src.cli import parser, init, question
from src.display import show_docs
from src.retrieval import mmr, cosine_filter
if __name__ == '__main__':
    p=parser('Top-K, cosine distance, MMR, metadata filtering, threshold')
    p.add_argument('--threshold',type=float,default=0.35); p.add_argument('--section'); p.add_argument('--source')
    args=p.parse_args(); lab=init(args); q=question(args,lab)
    print('Cosine distance and similarity (not answer probability):')
    for d,dist in lab.store.similarity_search_with_score(q,k=lab.cfg.k):
        print(f'{dist:.4f} / {1-dist:.4f}',d.metadata['page_number'],d.page_content[:100])
    print('K=1:'); show_docs(lab.store.similarity_search(q,k=1))
    print('MMR:'); show_docs(mmr(lab.store,q,lab.cfg.k,lab.cfg.fetch_k))
    print('Threshold (illustrative, not tuned):'); show_docs(cosine_filter(lab.store,q,lab.cfg.k,args.threshold))
    filt = {'section_id':args.section} if args.section else {'source':args.source} if args.source else ({'section_id':'VT-TG-02'} if lab.cfg.profile=='viettree' else {'source':'json.txt'})
    print('Metadata filter:',filt); show_docs(lab.store.similarity_search(q,k=lab.cfg.k,filter=filt))
