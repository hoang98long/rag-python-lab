import argparse
import json
import time
from statistics import mean
from .models import ROOT, chat_model
from .retrieval import Index, key
from .generation import answer, baseline, citation_check, rerank, rewrite, multi_query
from .algorithms import retrieval_metrics

DEFAULT_QUESTION='Làm thế nào tạo và kích hoạt môi trường ảo Python trên Windows CMD?'
OUTSIDE='SQLite sử dụng bao nhiêu GPU để fine-tune?'


def show(docs, scores=None):
    for i,d in enumerate(docs,1):
        score='' if scores is None or scores[i-1] is None else f' score={scores[i-1]:.4f}'
        print(f'{i}. [{key(d)}] {d.metadata["source"]}{score}\n   {d.page_content[:400]}')


def save(name, obj):
    path=ROOT/'artifacts'/name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',path)


def evaluate(index,llm,a):
    questions=json.loads((ROOT/'data'/'eval'/f'{a.split}.json').read_text(encoding='utf-8'))
    methods=['dense','bm25','mmr','hybrid']+(['rerank'] if a.include_rerank else [])
    results={}
    for method in methods:
        rows=[]
        for item in questions:
            if not item['docs']:
                continue # retrieval relevance labels are only defined for in-scope questions
            q=item['question']; start=time.perf_counter()
            if method=='dense': docs=[d for d,_ in index.dense(q,a.k)]
            elif method=='bm25': docs=index.sparse(q,a.k)
            elif method=='mmr': docs=index.mmr(q,a.k,a.fetch_k)
            elif method=='hybrid': docs=[d for d,_ in index.hybrid(q,a.k,a.fetch_k)]
            else:
                candidates=[d for d,_ in index.hybrid(q,a.fetch_k,a.fetch_k)]
                docs=[d for d,_ in rerank(q,candidates,llm,a.reranker,a.k)]
            metrics=retrieval_metrics(item['docs'],[d.metadata['source'] for d in docs],item['evidence'],[d.page_content for d in docs])
            rows.append({'id':item['id'],**metrics,'latency_s':time.perf_counter()-start,'chunks':[key(d) for d in docs]})
        summary={metric:mean(r[metric] for r in rows) for metric in ('hit','mrr','recall','evidence','latency_s')}
        results[method]={'summary':summary,'queries':rows}
        print(method, {k:round(v,4) for k,v in summary.items()})
    # Outside-scope gate is separate; threshold applies only to cosine scores.
    if a.threshold is not None:
        gate=[]
        for item in questions:
            matches=index.dense(item['question'],a.k,threshold=a.threshold)
            gate.append({'id':item['id'],'in_scope':bool(item['docs']),'accepted':bool(matches)})
        results['threshold_gate']={'threshold':a.threshold,'rows':gate,'accuracy':mean(r['in_scope']==r['accepted'] for r in gate),'fp':sum(not r['in_scope'] and r['accepted'] for r in gate),'fn':sum(r['in_scope'] and not r['accepted'] for r in gate)}
    save(f'evaluation_{a.split}.json',{'k':a.k,'chunk_size':a.size,'overlap':a.overlap,'embedding':index.namespace,'results':results})


def main(stage=None):
    p=argparse.ArgumentParser(description='LangChain RAG practical lab')
    if stage is None: p.add_argument('stage',choices=['index','basic','prompt','retrieval','hybrid','rerank','rewrite','corrective','evaluate','chat','prepare'])
    p.add_argument('--question',default=DEFAULT_QUESTION); p.add_argument('--size',type=int,default=350); p.add_argument('--overlap',type=int,default=60)
    p.add_argument('--k',type=int,default=3); p.add_argument('--fetch-k',type=int,default=10); p.add_argument('--threshold',type=float)
    p.add_argument('--source',default='venv.txt'); p.add_argument('--reranker',choices=['llm','cross'],default='llm'); p.add_argument('--include-rerank',action='store_true'); p.add_argument('--split',choices=['dev','test'],default='dev')
    p.add_argument('--folder',default=str(ROOT/'data'/'raw'))
    a=p.parse_args(); stage=stage or a.stage
    if a.k<1 or a.fetch_k<a.k or not 0<=a.overlap<a.size: p.error('Require 1 <= k <= fetch-k and 0 <= overlap < size')
    if a.threshold is not None and not -1<=a.threshold<=1: p.error('Cosine threshold must be in [-1, 1]')
    q=a.question
    index=Index(a.size,a.overlap,a.folder)
    print(f'ChromaDB: {index.db_dir} | collection={index.collection_name} | stored={index.stored_count} | added={index.added_count}')
    if stage=='index':
        print(f'{len(index.docs)} documents/pages -> {len(index.chunks)} chunks; size in characters')
        show(index.chunks[:5]); save('chunks.json',[{'metadata':d.metadata,'text':d.page_content} for d in index.chunks]); return
    if stage=='prepare':
        print('Index ready. Existing document vectors are reused.')
        llm=chat_model()
        print('Embedding query:',len(index.embedding.embed_query(q)))
        print('LLM check:',baseline('Chỉ trả lời OK',llm)); return
    llm=chat_model() if stage in ('basic','prompt','rerank','rewrite','corrective','chat') or (stage=='evaluate' and a.include_rerank) else None
    if stage=='basic':
        for question in [q,OUTSIDE]:
            docs=[d for d,_ in index.dense(question,a.k)]
            print('\nQUESTION:',question,'\nNO RAG:',baseline(question,llm),'\nBASIC RAG:',answer(question,docs,llm,False)); show(docs)
    elif stage=='prompt':
        rows=[]
        for question in [q,OUTSIDE]:
            pairs=index.dense(question,a.k,threshold=a.threshold)
            docs=[d for d,_ in pairs]; print('\nQUESTION:',question); show(docs,[s for _,s in pairs])
            weak=answer(question,docs,llm,False); strong=answer(question,docs,llm,True)
            check=citation_check(strong,docs) if llm is not None else None
            print('BASIC:',weak,'\nGROUNDED:',strong,'\nCITATION ID CHECK:',check)
            rows.append({'question':question,'basic':weak,'grounded':strong,'citation_check':check,'chunks':[key(d) for d in docs]})
        save('prompt_comparison.json',rows)
    elif stage=='retrieval':
        print('COSINE:'); pairs=index.dense(q,a.k,threshold=a.threshold); show([d for d,_ in pairs],[s for _,s in pairs])
        print('MMR:'); show(index.mmr(q,a.k,a.fetch_k))
        print('METADATA FILTER:',a.source); pairs=index.dense(q,a.k,source=a.source); show([d for d,_ in pairs],[s for _,s in pairs])
    elif stage=='hybrid':
        print('DENSE:'); show([d for d,_ in index.dense(q,a.k)])
        print('BM25:'); show(index.sparse(q,a.k))
        print('HYBRID RRF:'); pairs=index.hybrid(q,a.k,a.fetch_k); show([d for d,_ in pairs],[s for _,s in pairs])
    elif stage=='rerank':
        candidates=[d for d,_ in index.hybrid(q,a.fetch_k,a.fetch_k)]
        print('BEFORE:'); show(candidates)
        ranked=rerank(q,candidates,llm,a.reranker,a.k); print('AFTER:'); show([d for d,_ in ranked],[s for _,s in ranked]); print(answer(q,[d for d,_ in ranked],llm))
    elif stage=='rewrite':
        original=[d for d,_ in index.dense(q,a.k)]; print('ORIGINAL:',q); show(original)
        rewritten=rewrite(q,llm); print('REWRITTEN:',rewritten); show([d for d,_ in index.dense(rewritten,a.k)])
        queries,docs=multi_query(q,index,llm,a.k); print('MULTI:',queries); show(docs); print(answer(q,docs,llm))
    elif stage=='corrective':
        from .workflow import build_graph
        if llm is None: raise RuntimeError('Corrective workflow requires a real LLM')
        graph=build_graph(index,llm,a.k)
        for question in [q,OUTSIDE]:
            state=graph.invoke({'question':question,'query':question,'attempts':0,'trace':[]},config={'recursion_limit':15})
            print(question,state['trace'],state['answer'],sep='\n')
    elif stage=='evaluate': evaluate(index,llm,a)
    elif stage=='chat':
        while True:
            try: question=input('Question (exit to quit): ').strip()
            except (EOFError,KeyboardInterrupt): break
            if question.lower()=='exit': break
            if not question: continue
            docs=[d for d,_ in index.hybrid(question,a.k,a.fetch_k)]; print(answer(question,docs,llm)); show(docs)
