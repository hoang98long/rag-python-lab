"""Compare chunk sizes and top-k on dev only. Uses persistent Chroma collections."""
import json
from statistics import mean
from src.models import ROOT
from src.retrieval import Index
from src.algorithms import retrieval_metrics
from src.lab import save


def main():
    rows=json.loads((ROOT/'data'/'eval'/'dev.json').read_text(encoding='utf-8'))
    results=[]
    for size,overlap in [(200,0),(200,40),(350,60),(500,80)]:
        idx=Index(size,overlap)
        for k in (1,3,5):
            scores=[]
            for r in rows:
                if not r['docs']: continue
                docs=[d for d,_ in idx.dense(r['question'],k)]
                scores.append(retrieval_metrics(r['docs'],[d.metadata['source'] for d in docs],r['evidence'],[d.page_content for d in docs]))
            result={'size':size,'overlap':overlap,'k':k,'chunks':len(idx.chunks),**{m:mean(s[m] for s in scores) for m in scores[0]}}
            print(result); results.append(result)
    save('chunk_experiments_dev.json',results)

if __name__=='__main__': main()
