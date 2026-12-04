"""Choose a dense cosine gate on dev; evaluate frozen gate on test."""
import argparse
import json
import math
from src.models import ROOT
from src.retrieval import Index
from src.lab import save


def main():
    p=argparse.ArgumentParser(); p.add_argument('--cost-fp',type=float,default=2); p.add_argument('--cost-fn',type=float,default=1); p.add_argument('--size',type=int,default=350); p.add_argument('--overlap',type=int,default=60); a=p.parse_args()
    if min(a.cost_fp,a.cost_fn)<0 or a.cost_fp+a.cost_fn<=0: p.error('nonnegative costs, at least one positive')
    idx=Index(a.size,a.overlap)
    def collect(split):
        rows=json.loads((ROOT/'data'/'eval'/f'{split}.json').read_text(encoding='utf-8'))
        return [{'id':r['id'],'score':idx.dense(r['question'],1)[0][1],'in_scope':bool(r['docs'])} for r in rows]
    def measure(rows,t):
        fp=sum(not r['in_scope'] and r['score']>=t for r in rows); fn=sum(r['in_scope'] and r['score']<t for r in rows)
        return {'threshold':t,'fp':fp,'fn':fn,'cost':a.cost_fp*fp+a.cost_fn*fn}
    dev=collect('dev'); thresholds=sorted({-1.0,*(r['score'] for r in dev),math.nextafter(max(r['score'] for r in dev),math.inf)})
    # > max observed permits rejecting all dev examples; may be >1 for exact score 1.
    best=min((measure(dev,t) for t in thresholds),key=lambda r:(r['cost'],r['fn'],r['threshold']))
    test=collect('test'); result={'dev':best,'test':measure(test,best['threshold']),'dev_scores':dev,'test_scores':test,'cost_fp':a.cost_fp,'cost_fn':a.cost_fn}
    print(result); save('threshold_tuning.json',result)

if __name__=='__main__': main()
