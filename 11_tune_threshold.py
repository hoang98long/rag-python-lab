"""Optional: tune cosine gate on dev only, then report on held-out test."""
from src.cli import parser, init
from src.evaluation import load_gold
import pandas as pd


def scores(lab, split):
    return [(bool(row['evidence']), max((1-d for _,d in lab.store.similarity_search_with_score(row['question'],k=lab.cfg.k)),default=-1))
            for row in load_gold(lab.cfg,split)]


def assess(rows, threshold):
    fp=sum(not scope and score>=threshold for scope,score in rows)
    fn=sum(scope and score<threshold for scope,score in rows)
    return dict(threshold=threshold,FP=fp,FN=fn,cost=2*fp+fn)

if __name__=='__main__':
    args=parser(__doc__,question=False).parse_args(); lab=init(args)
    dev=scores(lab,'dev')
    thresholds=sorted({-1.0,1.0,*[round(i/100,2) for i in range(-100,101)]})
    ranked=sorted((assess(dev,t) for t in thresholds),key=lambda r:(r['cost'],r['FN'],r['threshold']))
    print(pd.DataFrame(ranked[:5]).to_string(index=False))
    print('Held-out test:',assess(scores(lab,'test'),ranked[0]['threshold']))
    print('Đây là gate theo score, không phải accuracy của câu trả lời.')
