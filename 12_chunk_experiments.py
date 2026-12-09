"""Optional, paid embedding per new config; compare on dev only."""
from src.cli import parser
from src.config import config
from src.pipeline import Lab
from src.evaluation import load_gold
from src.utils import retrieval_metrics
from statistics import mean
import pandas as pd

if __name__=='__main__':
    p=parser(__doc__,question=False); p.add_argument('--sizes',type=int,nargs='+',default=[400,800]); p.add_argument('--overlap',type=int,default=100)
    p.add_argument('--k',type=int); args=p.parse_args(); results=[]
    for size in args.sizes:
        lab=Lab(config(args.profile,chunk_size=size,overlap=args.overlap,k=args.k))
        scores=[]
        for row in load_gold(lab.cfg,'dev'):
            if row['evidence']:
                docs,_=lab.retrieve(row['question'],'dense'); scores.append(retrieval_metrics(docs,row['evidence']))
        results.append(dict(size=size,overlap=args.overlap,k=lab.cfg.k,chunks=len(lab.chunks),
            embedded_now=lab.info['embedded_now'],hit=mean(x['hit'] for x in scores),
            mrr=mean(x['mrr'] for x in scores),coverage=mean(x['coverage'] for x in scores)))
    print(pd.DataFrame(results).to_string(index=False))
