from src.cli import parser, init
if __name__ == '__main__':
    p=parser('Benchmark with generation and human grading sheet',question=False)
    p.add_argument('--split',choices=['dev','test'],default='dev'); p.add_argument('--include-llm',action='store_true'); p.add_argument('--limit',type=int,default=2)
    args=p.parse_args(); lab=init(args)
    from src.evaluation import benchmark
    table,path=benchmark(lab,args.split,include_llm=args.include_llm,answer_eval=True,limit=None if args.limit==0 else args.limit)
    print(table.to_string(index=False)); print('JSON evidence + manual CSV:',path)
