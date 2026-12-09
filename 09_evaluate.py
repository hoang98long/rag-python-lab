from src.cli import parser, init
if __name__ == '__main__':
    p=parser('Retrieval benchmark; no generation',question=False)
    p.add_argument('--split',choices=['dev','test'],default='dev'); p.add_argument('--include-llm',action='store_true'); p.add_argument('--limit',type=int)
    args=p.parse_args(); lab=init(args)
    from src.evaluation import benchmark
    table,path=benchmark(lab,args.split,include_llm=args.include_llm,limit=args.limit)
    print(table.to_string(index=False)); print('Artifacts:',path)
