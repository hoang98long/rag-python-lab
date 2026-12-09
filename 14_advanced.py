from src.cli import parser, init, question
from src.display import show_answer
if __name__ == '__main__':
    p=parser('Naive / grounded dense / Advanced RAG'); p.add_argument('--mode',choices=['all','naive','cited','grounded','advanced'],default='all')
    args=p.parse_args(); lab=init(args); q=question(args,lab,'multi')
    for mode in ['naive','grounded','advanced'] if args.mode=='all' else [args.mode]:
        result=lab.ask(q,mode); print('\n',mode, result['trace'], result['latency_ms'],'ms'); show_answer(result['answer'],result)
