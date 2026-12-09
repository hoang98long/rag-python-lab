from src.cli import parser, init
from src.display import show_answer
if __name__ == '__main__':
    p=parser('Single-turn RAG terminal demo'); p.add_argument('--mode',choices=['naive','cited','grounded','advanced'],default='advanced')
    args=p.parse_args(); lab=init(args)
    while True:
        try: q=args.question or input('Câu hỏi (exit để thoát): ').strip()
        except (EOFError,KeyboardInterrupt): break
        if q.lower()=='exit': break
        if q:
            result=lab.ask(q,args.mode); show_answer(result['answer'],result); print(result['trace'],result['latency_ms'],'ms')
        if args.question: break
