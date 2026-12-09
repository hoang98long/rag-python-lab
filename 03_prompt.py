from src.cli import parser, init, question
from src.display import show_answer
from src.generation import BASIC, GROUNDED, generate
if __name__ == '__main__':
    args=parser('Same question, context and model: Basic vs Grounded Prompt').parse_args(); lab=init(args); q=question(args,lab,'outside')
    docs=lab.store.similarity_search(q,k=lab.cfg.k)
    for title,prompt in [('Basic',BASIC),('Grounded',GROUNDED)]:
        print('\n',title); show_answer(*generate(lab.llm,q,docs,prompt))
