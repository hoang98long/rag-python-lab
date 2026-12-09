from src.cli import parser, init, question
from src.display import show_docs, show_answer
from src.generation import BASIC, CITED, generate
if __name__ == '__main__':
    args=parser('LLM without RAG vs Naive RAG vs Naive + citations').parse_args(); lab=init(args); q=question(args,lab)
    print('Without RAG:',lab.llm.invoke(q).content)
    docs=lab.store.similarity_search(q,k=lab.cfg.k); show_docs(docs)
    for title,prompt in [('Naive',BASIC),('Naive + citations',CITED)]:
        print('\n',title); show_answer(*generate(lab.llm,q,docs,prompt,with_ids=prompt is not BASIC))
