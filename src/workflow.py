"""Bounded corrective workflow inspired by CRAG, not a reproduction of the paper."""
from typing import TypedDict
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from .generation import answer, sufficient, rewrite, REFUSAL


class State(TypedDict, total=False):
    question: str
    query: str
    docs: list[Document]
    attempts: int
    enough: bool
    answer: str
    trace: list[str]


def build_graph(index, llm, k=3):
    def retrieve(s):
        docs=[d for d,_ in index.hybrid(s['query'], k=k)]
        return {'docs':docs,'attempts':s['attempts']+1,'trace':s['trace']+['retrieve: '+s['query']]}
    def grade(s):
        enough=sufficient(s['question'],s['docs'],llm)
        return {'enough':enough,'trace':s['trace']+['grade: '+str(enough)]}
    def route(s):
        return 'generate' if s['enough'] else ('rewrite' if s['attempts']<2 else 'refuse')
    def rewrite_node(s):
        return {'query':rewrite(s['question'],llm),'trace':s['trace']+['rewrite']}
    def generate(s):
        return {'answer':answer(s['question'],s['docs'],llm),'trace':s['trace']+['generate']}
    def refuse(s):
        return {'answer':REFUSAL,'trace':s['trace']+['refuse']}
    g=StateGraph(State)
    for name,fn in [('retrieve',retrieve),('grade',grade),('rewrite',rewrite_node),('generate',generate),('refuse',refuse)]:
        g.add_node(name,fn)
    g.add_edge(START,'retrieve'); g.add_edge('retrieve','grade')
    g.add_conditional_edges('grade',route,{'generate':'generate','rewrite':'rewrite','refuse':'refuse'})
    g.add_edge('rewrite','retrieve'); g.add_edge('generate',END); g.add_edge('refuse',END)
    return g.compile()
