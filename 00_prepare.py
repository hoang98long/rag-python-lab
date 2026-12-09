"""Run once before class: build or reuse the index and verify model connectivity."""
from src.cli import parser, init
from src.config import ROOT
from importlib.metadata import version
import json

def main():
    p = parser(__doc__, question=False)
    p.add_argument('--index-only',action='store_true')
    args = p.parse_args()
    lab = init(args)
    print(lab.info)
    if not args.index_only:
        print('Embedding dimension:',len(lab.embeddings.embed_query('Kiểm tra kết nối')))
        print('LLM:',lab.llm.invoke('Chỉ trả lời OK.').content)
    packages = ['langchain-core','langchain-openai','langchain-chroma','langchain-community','langchain-classic','langchain-text-splitters','chromadb','pypdf']
    (ROOT/'artifacts').mkdir(exist_ok=True)
    (ROOT/'artifacts'/'versions.json').write_text(json.dumps({p:version(p) for p in packages},indent=2))

if __name__ == '__main__': main()
