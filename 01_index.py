from src.cli import parser, init
from src.display import show_docs
if __name__ == '__main__':
    p = parser('Loading, Chunking, Embedding, ChromaDB')
    p.add_argument('--size',type=int); p.add_argument('--overlap',type=int)
    lab = init(p.parse_args())
    print('Documents:',len(lab.pages),'Chunks:',len(lab.chunks)); print(lab.info)
    show_docs(lab.chunks[:2],limit=800)
    vector = lab.embeddings.embed_query(lab.chunks[0].page_content)
    print('Vector length:',len(vector),'first 8:',vector[:8])
