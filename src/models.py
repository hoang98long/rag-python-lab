"""One API provider for the class: OpenAI. Tests inject local embeddings."""
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from .algorithms import hash_vector

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')


def embedding_namespace():
    return f'openai:{os.getenv("OPENAI_BASE_URL", "default")}:{os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")}'


def require_key():
    if not os.getenv('OPENAI_API_KEY', '').strip():
        raise RuntimeError('Thiếu OPENAI_API_KEY: sao chép .env.example thành .env và điền API key.')


def embeddings():
    require_key()
    return OpenAIEmbeddings(model=os.getenv('OPENAI_EMBED_MODEL','text-embedding-3-small'), request_timeout=60, max_retries=1)


def chat_model():
    require_key()
    return ChatOpenAI(model=os.getenv('OPENAI_CHAT_MODEL','gpt-5.4-mini'), timeout=60, max_retries=1)


class LexicalEmbeddings(Embeddings):
    """Test fixture only: deterministic local hashing, not semantic embedding."""
    def embed_documents(self, texts):
        return [hash_vector(t) for t in texts]

    def embed_query(self, text):
        return hash_vector(text)
