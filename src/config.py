"""One config for notebook and CLI. Paths are relative to project root."""
from dataclasses import dataclass
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class Config:
    profile: str
    raw_dir: Path
    eval_dir: Path
    chroma_dir: Path
    chat_model: str
    embed_model: str
    chunk_size: int
    overlap: int
    k: int
    fetch_k: int


def config(profile=None, **overrides):
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    profile = profile or os.getenv('RAG_PROFILE', 'viettree')
    if profile not in ('viettree', 'python'):
        raise ValueError('Profile phải là viettree hoặc python')
    folder = ROOT / 'data' / 'viettree' if profile == 'viettree' else ROOT / 'data'
    size, overlap, k, fetch = (800, 150, 5, 20) if profile == 'viettree' else (350, 60, 3, 10)
    values = dict(profile=profile, raw_dir=folder/'raw', eval_dir=folder/'eval',
                  chroma_dir=ROOT / os.getenv('RAG_CHROMA_DIR', 'chroma_db'),
                  chat_model=os.getenv('OPENAI_CHAT_MODEL', 'gpt-4.1-mini'),
                  embed_model=os.getenv('OPENAI_EMBED_MODEL', 'text-embedding-3-small'),
                  chunk_size=int(os.getenv('RAG_CHUNK_SIZE', size)),
                  overlap=int(os.getenv('RAG_CHUNK_OVERLAP', overlap)),
                  k=int(os.getenv('RAG_TOP_K', k)), fetch_k=int(os.getenv('RAG_FETCH_K', fetch)))
    values.update({key: value for key, value in overrides.items() if value is not None})
    cfg = Config(**values)
    if not 0 <= cfg.overlap < cfg.chunk_size or not 0 < cfg.k <= cfg.fetch_k:
        raise ValueError('Cần 0 <= overlap < chunk_size và 0 < k <= fetch_k')
    return cfg


def require_key():
    if not os.getenv('OPENAI_API_KEY', '').strip():
        raise RuntimeError('Thiếu OPENAI_API_KEY: copy .env.example thành .env và điền key.')
