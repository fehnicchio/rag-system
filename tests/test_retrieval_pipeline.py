"""
Testes do funil de retrieval: pool do FAISS, entrada do reranker e
persistência do índice. Não baixam modelos (usam fakes).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag_system import RAGSystem
from src.ranking.reranker import DocumentReranker
from src.retrieval.vector_store import VectorStore


# ── 1. Pool do FAISS ──────────────────────────────────────────────────────────

class TestPoolSize:
    def test_pool_limited_to_desired_when_index_is_large(self):
        # Antes da correção, retornava 370 (o índice inteiro)
        assert RAGSystem.compute_pool_size(40, 370) == 40

    def test_pool_limited_to_index_when_index_is_small(self):
        assert RAGSystem.compute_pool_size(40, 10) == 10

    def test_pool_never_zero(self):
        assert RAGSystem.compute_pool_size(40, 0) == 1


# ── 2. Reranker recebe o chunk inteiro ────────────────────────────────────────

class _FakeCrossEncoder:
    def __init__(self):
        self.pairs = None

    def predict(self, pairs):
        self.pairs = pairs
        return np.zeros(len(pairs))


@pytest.fixture
def reranker():
    r = DocumentReranker.__new__(DocumentReranker)  # pula o carregamento do modelo
    r.model = _FakeCrossEncoder()
    r._use_cross_encoder = True
    return r


class TestRerankerInput:
    def test_middle_of_chunk_reaches_model(self, reranker):
        content = "a" * 350 + " RESPOSTA_NO_MEIO " + "b" * 350  # ~800 chars
        docs = [Document(page_content=content, metadata={"source": "x"})]

        reranker._cross_encoder_scores("pergunta", docs)

        sent = reranker.model.pairs[0][1]
        assert sent == content
        assert "RESPOSTA_NO_MEIO" in sent


# ── 3. Índice salvo é carregado de volta ──────────────────────────────────────

class TestIndexPersistence:
    def test_save_and_load_roundtrip(self, tmp_path):
        emb = FakeEmbeddings(size=8)
        path = str(tmp_path / "faiss_index")
        docs = [Document(page_content=f"chunk {i}") for i in range(5)]

        VectorStore(emb, index_path=path).build_index(docs, save=True)

        loaded = VectorStore(emb, index_path=path)
        loaded.load_index()
        assert loaded.vector_store.index.ntotal == 5

    def test_missing_index_raises_file_not_found(self, tmp_path):
        vs = VectorStore(FakeEmbeddings(size=8), index_path=str(tmp_path / "nada"))
        assert not vs.index_exists()
        with pytest.raises(FileNotFoundError):
            vs.load_index()


# ── 4. Histórico de conversa (server.py passa chat_history) ──────────────────

class _StubRetriever:
    def invoke(self, query):
        return [Document(page_content="contexto", metadata={"source": "s"})]


class _CapturingLLM:
    def __init__(self):
        self.prompt = None

    def invoke(self, prompt):
        self.prompt = prompt
        return "ok"


@pytest.fixture
def chain():
    from src.generation.llm_chain import RAGChain
    c = RAGChain.__new__(RAGChain)  # pula a conexão com o Ollama
    c.retriever = _StubRetriever()
    c.llm = _CapturingLLM()
    c.learning_store = None
    c.knowledge_mode = "docs_only"
    c.model_name = "fake"
    return c


class TestChatHistory:
    def test_rag_system_query_accepts_chat_history(self):
        rag = RAGSystem.__new__(RAGSystem)
        rag.retriever_ready = True
        calls = {}

        class _Chain:
            def query(self, question, knowledge_mode=None, chat_history=None):
                calls["history"] = chat_history
                return {"answer": "ok", "sources": []}

        rag.llm_chain = _Chain()
        history = [{"question": "q1", "answer": "a1"}]
        # Antes: TypeError (unexpected keyword argument 'chat_history')
        rag.query("q2", chat_history=history)
        assert calls["history"] == history

    def test_history_goes_into_prompt(self, chain):
        chain.query("e o segundo?", chat_history=[{"question": "o que é RAG?", "answer": "Retrieval..."}])
        assert "o que é RAG?" in chain.llm.prompt
        assert "e o segundo?" in chain.llm.prompt

    def test_no_history_block_when_empty(self, chain):
        chain.query("pergunta")
        assert "CONVERSATION SO FAR" not in chain.llm.prompt


# ── 5. LLM recebe limite de tokens ────────────────────────────────────────────

def test_llm_gets_num_predict_and_keep_alive():
    from src.generation.llm_chain import RAGChain
    c = RAGChain.__new__(RAGChain)
    c.temperature, c.max_tokens = 0.2, 123
    c._load_llm("mistral")  # só instancia o cliente, não chama o Ollama
    assert c.llm.num_predict == 123
    assert c.llm.keep_alive == RAGChain.KEEP_ALIVE


# ── 6. Cache semântico não re-embedda o cache inteiro ────────────────────────

class _CountingEmbeddings:
    def __init__(self):
        self.calls = 0

    def _vec(self, text):
        return [1.0, 0.0] if "rag" in text.lower() else [0.0, 1.0]

    def embed_query(self, text):
        self.calls += 1
        return self._vec(text)

    def embed_documents(self, texts):
        self.calls += len(texts)
        return [self._vec(t) for t in texts]


def test_semantic_cache_embeds_each_cached_question_once(tmp_path):
    from src.cache.cache_manager import CacheManager
    cache = CacheManager(cache_db=str(tmp_path / "c.db"))
    cache._embeddings = _CountingEmbeddings()
    for i in range(10):
        cache.set(question=f"pergunta {i}", answer="x", sources=[])
    cache.set(question="O que é RAG?", answer="resposta", sources=[])

    assert cache.get_semantic("o que é RAG")["answer"] == "resposta"
    first = cache._embeddings.calls          # 1 query + 11 perguntas em cache
    cache.get_semantic("o que é RAG")
    # Segunda busca: só a pergunta nova é embeddada (antes: 1 + 11 de novo)
    assert cache._embeddings.calls - first == 1


# ── 7. reset() descarta o índice ──────────────────────────────────────────────

def test_reset_discards_index(tmp_path):
    path = tmp_path / "faiss_index"
    emb = FakeEmbeddings(size=8)
    vs = VectorStore(emb, index_path=str(path))
    vs.build_index([Document(page_content="chunk")], save=True)

    rag = RAGSystem.__new__(RAGSystem)
    rag.config = {"paths": {"faiss_index": str(path)}}
    rag.vector_store = vs
    rag.llm_chain = object()
    rag.retriever_ready = True
    rag.model_name, rag.knowledge_mode = "mistral", "docs_only"

    rag.reset()

    assert not path.exists()
    assert rag.get_status()["system_ready"] is False
    assert rag.query("x")["sources"] == []


# ── 8. Streaming e tempos no RAGChain ─────────────────────────────────────────

class _StreamingLLM:
    def stream(self, prompt):
        yield from ["Resposta ", "em ", "partes"]

    def invoke(self, prompt):
        raise ConnectionError("connection refused")


def test_query_stream_yields_tokens_then_done(chain):
    chain.llm = _StreamingLLM()
    events = list(chain.query_stream("pergunta"))

    assert [e["type"] for e in events] == ["token", "token", "token", "done"]
    done = events[-1]
    assert done["answer"] == "Resposta em partes"
    assert done["sources"][0]["source"] == "s"
    assert set(done["timings"]) == {"retrieval_sec", "first_token_sec", "generation_sec"}


def test_query_flags_errors(chain):
    chain.llm = _StreamingLLM()  # invoke() falha
    result = chain.query("pergunta")
    assert result["error"] is True
    assert result["sources"] == []


def test_query_reports_timings(chain):
    result = chain.query("pergunta")
    assert result["error"] is False
    assert set(result["timings"]) == {"retrieval_sec", "generation_sec"}


def test_rules_block_is_capped(chain):
    class _Store:
        def load_rules(self):
            return [{"rule": f"regra {i}"} for i in range(30)]

    chain.learning_store = _Store()
    block = chain._build_rules_block()
    assert "regra 29" in block and "regra 19" not in block


# ── 9. .docx é indexado ───────────────────────────────────────────────────────

def test_docx_is_loaded(tmp_path):
    import docx
    path = tmp_path / "relatorio.docx"
    d = docx.Document()
    d.add_paragraph("O cacau é cultivado na Bahia e no Pará. " * 3)
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Estado"
    table.rows[0].cells[1].text = "Bahia"
    d.save(path)

    chunks = VectorStore(FakeEmbeddings(size=8)).load_documents([str(path)])
    text = " ".join(c.page_content for c in chunks)
    assert "cacau" in text
    assert "Estado | Bahia" in text


# ── 10. Cache: TTL e modo ─────────────────────────────────────────────────────

def test_cache_respects_ttl(tmp_path):
    from src.cache.cache_manager import CacheManager
    cache = CacheManager(cache_db=str(tmp_path / "c.db"))
    cache.set(question="q", answer="a", sources=[], ttl_hours=0)
    assert cache.get("q") is None          # expirada na hora
    cache.set(question="q", answer="a", sources=[], ttl_hours=24)
    assert cache.get("q")["answer"] == "a"


def test_cache_separates_modes(tmp_path):
    from src.cache.cache_manager import CacheManager
    cache = CacheManager(cache_db=str(tmp_path / "c.db"))
    cache._embeddings = _CountingEmbeddings()
    cache.set(question="O que é RAG?", answer="só docs", sources=[], knowledge_mode="docs_only")

    assert cache.get("O que é RAG?", knowledge_mode="hybrid") is None
    assert cache.get_semantic("o que é RAG", knowledge_mode="hybrid") is None
    assert cache.get_semantic("o que é RAG", knowledge_mode="docs_only")["answer"] == "só docs"


def test_cache_migrates_old_database(tmp_path):
    """Bancos criados antes do patch ganham a coluna knowledge_mode."""
    import sqlite3
    from src.cache.cache_manager import CacheManager
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("""CREATE TABLE response_cache (
        id INTEGER PRIMARY KEY AUTOINCREMENT, question_hash TEXT UNIQUE NOT NULL,
        question_text TEXT NOT NULL, answer TEXT NOT NULL, sources TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        accessed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        hit_count INTEGER DEFAULT 0, ttl_hours INTEGER DEFAULT 24)""")
    conn.commit(); conn.close()

    cache = CacheManager(cache_db=str(db))
    cache.set(question="q", answer="a", sources=[], knowledge_mode="hybrid")
    assert cache.get("q", knowledge_mode="hybrid")["answer"] == "a"


# ── 11. Raciocínio desligado só nos modelos que pensam ────────────────────────

@pytest.mark.parametrize("model, expected", [
    ("qwen3:8b", False),
    ("qwen3:4b", False),
    ("deepseek-r1", False),
    ("mistral", None),       # não suporta raciocínio: não envia o parâmetro
    ("llama2", None),
])
def test_reasoning_flag(model, expected):
    from src.generation.llm_chain import reasoning_flag
    assert reasoning_flag(model) is expected


def test_qwen3_llm_has_reasoning_off():
    from src.generation.llm_chain import RAGChain
    c = RAGChain.__new__(RAGChain)
    c.temperature, c.max_tokens = 0.2, 500
    c._load_llm("qwen3:8b")
    assert c.llm.reasoning is False


def test_cache_separates_models(tmp_path):
    from src.cache.cache_manager import CacheManager
    cache = CacheManager(cache_db=str(tmp_path / "c.db"))
    cache._embeddings = _CountingEmbeddings()
    cache.set(question="O que é RAG?", answer="do mistral", sources=[],
              knowledge_mode="docs_only", model_name="mistral")

    assert cache.get("O que é RAG?", knowledge_mode="docs_only", model_name="qwen3:8b") is None
    assert cache.get_semantic("o que é RAG", knowledge_mode="docs_only", model_name="qwen3:8b") is None
    assert cache.get_semantic("o que é RAG", knowledge_mode="docs_only",
                              model_name="mistral")["answer"] == "do mistral"
