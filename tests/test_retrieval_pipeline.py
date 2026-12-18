"""
Testes do funil de retrieval: pool do FAISS, entrada do reranker e
persistência do índice. Não baixam modelos (usam fakes).
"""
import os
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
            def query(self, question, knowledge_mode=None, chat_history=None, allowed_categories=None):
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


# ── 12. Troca de modelo de embeddings ─────────────────────────────────────────

def test_config_uses_multilingual_models():
    from src.utils import load_config
    from src.embeddings.embedding_manager import DEFAULT_EMBEDDING_MODEL
    cfg = load_config(str(Path(__file__).parent.parent / "config" / "config.yaml"))
    assert cfg["embeddings"]["model"] == DEFAULT_EMBEDDING_MODEL
    assert "multilingual" in cfg["embeddings"]["model"]
    assert cfg["reranker"]["model"] == DocumentReranker.DEFAULT_MODEL
    # 128 tokens no modelo de embeddings: chunks precisam ser curtos
    assert cfg["documents"]["chunk_size"] <= 500


def test_index_records_embedding_model(tmp_path):
    from src.retrieval.vector_store import IndexOutdatedError
    emb, path = FakeEmbeddings(size=8), str(tmp_path / "idx")
    VectorStore(emb, index_path=path, embedding_model="modelo-a").build_index(
        [Document(page_content="chunk")], save=True)

    VectorStore(emb, index_path=path, embedding_model="modelo-a").load_index()  # mesmo modelo: ok
    with pytest.raises(IndexOutdatedError):
        VectorStore(emb, index_path=path, embedding_model="modelo-b").load_index()


def test_index_without_metadata_is_outdated(tmp_path):
    """Índices criados antes desta versão (sem index_meta.json) são reconstruídos."""
    from src.retrieval.vector_store import IndexOutdatedError
    emb, path = FakeEmbeddings(size=8), tmp_path / "idx"
    VectorStore(emb, index_path=str(path)).build_index([Document(page_content="chunk")], save=True)
    (path / VectorStore.META_FILE).unlink()

    with pytest.raises(IndexOutdatedError):
        VectorStore(emb, index_path=str(path), embedding_model="novo").load_index()


def test_outdated_index_marks_system_not_ready(tmp_path):
    emb, path = FakeEmbeddings(size=8), str(tmp_path / "idx")
    VectorStore(emb, index_path=path, embedding_model="antigo").build_index(
        [Document(page_content="chunk")], save=True)

    rag = RAGSystem.__new__(RAGSystem)
    rag.config = {"paths": {"faiss_index": path}, "embeddings": {"model": "novo"}}
    rag.embedding_manager = type("EM", (), {"get_embeddings": lambda self: emb})()
    rag._init_vector_store()
    assert rag.retriever_ready is False  # server.py reconstrói no startup


# ── 13. Reranker configurável e fallback ──────────────────────────────────────

class _FailingCrossEncoder:
    def predict(self, pairs):
        raise RuntimeError("falhou nesta consulta")


class _UnitEmbeddings:
    def embed_query(self, t):
        return [1.0, 0.0]

    def embed_documents(self, ts):
        return [[0.9, 0.1] if "cacau" in t else [0.0, 1.0] for t in ts]


def test_reranker_runtime_fallback_uses_shared_embeddings():
    """Antes: AttributeError (self.embeddings não existia quando o cross-encoder falhava)."""
    r = DocumentReranker.__new__(DocumentReranker)
    r.model, r._use_cross_encoder = _FailingCrossEncoder(), True
    r.min_score, r._last_used_fallback = 5.0, False   # logit alto: descartaria tudo
    r._fallback_embeddings = _UnitEmbeddings()
    docs = [Document(page_content="cacau na Bahia", metadata={"source": "a"}),
            Document(page_content="outra coisa", metadata={"source": "b"})]

    result = r.rerank("cacau", docs, top_k=2)
    # Fallback usa o limiar de cosseno, não o de logit
    assert [d.page_content for d in result] == ["cacau na Bahia"]


def test_reranker_min_score_from_config():
    r = DocumentReranker.__new__(DocumentReranker)
    r._use_cross_encoder, r._last_used_fallback = True, False
    r.min_score = 2.0

    class _CE:
        def predict(self, pairs):
            return np.array([3.0, 1.0])
    r.model = _CE()
    docs = [Document(page_content="a", metadata={}), Document(page_content="b", metadata={})]
    assert [d.page_content for d in r.rerank("q", docs, top_k=2)] == ["a"]


# ── 14. Cache semântico compartilha o modelo do sistema ───────────────────────

def test_semantic_cache_uses_shared_embeddings(tmp_path):
    from src.cache.cache_manager import CacheManager
    shared = _CountingEmbeddings()
    cache = CacheManager(cache_db=str(tmp_path / "c.db"), similarity_threshold=0.99,
                         embeddings_provider=lambda: shared)
    cache.set(question="O que é RAG?", answer="r", sources=[])

    assert cache.get_semantic("o que é rag")["answer"] == "r"
    assert cache._get_embeddings() is shared   # não carregou outro modelo
    assert shared.calls > 0


# ── 15. Prompt de extração e contextos completos ──────────────────────────────

def test_concise_prompt_is_extractive():
    from src.generation.llm_chain import PROMPTS
    p = PROMPTS["concise"]
    assert "exact span" in p and "No full sentences" in p
    assert "{context}" in p and "{question}" in p


def test_query_returns_full_contexts(chain):
    long_text = "x" * 450
    chain.retriever = type("R", (), {"invoke": lambda self, q: [
        Document(page_content=long_text, metadata={"source": "s"})]})()
    result = chain.query("pergunta")
    assert result["contexts"] == [long_text]          # completo
    assert len(result["sources"][0]["content"]) == 200  # prévia continua curta


# ── 16. Chunking por tokens ───────────────────────────────────────────────────

class _WordTokenizer:
    """Tokenizador falso: 1 token por palavra."""
    def tokenize(self, text):
        return text.split()


def test_token_chunking_respects_limit(tmp_path):
    path = tmp_path / "doc.txt"
    # Palavras longas: em caracteres os chunks seriam poucos, em tokens não
    path.write_text(("palavra " * 30 + "\n\n") * 20, encoding="utf-8")

    chunks = VectorStore(FakeEmbeddings(size=8)).load_documents(
        [str(path)], chunk_size=50, chunk_overlap=10, tokenizer=_WordTokenizer())

    assert chunks
    assert max(len(c.page_content.split()) for c in chunks) <= 50


def test_config_chunk_tokens_fit_embedding_limit():
    from src.utils import load_config
    cfg = load_config(str(Path(__file__).parent.parent / "config" / "config.yaml"))
    docs = cfg["documents"]
    # 128 tokens no modelo, menos os 2 especiais ([CLS]/[SEP]) e margem
    assert docs["chunk_tokens"] <= 124
    assert docs["chunk_overlap_tokens"] < docs["chunk_tokens"]
    assert cfg["cache"]["similarity_threshold"] >= 0.96


def test_build_uses_tokenizer_and_token_config(tmp_path):
    captured = {}

    class _VS:
        def load_documents(self, document_paths, chunk_size, chunk_overlap, tokenizer=None):
            captured.update(chunk_size=chunk_size, chunk_overlap=chunk_overlap, tokenizer=tokenizer)
            return []

    (tmp_path / "a.txt").write_text("texto", encoding="utf-8")
    tok = _WordTokenizer()
    rag = RAGSystem.__new__(RAGSystem)
    rag.config = {"paths": {"documents": str(tmp_path)},
                  "documents": {"chunk_tokens": 120, "chunk_overlap_tokens": 20,
                                "chunk_size": 380, "chunk_overlap": 60}}
    rag.embedding_manager = type("EM", (), {"get_tokenizer": lambda self: tok})()
    rag.vector_store = _VS()

    rag.build_knowledge_base()
    assert captured == {"chunk_size": 120, "chunk_overlap": 20, "tokenizer": tok}


def test_index_outdated_when_chunking_changes(tmp_path):
    from src.retrieval.vector_store import IndexOutdatedError
    emb, path = FakeEmbeddings(size=8), str(tmp_path / "idx")
    VectorStore(emb, index_path=path, embedding_model="m", chunking="450 chars").build_index(
        [Document(page_content="chunk")], save=True)

    with pytest.raises(IndexOutdatedError):
        VectorStore(emb, index_path=path, embedding_model="m", chunking="120/20 tokens").load_index()


# ── 17. Modo offline do Hugging Face ──────────────────────────────────────────

@pytest.fixture
def hf_env(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("embeddings:\n  model: org/emb\nreranker:\n  model: org/rr\n", encoding="utf-8")
    return cfg


def _fake_cache(monkeypatch, cached_repos):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, filename: f"/cache/{repo}/{filename}" if repo in cached_repos else None)


def test_offline_when_all_models_cached(monkeypatch, hf_env):
    from src.utils import enable_hf_offline_if_cached
    _fake_cache(monkeypatch, {"org/emb", "org/rr"})
    assert enable_hf_offline_if_cached(str(hf_env)) is True
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_online_when_a_model_is_missing(monkeypatch, hf_env):
    """Modelo novo ainda não baixado: precisa ficar online para baixar."""
    from src.utils import enable_hf_offline_if_cached
    _fake_cache(monkeypatch, {"org/emb"})          # reranker não está no cache
    assert enable_hf_offline_if_cached(str(hf_env)) is False
    assert "HF_HUB_OFFLINE" not in os.environ


# ── 18. "Não encontrei" quando não há contexto relevante ─────────────────────

def test_reranker_returns_nothing_below_threshold():
    """Antes devolvia o melhor doc mesmo abaixo do score mínimo."""
    r = DocumentReranker.__new__(DocumentReranker)
    r._use_cross_encoder, r._last_used_fallback, r.min_score = True, False, 0.1

    class _CE:
        def predict(self, pairs):
            return np.array([-5.0, -7.0])
    r.model = _CE()
    docs = [Document(page_content="a", metadata={}), Document(page_content="b", metadata={})]
    assert r.rerank("q", docs, top_k=2) == []


class _EmptyRetriever:
    def invoke(self, q):
        return []


class _MustNotCallLLM:
    def invoke(self, prompt):
        raise AssertionError("LLM não deveria ser chamado sem contexto")

    def stream(self, prompt):
        raise AssertionError("LLM não deveria ser chamado sem contexto")


@pytest.mark.parametrize("question, mode, expected", [
    ("Quem fundou a empresa?", "docs_only", "Não encontrei essa informação nos documentos carregados."),
    ("Who founded the company?", "docs_only", "I could not find this information in the provided documents."),
    ("Who founded the company?", "concise", "unanswerable"),
])
def test_no_context_answers_without_llm(chain, question, mode, expected):
    chain.retriever, chain.llm = _EmptyRetriever(), _MustNotCallLLM()
    result = chain.query(question, knowledge_mode=mode)
    assert result["answer"] == expected
    assert result["sources"] == [] and result["no_context"] is True

    events = list(chain.query_stream(question, knowledge_mode=mode))
    assert events[-1]["type"] == "done" and events[-1]["answer"] == expected


def test_hybrid_still_calls_llm_without_context(chain):
    """No hybrid o modelo pode usar conhecimento geral."""
    chain.retriever = _EmptyRetriever()
    result = chain.query("O que é RAG?", knowledge_mode="hybrid")
    assert result["answer"] == "ok"
    assert "no relevant documents were found" in chain.llm.prompt


def test_concise_refusal_is_normalized(chain):
    class _LLM:
        def invoke(self, prompt):
            return "Unanswerable (Dyrrachium is mentioned, but its location is not specified)"
    chain.llm = _LLM()
    assert chain.query("Where was Dyrrachium?", knowledge_mode="concise")["answer"] == "unanswerable"


# ── 19. Multiusuário: filtro antes do reranker e exemplos aprendidos ─────────

def test_category_filter_runs_before_reranker(tmp_path):
    """
    Antes o filtro rodava depois do reranker: se os top_k fossem restritos,
    o usuário ficava sem nenhum trecho, mesmo havendo trechos permitidos.
    """
    docs_dir = tmp_path / "documents"
    restricted = [Document(page_content=f"r{i}", metadata={"source": str(docs_dir / "rh" / f"r{i}.txt")})
                  for i in range(4)]
    allowed = [Document(page_content="a", metadata={"source": str(docs_dir / "fraude" / "a.txt")}),
               Document(page_content="g", metadata={"source": str(docs_dir / "geral.txt")})]

    class _Ret:
        def invoke(self, q):
            return restricted + allowed          # restritos vêm primeiro

    class _Rerank:
        def rerank(self, q, candidates, top_k):
            self.seen = candidates
            return candidates[:top_k]

    rr = _Rerank()
    rag = RAGSystem.__new__(RAGSystem)
    retriever = rag._create_reranking_retriever(_Ret(), rr, 2, restricted_retriever=_Ret(),
                                                documents_path=str(docs_dir))

    result = retriever.invoke("q", allowed_categories=["fraude"])
    assert [d.page_content for d in result] == ["a", "g"]
    assert all("rh" not in d.metadata["source"] for d in rr.seen)
    # Sem restrição (admin): sem filtro
    assert len(retriever.invoke("q")) == 2 and rr.seen[0].page_content == "r0"


def test_learned_examples_not_shown_to_restricted_users(chain):
    class _Store:
        def load_rules(self):
            return []

        def load_examples(self, limit):
            return [{"question": "casos de fraude?", "good_answer": "CONTEUDO-RESTRITO"}]

    chain.learning_store = _Store()
    chain.documents_path = "data/documents"

    class _Ret:
        def invoke(self, q, allowed_categories=None):
            return [Document(page_content="contexto", metadata={"source": "data/documents/geral.txt"})]
    chain.retriever = _Ret()

    chain.query("pergunta", allowed_categories=["rh"])
    assert "CONTEUDO-RESTRITO" not in chain.llm.prompt
    chain.query("pergunta")                       # admin
    assert "CONTEUDO-RESTRITO" in chain.llm.prompt
