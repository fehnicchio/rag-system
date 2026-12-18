# tests/test_server.py
"""
Testes automatizados dos endpoints da API REST.

Os testes rodam isolados: banco, cache e pasta de documentos ficam num
diretório temporário, e o rebuild em background é desligado. Nada em
data/ é tocado e nenhum modelo é carregado.

Uso:
    pytest tests/test_server.py -v
"""
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient

import server
from server import app
from src.cache.cache_manager import CacheManager
from src.database.models import RAGDatabase

from src.auth import auth_manager

client = TestClient(app)
_REAL_REBUILD = server._rebuild_after_sync


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    # Segredo dos tokens em tmp (não cria data/.secret_key no repositório)
    monkeypatch.setattr(auth_manager, "SECRET_KEY_FILE", tmp_path / ".secret_key")
    monkeypatch.setattr(auth_manager, "_SECRET", None)
    monkeypatch.setenv("ADMIN_PASSWORD", "senha-admin-123")
    """Banco, cache e documentos em tmp; rebuild desligado."""
    docs = tmp_path / "documents"
    docs.mkdir()
    monkeypatch.setattr(server, "DOCS_DIR", str(docs))
    monkeypatch.setattr(server.state, "db", RAGDatabase(db_path=str(tmp_path / "fb.db")))
    monkeypatch.setattr(server.state, "cache", CacheManager(cache_db=str(tmp_path / "cache.db")))
    monkeypatch.setattr(server.state, "rag_system", None)
    monkeypatch.setattr(server.state, "rebuild_status", "idle")
    monkeypatch.setattr(server.state, "chat_histories", {})
    # Os testes rodam como o admin criado no banco temporário
    monkeypatch.setitem(client.headers, "Authorization",
                        "Bearer " + auth_manager.create_token("admin", "admin"))
    monkeypatch.setattr(server, "_rebuild_after_sync", lambda source="sync": None)
    yield docs


# ── Status ────────────────────────────────────────────────────────────────────

class TestHealth:

    def test_status_endpoint_exists(self):
        assert client.get("/api/status").status_code == 200

    def test_status_has_required_fields(self):
        data = client.get("/api/status").json()
        for field in ["initialized", "system_ready", "documents_count",
                      "documents", "model", "knowledge_mode"]:
            assert field in data, f"Campo ausente: {field}"

    def test_status_without_system(self):
        data = client.get("/api/status").json()
        assert data["initialized"] is False
        assert data["system_ready"] is False


# ── Modelos e modos ───────────────────────────────────────────────────────────

class TestModels:

    def test_get_models(self):
        assert client.get("/api/models").status_code == 200

    def test_models_has_required_fields(self):
        data = client.get("/api/models").json()
        for field in ["models", "modes", "default_model", "default_mode"]:
            assert field in data
        for key, model in data["models"].items():
            for field in ["label", "icon", "description"]:
                assert field in model, f"Modelo {key} sem {field}"

    def test_knowledge_modes(self):
        modes = client.get("/api/models").json()["modes"]
        assert "docs_only" in modes
        assert "hybrid" in modes

    def test_default_model_is_available(self):
        data = client.get("/api/models").json()
        assert data["default_model"] in data["models"]


# ── Documentos e upload ───────────────────────────────────────────────────────

class TestDocuments:

    def test_list_documents_empty(self):
        data = client.get("/api/documents").json()
        assert data == {"documents": [], "count": 0}

    def test_upload_no_files(self):
        assert client.post("/api/upload").status_code == 422

    def test_upload_valid_txt(self, isolated_state):
        response = client.post(
            "/api/upload",
            files={"files": ("test.txt", b"Conteudo de teste.", "text/plain")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["saved"] == ["test.txt"]
        assert data["rebuild_started"] is True
        assert (isolated_state / "test.txt").exists()

    def test_upload_rejects_unsupported_extension(self):
        response = client.post(
            "/api/upload",
            files={"files": ("script.exe", b"x", "application/octet-stream")},
        )
        data = response.json()
        assert data["saved"] == []
        assert data["rejected"] == ["script.exe"]

    def test_upload_blocks_path_traversal(self, isolated_state):
        response = client.post(
            "/api/upload",
            files={"files": ("../../escape.txt", b"x", "text/plain")},
        )
        assert response.json()["saved"] == ["escape.txt"]
        assert (isolated_state / "escape.txt").exists()
        assert not (isolated_state.parent.parent / "escape.txt").exists()

    def test_delete_missing_document(self):
        assert client.delete("/api/documents/nao-existe.txt").status_code == 404


# ── Web scraper ───────────────────────────────────────────────────────────────

class TestScraper:

    def test_scrape_invalid_url(self):
        response = client.post("/api/scraper/sync", json={"url": "url-invalida-sem-protocolo"})
        assert response.status_code == 400

    def test_scrape_missing_url(self):
        assert client.post("/api/scraper/sync", json={}).status_code == 422

    def test_scrape_accepts_depth_and_max_pages(self, monkeypatch):
        """O frontend envia depth e max_pages; antes isso gerava 500."""
        calls = {}

        class _FakeScraper:
            def sync(self, url, depth, max_pages):
                calls.update(url=url, depth=depth, max_pages=max_pages)
                return {"total": 0}

        monkeypatch.setattr(server, "_scraper", _FakeScraper())
        response = client.post(
            "/api/scraper/sync",
            json={"url": "https://example.com", "depth": 9, "max_pages": 500},
        )
        assert response.status_code == 200
        # Limites aplicados pelo servidor
        assert calls == {"url": "https://example.com", "depth": 3, "max_pages": 100}


# ── Cache ─────────────────────────────────────────────────────────────────────

class TestCache:

    def test_cache_stats_in_stats_endpoint(self):
        data = client.get("/api/stats").json()
        assert "cached_responses" in data["cache"]
        assert "hit_rate" in data["cache"]

    def test_stats_counts_cached_responses(self):
        """Antes o endpoint lia 'total_cached' e sempre mostrava 0."""
        server.state.cache.set(question="q", answer="a", sources=[])
        assert client.get("/api/stats").json()["cache"]["cached_responses"] == 1

    def test_cache_clear(self):
        server.state.cache.set(question="q", answer="a", sources=[])
        assert client.get("/api/stats").json()["cache"]["cached_responses"] == 1
        assert client.post("/api/cache/clear").status_code == 200
        assert client.get("/api/stats").json()["cache"]["cached_responses"] == 0

    def test_cache_cleared_after_successful_rebuild(self, monkeypatch):
        """Respostas antigas não sobrevivem a uma mudança na base."""
        class _Rag:
            def build_knowledge_base(self):
                return True

        monkeypatch.setattr(server.state, "rag_system", _Rag())
        server.state.cache.set(question="q", answer="resposta antiga", sources=[])

        _REAL_REBUILD("teste")  # a fixture só desliga as threads das rotas

        assert server.state.cache.get_statistics()["cached_responses"] == 0
        assert server.state.rebuild_status == "done"


# ── Feedback ──────────────────────────────────────────────────────────────────

class TestFeedback:

    def test_feedback_missing_interaction_id(self):
        response = client.post("/api/feedback", json={"is_helpful": True, "comment": "Boa"})
        assert response.status_code == 422

    def test_feedback_invalid_interaction_id(self):
        response = client.post(
            "/api/feedback",
            json={"interaction_id": 999999, "is_helpful": True, "comment": ""},
        )
        assert response.status_code == 404

    def test_feedback_without_rating_and_comment(self):
        response = client.post(
            "/api/feedback",
            json={"interaction_id": 1, "is_helpful": None, "comment": ""},
        )
        assert response.status_code == 400

    def test_feedback_valid(self):
        iid = server.state.db.save_interaction(
            question="q", answer="a", sources=[], model_used="mistral"
        )
        response = client.post(
            "/api/feedback", json={"interaction_id": iid, "is_helpful": True}
        )
        assert response.status_code == 200
        stats = client.get("/api/stats").json()
        assert stats["helpful_count"] == 1


# ── Estatísticas ──────────────────────────────────────────────────────────────

class TestStats:

    def test_stats_endpoint(self):
        assert client.get("/api/stats").status_code == 200

    def test_stats_fields(self):
        data = client.get("/api/stats").json()
        for field in ["total_interactions", "helpful_count",
                      "not_helpful_count", "helpful_rate", "cache"]:
            assert field in data, f"Campo ausente: {field}"
        assert isinstance(data["total_interactions"], int)
        assert isinstance(data["helpful_rate"], float)


# ── Query ─────────────────────────────────────────────────────────────────────

class TestQuery:

    def test_query_without_system(self):
        response = client.post("/api/query", json={"question": "O que é RAG?"})
        assert response.status_code == 400

    def test_query_empty_question(self):
        assert client.post("/api/query", json={"question": ""}).status_code == 400

    def test_query_missing_question(self):
        assert client.post("/api/query", json={}).status_code == 422

    def test_query_passes_chat_history(self):
        """Antes: TypeError em RAGSystem.query(chat_history=...)."""
        received = {}

        class _Rag:
            def get_status(self):
                return {"system_ready": True}

            def query(self, question, knowledge_mode=None, chat_history=None, **kwargs):
                received["history"] = chat_history
                return {"answer": "resposta", "sources": []}

        server.state.rag_system = _Rag()
        server.state.chat_histories["admin"] = [{"question": "antes", "answer": "x"}]
        try:
            response = client.post(
                "/api/query", json={"question": "agora", "use_cache": False}
            )
            assert response.status_code == 200
            assert received["history"] == [{"question": "antes", "answer": "x"}]
        finally:
            server.state.chat_histories.clear()


# ── Streaming ─────────────────────────────────────────────────────────────────

import json as _json


class _StreamingRag:
    def __init__(self, events):
        self._events = events

    def get_status(self):
        return {"system_ready": True}

    def query_stream(self, question, knowledge_mode=None, chat_history=None, **kwargs):
        yield from self._events


def _read_ndjson(response):
    return [_json.loads(line) for line in response.text.splitlines() if line.strip()]


class TestQueryStream:

    def test_stream_tokens_then_done(self, monkeypatch):
        monkeypatch.setattr(server.state, "rag_system", _StreamingRag([
            {"type": "token", "text": "Olá"},
            {"type": "token", "text": " mundo"},
            {"type": "done", "answer": "Olá mundo", "sources": [{"source": "a.txt", "content": "x"}],
             "timings": {"retrieval_sec": 0.1, "generation_sec": 1.0}},
        ]))
        response = client.post("/api/query/stream", json={"question": "oi", "use_cache": False})
        assert response.status_code == 200
        events = _read_ndjson(response)

        assert [e["type"] for e in events] == ["token", "token", "done"]
        done = events[-1]
        assert done["answer"] == "Olá mundo"
        assert done["interaction_id"] > 0
        assert done["timings"]["generation_sec"] == 1.0
        # Resposta salva no cache, no modo certo
        assert server.state.cache.get(
            "oi", knowledge_mode="docs_only", model_name=server.state.selected_model
        )["answer"] == "Olá mundo"

    def test_stream_error_saves_nothing(self, monkeypatch):
        monkeypatch.setattr(server.state, "rag_system", _StreamingRag([
            {"type": "token", "text": "par"},
            {"type": "error", "detail": "Ollama fora do ar"},
        ]))
        events = _read_ndjson(client.post("/api/query/stream", json={"question": "oi"}))

        assert events[-1] == {"type": "error", "detail": "Ollama fora do ar"}
        assert server.state.cache.get_statistics()["cached_responses"] == 0
        assert server.state.chat_histories.get("admin", []) == []

    def test_stream_serves_cache_hit_as_single_done(self, monkeypatch):
        monkeypatch.setattr(server.state, "rag_system", _StreamingRag([]))
        server.state.cache._embeddings = type("E", (), {
            "embed_query": lambda self, t: [1.0, 0.0],
            "embed_documents": lambda self, ts: [[1.0, 0.0] for _ in ts],
        })()
        server.state.cache.set(question="oi", answer="do cache", sources=[],
                               knowledge_mode="docs_only", model_name=server.state.selected_model)

        events = _read_ndjson(client.post("/api/query/stream", json={"question": "oi"}))
        assert len(events) == 1
        assert events[0]["from_cache"] is True
        assert events[0]["answer"] == "do cache"

    def test_stream_validation_is_plain_http_error(self):
        assert client.post("/api/query/stream", json={"question": ""}).status_code == 400


# ── Erros do LLM não vão para o cache ─────────────────────────────────────────

def test_query_error_returns_503_and_is_not_cached(monkeypatch):
    class _FailingRag:
        def get_status(self):
            return {"system_ready": True}

        def query(self, question, knowledge_mode=None, chat_history=None, **kwargs):
            return {"answer": "Desculpe, ocorreu um erro: connection refused",
                    "sources": [], "error": True}

    monkeypatch.setattr(server.state, "rag_system", _FailingRag())
    response = client.post("/api/query", json={"question": "oi", "use_cache": False})
    assert response.status_code == 503
    assert server.state.cache.get_statistics()["cached_responses"] == 0


# ── Aprendizado e build ───────────────────────────────────────────────────────

def test_learning_reset_works(tmp_path, monkeypatch):
    """Antes chamava LearningStore().reset(), que não existe → sempre 500."""
    from src.learning import learning_store
    monkeypatch.setattr(learning_store.LearningStore.__init__, "__defaults__", (tmp_path,))
    store = learning_store.LearningStore()
    store.add_rules(["Seja direto e objetivo"])

    assert client.post("/api/learning/reset").status_code == 200
    assert store.load_rules() == []


def test_build_rejects_concurrent_rebuild(monkeypatch):
    class _Rag:
        def build_knowledge_base(self):
            raise AssertionError("não deveria rodar")

    monkeypatch.setattr(server.state, "rag_system", _Rag())
    monkeypatch.setattr(server.state, "rebuild_status", "running")
    assert client.post("/api/build").status_code == 409


def test_manual_build_clears_cache(monkeypatch):
    class _Rag:
        def build_knowledge_base(self):
            return True

        def get_status(self):
            return {"system_ready": True}

    monkeypatch.setattr(server.state, "rag_system", _Rag())
    server.state.cache.set(question="q", answer="antiga", sources=[])
    assert client.post("/api/build").status_code == 200
    assert server.state.cache.get_statistics()["cached_responses"] == 0


def test_cache_is_per_model(monkeypatch):
    """Trocar de modelo não pode devolver a resposta que outro modelo gerou."""
    monkeypatch.setattr(server.state, "rag_system", _StreamingRag([
        {"type": "done", "answer": "resposta do qwen", "sources": [], "timings": {}},
    ]))
    monkeypatch.setattr(server.state, "selected_model", "qwen3:8b")
    server.state.cache._embeddings = type("E", (), {
        "embed_query": lambda self, t: [1.0, 0.0],
        "embed_documents": lambda self, ts: [[1.0, 0.0] for _ in ts],
    })()
    server.state.cache.set(question="oi", answer="resposta do mistral", sources=[],
                           knowledge_mode="docs_only", model_name="mistral")

    events = _read_ndjson(client.post("/api/query/stream", json={"question": "oi"}))
    assert events[-1]["from_cache"] is False
    assert events[-1]["answer"] == "resposta do qwen"
