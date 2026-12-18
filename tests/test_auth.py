"""
Testes do multiusuário: login, tokens, permissões de admin e isolamento
entre usuários (categorias, histórico, cache, feedback, exemplos aprendidos).
"""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient

import server
from server import app
from src.auth import auth_manager
from src.cache.cache_manager import CacheManager
from src.database.models import RAGDatabase

client = TestClient(app)


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_manager, "SECRET_KEY_FILE", tmp_path / ".secret_key")
    monkeypatch.setattr(auth_manager, "_SECRET", None)
    monkeypatch.setenv("ADMIN_PASSWORD", "senha-admin-123")
    docs = tmp_path / "documents"
    (docs / "fraude").mkdir(parents=True)
    (docs / "rh").mkdir()
    (docs / "geral.txt").write_text("público", encoding="utf-8")
    (docs / "fraude" / "casos.txt").write_text("restrito", encoding="utf-8")
    (docs / "rh" / "salarios.txt").write_text("restrito", encoding="utf-8")
    monkeypatch.setattr(server, "DOCS_DIR", str(docs))
    db = RAGDatabase(db_path=str(tmp_path / "fb.db"))
    db.create_user("ana", "senha-da-ana", role="user")
    db.set_user_categories("ana", ["fraude"])
    db.create_user("bruno", "senha-do-bruno", role="user")
    monkeypatch.setattr(server.state, "db", db)
    monkeypatch.setattr(server.state, "cache", CacheManager(cache_db=str(tmp_path / "cache.db")))
    monkeypatch.setattr(server.state, "rag_system", None)
    monkeypatch.setattr(server.state, "rebuild_status", "idle")
    monkeypatch.setattr(server.state, "chat_histories", {})
    monkeypatch.setattr(server.state, "selected_model", "mistral")
    monkeypatch.setattr(server, "_rebuild_after_sync", lambda source="sync": None)
    return docs


def headers(username, role="user"):
    return {"Authorization": "Bearer " + auth_manager.create_token(username, role)}


ADMIN = lambda: headers("admin", "admin")   # noqa: E731
ANA = lambda: headers("ana")                # noqa: E731  categoria: fraude
BRUNO = lambda: headers("bruno")            # noqa: E731  nenhuma categoria


# ── Senhas e tokens ───────────────────────────────────────────────────────────

def test_password_hash_roundtrip():
    h = auth_manager.hash_password("segredo-123")
    assert auth_manager.verify_password("segredo-123", h)
    assert not auth_manager.verify_password("errada", h)
    assert h != auth_manager.hash_password("segredo-123")   # salt aleatório


def test_token_roundtrip_and_tampering():
    token = auth_manager.create_token("ana", "user")
    assert auth_manager.verify_token(token) == {"username": "ana", "role": "user"}

    payload, sig = token.rsplit(".", 1)
    forged = auth_manager._b64_encode({"sub": "ana", "role": "admin", "exp": int(time.time()) + 999})
    assert auth_manager.verify_token(f"{forged}.{sig}") is None     # promoção a admin
    assert auth_manager.verify_token(payload + ".0" * 3) is None


def test_expired_token_is_rejected():
    assert auth_manager.verify_token(auth_manager.create_token("ana", "user", ttl_hours=-1)) is None


# ── Bootstrap do admin ────────────────────────────────────────────────────────

def test_bootstrap_admin_with_random_password(tmp_path, monkeypatch):
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    db = RAGDatabase(db_path=str(tmp_path / "novo.db"))
    admin = db.get_user_by_username("admin")
    assert admin["role"] == "admin"
    # Nenhuma senha fixa conhecida funciona
    for guess in ("admin123", "admin", ""):
        assert not auth_manager.verify_password(guess, admin["password_hash"])


def test_bootstrap_admin_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "minha-senha-forte")
    db = RAGDatabase(db_path=str(tmp_path / "novo.db"))
    assert auth_manager.verify_password("minha-senha-forte", db.get_user_by_username("admin")["password_hash"])


# ── Login e middleware ────────────────────────────────────────────────────────

def test_routes_require_login():
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/status", headers={"Authorization": "Bearer lixo.abc"}).status_code == 401


def test_public_routes():
    assert client.get("/").status_code == 200


def test_login():
    ok = client.post("/api/auth/login", json={"username": "ana", "password": "senha-da-ana"})
    assert ok.status_code == 200 and ok.json()["role"] == "user"
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer " + ok.json()["token"]}).json()["categories"] == ["fraude"]

    bad = client.post("/api/auth/login", json={"username": "ana", "password": "errada"})
    assert bad.status_code == 401


@pytest.mark.parametrize("method, path", [
    ("post", "/api/build"),
    ("get", "/api/admin/users"),
    ("post", "/api/cache/clear"),
    ("post", "/api/settings/model"),
    ("delete", "/api/documents?path=geral.txt"),
    ("post", "/api/learn"),
    ("get", "/api/drive/status"),
])
def test_admin_only_routes(method, path):
    kwargs = {"json": {"model": "mistral"}} if path.endswith("/model") else {}
    assert getattr(client, method)(path, headers=ANA(), **kwargs).status_code == 403


# ── Gestão de usuários ────────────────────────────────────────────────────────

def test_create_user_rejects_weak_password():
    r = client.post("/api/admin/users", headers=ADMIN(),
                    json={"username": "carla", "password": "123", "role": "user"})
    assert r.status_code == 400


def test_categories_are_normalized_like_folders():
    """'Fraude ' precisa liberar a pasta 'fraude'; 'geral' já é de todos."""
    client.post("/api/admin/users", headers=ADMIN(),
                json={"username": "carla", "password": "senha-da-carla", "role": "user",
                      "categories": ["Fraude ", "geral", "RH"]})
    assert server.state.db.get_user_categories("carla") == ["fraude", "rh"]


# ── Isolamento por categoria ──────────────────────────────────────────────────

def test_documents_list_is_filtered():
    names = lambda h: sorted(d["path"] for d in client.get("/api/documents", headers=h).json()["documents"])  # noqa: E731
    assert names(ANA()) == ["fraude/casos.txt", "geral.txt"]
    assert names(BRUNO()) == ["geral.txt"]
    assert len(names(ADMIN())) == 3


def test_status_does_not_leak_restricted_file_names():
    docs = client.get("/api/status", headers=BRUNO()).json()["documents"]
    assert docs == ["geral.txt"]


def test_user_cannot_upload_to_other_category():
    r = client.post("/api/upload", headers=BRUNO(), data={"category": "rh"},
                    files={"files": ("x.txt", b"x", "text/plain")})
    assert r.status_code == 403


def test_user_cannot_overwrite_existing_document(env):
    r = client.post("/api/upload", headers=BRUNO(), data={"category": "geral"},
                    files={"files": ("geral.txt", b"sobrescrito", "text/plain")})
    assert r.json()["saved"] == []
    assert (env / "geral.txt").read_text(encoding="utf-8") == "público"


def test_delete_uses_relative_path_and_blocks_traversal(env):
    assert client.delete("/api/documents?path=../fb.db", headers=ADMIN()).status_code == 400
    assert client.delete("/api/documents?path=fraude/casos.txt", headers=ADMIN()).status_code == 200
    assert not (env / "fraude" / "casos.txt").exists()


# ── Consultas: categorias, histórico, cache, modelo ───────────────────────────

class _Rag:
    def __init__(self):
        self.calls = []

    def get_status(self):
        return {"system_ready": True, "vector_store_ready": True}

    def change_model(self, name):
        self.calls.append(("change_model", name))

    def query(self, question, knowledge_mode=None, chat_history=None, allowed_categories=None):
        self.calls.append(("query", question, chat_history, allowed_categories))
        return {"answer": f"resposta para {question}", "sources": [], "error": False}


@pytest.fixture
def rag(monkeypatch):
    r = _Rag()
    monkeypatch.setattr(server.state, "rag_system", r)
    return r


def ask(h, question, **extra):
    return client.post("/api/query", headers=h, json={"question": question, "use_cache": True, **extra})


def test_query_passes_user_categories(rag):
    ask(ANA(), "p1")
    ask(ADMIN(), "p2")
    assert rag.calls[0][3] == ["fraude"]
    assert rag.calls[1][3] is None


def test_chat_history_is_per_user(rag):
    """Antes o histórico era global: a conversa da Ana ia para o prompt do Bruno."""
    ask(ANA(), "pergunta sobre fraude")
    ask(BRUNO(), "pergunta do bruno")
    bruno_history = rag.calls[1][2]
    assert bruno_history == []
    ask(ANA(), "e o segundo caso?")
    assert rag.calls[2][2][0]["question"] == "pergunta sobre fraude"


def test_restricted_answers_never_enter_the_cache(rag):
    ask(ANA(), "quais casos de fraude?")
    assert server.state.cache.get_statistics()["cached_responses"] == 0
    ask(ADMIN(), "pergunta do admin")
    assert server.state.cache.get_statistics()["cached_responses"] == 1


def test_non_admin_cannot_switch_global_model(rag):
    ask(ANA(), "p", model_name="qwen3:8b")
    assert server.state.selected_model == "mistral"
    assert ("change_model", "qwen3:8b") not in rag.calls
    ask(ADMIN(), "p", model_name="qwen3:8b")
    assert server.state.selected_model == "qwen3:8b"


def test_interactions_record_user_and_feedback_is_owner_only(rag):
    iid = ask(ANA(), "p").json()["interaction_id"]
    assert server.state.db.get_interaction_owner(iid) == "ana"
    fb = {"interaction_id": iid, "is_helpful": True}
    assert client.post("/api/feedback", headers=BRUNO(), json=fb).status_code == 403
    assert client.post("/api/feedback", headers=ANA(), json=fb).status_code == 200


def test_chat_reset_only_clears_own_history(rag):
    ask(ANA(), "a")
    ask(BRUNO(), "b")
    client.post("/api/chat/reset", headers=ANA())
    assert "ana" not in server.state.chat_histories
    assert server.state.chat_histories["bruno"]
