# server.py
"""
Backend FastAPI do RAG Q&A System.

Rodar:
    python server.py
    # ou
    uvicorn server:app --reload --port 8000

Abra http://localhost:8000
"""
import os
import json
import sys
import time
import logging
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))

# ─── Modo offline do Hugging Face ──────────────────────────────────────────────
# Com os modelos já no cache local, evita tentativas de rede a cada startup,
# que travam por até ~1 minuto sem internet ou com falha de DNS (getaddrinfo).
# Se um modelo configurado ainda não foi baixado, fica online para baixá-lo.
# Precisa rodar antes dos imports de src.* (que carregam transformers).
from src.utils import enable_hf_offline_if_cached
if enable_hf_offline_if_cached(str(Path(__file__).parent / "config" / "config.yaml")):
    print("Hugging Face em modo offline (modelos já no cache local)")

from src.database.models import RAGDatabase
from src.cache.cache_manager import CacheManager
from src.utils import list_documents, load_config, list_categories, get_document_category, GENERAL_CATEGORY
from src.auth.auth_manager import create_token, verify_token, verify_password

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("server")

BASE_DIR  = Path(__file__).parent
FRONT_DIR = BASE_DIR / "frontend"   # pasta do index.html
DOCS_DIR  = "data/documents"

# ─── Modelos e modos disponíveis ──────────────────────────────────────────────
AVAILABLE_MODELS = {
    # Modelos de 2025 (Qwen3): seguem melhor a regra de responder só com base
    # nos documentos. O raciocínio (<think>) é desligado em llm_chain.py.
    'qwen3:8b': {
        'label': 'Qwen3 8B',
        'icon': '🎯',
        'description': 'Mais preciso. Mesma faixa de velocidade do Mistral 7B. ~5 GB de RAM.',
    },
    'qwen3:4b': {
        'label': 'Qwen3 4B',
        'icon': '🚀',
        'description': 'Cerca de 2× mais rápido em CPU, com qualidade próxima do Mistral 7B. ~2,5 GB de RAM.',
    },
    'mistral': {
        'label': 'Mistral 7B',
        'icon': '⚡',
        'description': 'Rápido e eficiente. Ótimo para perguntas diretas.',
    },
    'llama2': {
        'label': 'Llama 2 7B',
        'icon': '🦙',
        'description': 'Meta AI. Boa cobertura geral e raciocínio.',
    },
    'neural-chat': {
        'label': 'Neural Chat',
        'icon': '🧠',
        'description': 'Otimizado para conversas e explicações detalhadas.',
    },
    'openchat': {
        'label': 'OpenChat 3.5',
        'icon': '💬',
        'description': 'Leve e rápido. Bom para respostas concisas.',
    },
    'deepseek-r1': {
        'label': 'DeepSeek R1',
        'icon': '🔍',
        'description': 'Excelente raciocínio e análise de documentos.',
    },
}

KNOWLEDGE_MODES = {
    'docs_only': {
        'label': 'Apenas documentos',
        'description': 'Responde somente com base nos documentos. Mais preciso e confiável.',
        'icon': '📄',
    },
    'hybrid': {
        'label': 'Documentos + Geral',
        'description': 'Usa documentos como prioridade e complementa com conhecimento da IA.',
        'icon': '🌐',
    },
}


# ─── Estado global ────────────────────────────────────────────────────────────
class AppState:
    def __init__(self):
        self.rag_system = None
        self.db          = RAGDatabase()
        cfg = load_config()
        self.cache       = CacheManager(
            embedding_model=cfg['embeddings']['model'],
            similarity_threshold=cfg.get('cache', {}).get('similarity_threshold'),
            # Reaproveita o modelo já carregado pelo RAGSystem
            embeddings_provider=self._shared_embeddings,
        )
        self.selected_model  = 'mistral'
        self.knowledge_mode  = 'docs_only'
        self.feedback_submitted = set()
        # Estado do rebuild em background
        self.rebuild_status  = "idle"   # "idle" | "running" | "done" | "error"
        self.rebuild_message = ""
        self.rebuild_lock    = threading.Lock()
        # Histórico de conversa por usuário (últimas N trocas). Um histórico
        # único seria compartilhado entre todos: a pergunta e a resposta de um
        # usuário entrariam no prompt de outro — inclusive conteúdo restrito.
        self.chat_histories: dict = {}
        self.MAX_HISTORY = 6   # últimas 6 trocas (12 mensagens)

    def history_of(self, username: str) -> list:
        return self.chat_histories.setdefault(username, [])

    def _shared_embeddings(self):
        if self.rag_system is not None and hasattr(self.rag_system, "embedding_manager"):
            return self.rag_system.embedding_manager.get_embeddings()
        return None


state = AppState()


# ─── Rebuild automático em background ────────────────────────────────────────
def _rebuild_after_sync(source: str = "sync"):
    """Reconstrói o índice FAISS em background thread após qualquer sync."""
    with state.rebuild_lock:
        if state.rebuild_status == "running":
            logger.info("⏳ Rebuild já em andamento, ignorando nova solicitação.")
            return
        state.rebuild_status  = "running"
        state.rebuild_message = f"Reconstruindo base após {source}..."

    logger.info(f"🔄 Auto-rebuild iniciado (origem: {source})...")
    try:
        if not state.rag_system:
            from src.rag_system import RAGSystem
            state.rag_system = RAGSystem(
                model_name=state.selected_model,
                knowledge_mode=state.knowledge_mode,
            )
        success = state.rag_system.build_knowledge_base()
        if success:
            # A base mudou: respostas em cache podem citar documentos que
            # saíram ou ignorar os que entraram.
            state.cache.clear()
            state.rebuild_status  = "done"
            state.rebuild_message = f"Base reconstruída com sucesso após {source}."
            logger.info("✅ Auto-rebuild concluído.")
        else:
            state.rebuild_status  = "error"
            state.rebuild_message = "Falha ao reconstruir a base. Verifique data/documents/."
            logger.error("❌ Auto-rebuild falhou.")
    except Exception as e:
        state.rebuild_status  = "error"
        state.rebuild_message = str(e)
        logger.error(f"❌ Auto-rebuild erro: {e}")


# ─── Lifespan: auto-inicializa e carrega índice se já existir ────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Inicializando RAGSystem...")
    try:
        from src.rag_system import RAGSystem
        state.rag_system = RAGSystem(
            model_name=state.selected_model,
            knowledge_mode=state.knowledge_mode,
        )
        s = state.rag_system.get_status()
        if s["system_ready"]:
            logger.info("✅ RAGSystem pronto — índice FAISS carregado do disco.")
        else:
            # Verifica se há documentos para indexar e dispara rebuild automático
            docs = list_documents(DOCS_DIR)
            if docs:
                logger.info(f"📄 {len(docs)} documentos encontrados — iniciando rebuild automático...")
                threading.Thread(target=_rebuild_after_sync, args=("startup",), daemon=True).start()
            else:
                logger.info("✅ RAGSystem inicializado — sem documentos ainda. Adicione arquivos em data/documents/.")
    except Exception as e:
        logger.error(f"⚠️  RAGSystem não iniciado no startup: {e}")
        logger.info("   O frontend detectará e tentará reinicializar via /api/init.")
    yield
    logger.info("🔴 Servidor encerrando.")


app = FastAPI(title="RAG Q&A System API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Autenticação (middleware) ─────────────────────────────────────────────
# Exige token válido (Authorization: Bearer <token>) em toda rota, exceto as
# públicas abaixo. O token é emitido por /api/auth/login.
_PUBLIC_PATHS = {
    "/", "/favicon.ico", "/api/auth/login",
    # O Google redireciona o navegador direto para cá após o login OAuth2,
    # sem conseguir enviar nosso token Bearer — tem que ficar público.
    "/api/drive/callback",
}
_PUBLIC_PREFIXES = ("/static/",)


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if (
            request.method == "OPTIONS"
            or path in _PUBLIC_PATHS
            or path.startswith(_PUBLIC_PREFIXES)
        ):
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        token = auth_header[7:].strip() if auth_header.startswith("Bearer ") else None
        user = verify_token(token) if token else None
        if not user:
            return JSONResponse(status_code=401, content={"detail": "Não autenticado. Faça login novamente."})

        request.state.user = user
        return await call_next(request)


app.add_middleware(AuthMiddleware)


def require_admin(request: Request):
    """Levanta 403 se o usuário autenticado não for admin."""
    if request.state.user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Acesso restrito a administradores.")


def get_allowed_categories(request: Request):
    """None para admin (sem restrição); lista de categorias para usuário comum."""
    user = request.state.user
    if user["role"] == "admin":
        return None
    return state.db.get_user_categories(user["username"])


# ─── Schemas ──────────────────────────────────────────────────────────────────
class InitRequest(BaseModel):
    model_name:     Optional[str] = None
    knowledge_mode: Optional[str] = None


class QueryRequest(BaseModel):
    question:       str
    model_name:     Optional[str] = None
    knowledge_mode: Optional[str] = None
    use_cache:      bool = True


class FeedbackRequest(BaseModel):
    interaction_id: int
    is_helpful:     Optional[bool] = None
    comment:        Optional[str]  = None


class ModelChangeRequest(BaseModel):
    model: str


class ModeChangeRequest(BaseModel):
    mode: str


class LoginRequest(BaseModel):
    username: str
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password:     str


class CreateUserRequest(BaseModel):
    username:   str
    password:   str
    role:       str = "user"          # "admin" | "user"
    categories: List[str] = []        # ignorado se role == "admin"


class SetCategoriesRequest(BaseModel):
    categories: List[str]


class ResetPasswordRequest(BaseModel):
    new_password: str


MIN_PASSWORD_LENGTH = 8


def _check_password(password: str):
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"A senha deve ter ao menos {MIN_PASSWORD_LENGTH} caracteres.",
        )


# ─── /api/auth ────────────────────────────────────────────────────────────────
@app.post("/api/auth/login")
def login(req: LoginRequest):
    user = state.db.get_user_by_username(req.username)
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Usuário ou senha inválidos.")
    token = create_token(user["username"], user["role"])
    return {
        "token":    token,
        "username": user["username"],
        "role":     user["role"],
    }


@app.get("/api/auth/me")
def auth_me(request: Request):
    user = request.state.user
    categories = get_allowed_categories(request)
    return {
        "username":   user["username"],
        "role":       user["role"],
        "categories": categories,   # None = admin (acesso total)
    }


@app.post("/api/auth/change-password")
def change_password(req: ChangePasswordRequest, request: Request):
    username = request.state.user["username"]
    user = state.db.get_user_by_username(username)
    if not user or not verify_password(req.current_password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Senha atual incorreta.")
    _check_password(req.new_password)
    state.db.update_password(username, req.new_password)
    return {"success": True}


# ─── /api/admin/users — gestão de usuários (admin apenas) ────────────────────
@app.get("/api/admin/users")
def admin_list_users(request: Request):
    require_admin(request)
    return {"users": state.db.list_users()}


@app.post("/api/admin/users")
def admin_create_user(req: CreateUserRequest, request: Request):
    require_admin(request)
    username = req.username.strip()
    if not username or not req.password:
        raise HTTPException(status_code=400, detail="Usuário e senha são obrigatórios.")
    if req.role not in ("admin", "user"):
        raise HTTPException(status_code=400, detail="role deve ser 'admin' ou 'user'.")
    _check_password(req.password)
    try:
        state.db.create_user(username, req.password, role=req.role)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail=f"Usuário '{username}' já existe.")
    if req.role == "user" and req.categories:
        state.db.set_user_categories(username, _sanitize_categories(req.categories))
    return {"success": True, "username": username}


@app.delete("/api/admin/users/{username}")
def admin_delete_user(username: str, request: Request):
    require_admin(request)
    if username == request.state.user["username"]:
        raise HTTPException(status_code=400, detail="Você não pode remover sua própria conta.")
    if not state.db.delete_user(username):
        raise HTTPException(status_code=404, detail="Usuário não encontrado.")
    return {"success": True}


@app.put("/api/admin/users/{username}/categories")
def admin_set_categories(username: str, req: SetCategoriesRequest, request: Request):
    require_admin(request)
    user = state.db.get_user_by_username(username)
    if not user:
        raise HTTPException(status_code=404, detail="Usuário não encontrado.")
    if user["role"] == "admin":
        raise HTTPException(status_code=400, detail="Administradores já têm acesso a tudo.")
    categories = _sanitize_categories(req.categories)
    state.db.set_user_categories(username, categories)
    return {"success": True, "categories": categories}


@app.post("/api/admin/users/{username}/reset-password")
def admin_reset_password(username: str, req: ResetPasswordRequest, request: Request):
    require_admin(request)
    _check_password(req.new_password)
    if not state.db.update_password(username, req.new_password):
        raise HTTPException(status_code=404, detail="Usuário não encontrado.")
    return {"success": True}


@app.get("/api/categories")
def get_categories(request: Request):
    """Lista categorias existentes (subpastas). Usuário comum só vê as suas + 'geral'."""
    all_cats = list_categories(DOCS_DIR)
    allowed = get_allowed_categories(request)
    if allowed is None:
        return {"categories": all_cats}
    visible = [c for c in all_cats if c in allowed]
    return {"categories": visible, "assignable": visible}


# ─── /api/models — retorna modelos E modos (o frontend espera os dois) ───────
@app.get("/api/models")
def get_models():
    return {
        "models":        AVAILABLE_MODELS,
        "modes":         KNOWLEDGE_MODES,
        "default_model": state.selected_model,
        "default_mode":  state.knowledge_mode,
    }


# ─── /api/status ─────────────────────────────────────────────────────────────
@app.get("/api/status")
def get_status(request: Request):
    s = state.rag_system.get_status() if state.rag_system else None
    # Nomes de arquivos de categorias restritas também são informação restrita
    docs = _visible_documents(get_allowed_categories(request))
    return {
        "initialized":      state.rag_system is not None,
        "system_ready":     bool(s and s["system_ready"]),
        "vector_store_ready": bool(s and s["vector_store_ready"]),
        "model":            state.selected_model,
        "knowledge_mode":   state.knowledge_mode,
        "documents_count":  len(docs),
        "documents":        [os.path.basename(d) for d in docs],
    }


def _visible_documents(allowed) -> list:
    docs = list_documents(DOCS_DIR)
    if allowed is None:
        return docs
    return [
        d for d in docs
        if get_document_category(d, DOCS_DIR) == GENERAL_CATEGORY
        or get_document_category(d, DOCS_DIR) in allowed
    ]


# ─── /api/init — inicialização manual (fallback se lifespan falhou) ──────────
@app.post("/api/init")
def initialize(req: InitRequest, request: Request):
    require_admin(request)
    try:
        from src.rag_system import RAGSystem
        model = req.model_name     or state.selected_model
        mode  = req.knowledge_mode or state.knowledge_mode
        state.rag_system    = RAGSystem(model_name=model, knowledge_mode=mode)
        state.selected_model = model
        state.knowledge_mode = mode
        return {"success": True, "status": state.rag_system.get_status()}
    except Exception as e:
        logger.exception("Erro ao inicializar")
        raise HTTPException(status_code=500, detail=str(e))


# ─── /api/build ───────────────────────────────────────────────────────────────
@app.post("/api/build")
def build_knowledge_base(request: Request):
    require_admin(request)
    if not state.rag_system:
        raise HTTPException(status_code=400, detail="Sistema não inicializado.")
    with state.rebuild_lock:
        if state.rebuild_status == "running":
            raise HTTPException(status_code=409, detail="Já existe um rebuild em andamento.")
        state.rebuild_status = "running"
    try:
        success = state.rag_system.build_knowledge_base()
    except Exception:
        state.rebuild_status = "error"
        raise
    if not success:
        state.rebuild_status = "error"
        raise HTTPException(status_code=500, detail="Falha ao construir a base. Verifique data/documents/.")
    state.cache.clear()
    state.rebuild_status  = "done"
    state.rebuild_message = "Base construída manualmente."
    return {"success": True, "status": state.rag_system.get_status()}


@app.get("/api/build/status")
def build_status():
    """Retorna o estado do último rebuild (manual ou automático)."""
    return {
        "status":  state.rebuild_status,   # "idle" | "running" | "done" | "error"
        "message": state.rebuild_message,
    }


# ─── /api/query ───────────────────────────────────────────────────────────────
def _prepare_query(req: "QueryRequest", request: Request) -> tuple:
    """Valida a pergunta, aplica troca de modelo e retorna (question, mode)."""
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Pergunta vazia.")
    if not state.rag_system or not state.rag_system.get_status()["system_ready"]:
        raise HTTPException(status_code=400, detail="Sistema não está pronto. Construa a base de conhecimento primeiro.")

    # O modelo é um só para o servidor inteiro: trocar aqui muda para todos.
    # Por isso só o admin troca; para os demais, o pedido é ignorado.
    is_admin = request.state.user["role"] == "admin"
    if is_admin and req.model_name and req.model_name != state.selected_model:
        try:
            state.rag_system.change_model(req.model_name)
            state.selected_model = req.model_name
        except Exception:
            pass

    return question, req.knowledge_mode or state.knowledge_mode


def _cached_response(question: str, mode: str, use_cache: bool, username: str = None):
    """Resposta do cache semântico (no formato do /api/query) ou None."""
    if not use_cache:
        return None
    cached = state.cache.get_semantic(
        question, knowledge_mode=mode, model_name=state.selected_model
    )
    if not cached:
        return None
    interaction_id = state.db.save_interaction(
        question=question, answer=cached["answer"], sources=cached["sources"],
        model_used="cache", username=username,
    )
    return {
        "answer":         cached["answer"],
        "sources":        cached["sources"],
        "interaction_id": interaction_id,
        "elapsed_sec":    0.0,
        "timings":        {},
        "from_cache":     True,
        "knowledge_mode": mode,
        "model_used":     "cache",
    }


@app.post("/api/query")
def query(req: QueryRequest, request: Request):
    question, mode = _prepare_query(req, request)
    allowed_categories = get_allowed_categories(request)
    username = request.state.user["username"]

    # Cache semântico é compartilhado entre usuários — só reaproveita a
    # resposta em cache quando ela não depende de categorias restritas
    # (ou seja, para admin, ou se o cache ainda não suporta por-usuário).
    cached = None
    if allowed_categories is None:
        cached = _cached_response(question, mode, req.use_cache, username)
    if cached:
        return cached

    start  = time.time()
    result = state.rag_system.query(
        question,
        knowledge_mode=mode,
        chat_history=state.history_of(username)[-state.MAX_HISTORY:],
        allowed_categories=allowed_categories,
    )
    elapsed = round(time.time() - start, 2)

    if result.get("error"):
        # Erro (ex.: Ollama fora do ar): antes a mensagem de erro era salva
        # no cache e devolvida como "resposta" nas perguntas seguintes.
        raise HTTPException(status_code=503, detail=result["answer"])

    return _finish_query(
        question, result["answer"], result["sources"], mode, elapsed, result.get("timings"),
        skip_cache_write=(allowed_categories is not None), username=username,
    )


def _finish_query(question, answer, sources, mode, elapsed, timings=None,
                  skip_cache_write=False, username=None) -> dict:
    """Histórico, cache e banco — comum a /api/query e /api/query/stream."""
    history = state.history_of(username)
    history.append({"question": question, "answer": answer})
    del history[:-state.MAX_HISTORY]

    # O cache semântico é compartilhado por todo mundo. Uma resposta gerada
    # com filtro de categoria (usuário comum) pode estar incompleta por faltar
    # contexto restrito — nunca pode ser servida depois para um admin ou outro
    # usuário com mais acesso. Só grava no cache quando NADA foi filtrado.
    if not skip_cache_write:
        state.cache.set(
            question=question, answer=answer, sources=sources,
            knowledge_mode=mode, model_name=state.selected_model,
        )

    interaction_id = state.db.save_interaction(
        question=question, answer=answer, sources=sources,
        model_used=state.selected_model, username=username,
    )

    return {
        "answer":         answer,
        "sources":        sources,
        "interaction_id": interaction_id,
        "elapsed_sec":    elapsed,
        "timings":        timings or {},
        "from_cache":     False,
        "knowledge_mode": mode,
        "model_used":     state.selected_model,
    }


# ─── /api/query/stream ────────────────────────────────────────────────────────
@app.post("/api/query/stream")
def query_stream(req: QueryRequest, request: Request):
    """
    Igual a /api/query, mas a resposta chega aos poucos (NDJSON: um JSON por linha).
      {"type": "token", "text": "..."}         — pedaço da resposta
      {"type": "done", ...campos do /api/query} — fim (já salvo em cache/banco)
      {"type": "error", "detail": "..."}       — falha (nada é salvo)
    O tempo total é o mesmo; o que muda é a primeira palavra aparecer em segundos.
    """
    question, mode = _prepare_query(req, request)  # erros de validação → HTTP 400 normal
    allowed_categories = get_allowed_categories(request)
    username = request.state.user["username"]

    def events():
        cached = None
        if allowed_categories is None:
            cached = _cached_response(question, mode, req.use_cache, username)
        if cached:
            yield json.dumps({"type": "done", **cached}, ensure_ascii=False) + "\n"
            return

        start = time.time()
        for event in state.rag_system.query_stream(
            question,
            knowledge_mode=mode,
            chat_history=state.history_of(username)[-state.MAX_HISTORY:],
            allowed_categories=allowed_categories,
        ):
            if event["type"] == "done":
                elapsed = round(time.time() - start, 2)
                final = _finish_query(
                    question, event["answer"], event["sources"], mode, elapsed, event.get("timings"),
                    skip_cache_write=(allowed_categories is not None), username=username,
                )
                yield json.dumps({"type": "done", **final}, ensure_ascii=False) + "\n"
            else:
                yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


# ─── /api/feedback ────────────────────────────────────────────────────────────
@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest, request: Request):
    has_rating  = req.is_helpful is not None
    has_comment = bool(req.comment and req.comment.strip())
    if not has_rating and not has_comment:
        raise HTTPException(status_code=400, detail="Adicione uma avaliação ou comentário.")
    if not state.db.interaction_exists(req.interaction_id):
        raise HTTPException(status_code=404, detail="Interação não encontrada.")
    user = request.state.user
    owner = state.db.get_interaction_owner(req.interaction_id)
    if user["role"] != "admin" and owner != user["username"]:
        raise HTTPException(status_code=403, detail="Você só pode avaliar as suas próprias respostas.")

    state.db.save_feedback(
        interaction_id=req.interaction_id,
        is_helpful=req.is_helpful,
        comment=(req.comment or "").strip(),
    )
    return {"success": True}


# ─── /api/chat/reset ──────────────────────────────────────────────────────────
@app.post("/api/chat/reset")
def chat_reset(request: Request):
    """Limpa o histórico de conversa do usuário."""
    state.chat_histories.pop(request.state.user["username"], None)
    return {"success": True}


# ─── /api/documents ───────────────────────────────────────────────────────────
def _safe_relative_path(rel_path: str) -> Path:
    """
    Resolve um caminho relativo dentro de DOCS_DIR, bloqueando path traversal
    ("../../server.py"). Levanta HTTPException(400) se o alvo escapar da pasta.
    """
    base = Path(DOCS_DIR).resolve()
    target = (base / rel_path).resolve()
    if base not in target.parents and target != base:
        raise HTTPException(status_code=400, detail="Caminho inválido.")
    return target


@app.get("/api/documents")
def get_documents(request: Request):
    allowed = get_allowed_categories(request)
    docs = list_documents(DOCS_DIR)
    result = []
    for d in docs:
        category = get_document_category(d, DOCS_DIR)
        if allowed is not None and category != GENERAL_CATEGORY and category not in allowed:
            continue
        rel = Path(d).resolve().relative_to(Path(DOCS_DIR).resolve()).as_posix()
        result.append({"name": os.path.basename(d), "category": category, "path": rel})
    return {"documents": result, "count": len(result)}


@app.delete("/api/documents")
def delete_document(path: str, request: Request):
    """
    Remove um documento da base (admin apenas). `path` é o caminho relativo
    a data/documents/ devolvido por GET /api/documents (ex.: "fraude/a.pdf").
    Dispara rebuild automático.
    """
    require_admin(request)
    target = _safe_relative_path(path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Arquivo '{path}' não encontrado.")
    target.unlink()
    logger.info(f"🗑 Documento removido: {path}")
    # Rebuild só se ainda houver documentos
    remaining = list_documents(DOCS_DIR)
    if remaining:
        threading.Thread(target=_rebuild_after_sync, args=("delete",), daemon=True).start()
    else:
        # Sem documentos — reseta o sistema e descarta respostas antigas
        state.rebuild_status  = "idle"
        state.rebuild_message = ""
        state.cache.clear()
        if state.rag_system:
            try:
                state.rag_system.reset()
            except Exception as e:
                logger.error(f"Erro ao resetar RAGSystem: {e}")
    return {"success": True, "deleted": path, "rebuild_started": bool(remaining)}


def _sanitize_categories(names) -> list:
    """
    Normaliza como o upload normaliza o nome da pasta. Sem isso, dar a um
    usuário a categoria "Fraude" não liberaria a pasta "fraude".
    """
    cleaned = {_sanitize_category(n) for n in names if n and n.strip()}
    cleaned.discard(GENERAL_CATEGORY)   # "geral" já é liberado para todos
    return sorted(cleaned)


def _sanitize_category(name: str) -> str:
    """Normaliza o nome de uma categoria/pasta nova: minúsculas, sem espaços/acentos estranhos."""
    import re, unicodedata
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return name or GENERAL_CATEGORY


@app.post("/api/upload")
async def upload_files(
    request: Request,
    files: List[UploadFile] = File(...),
    category: str = Form(GENERAL_CATEGORY),
):
    allowed = get_allowed_categories(request)
    category = GENERAL_CATEGORY if category == GENERAL_CATEGORY else _sanitize_category(category)

    # Usuário comum só pode enviar para uma categoria à qual já tem acesso
    # (não pode criar categoria nova nem enviar para uma que não é sua).
    if allowed is not None and category != GENERAL_CATEGORY and category not in allowed:
        raise HTTPException(
            status_code=403,
            detail=f"Você não tem permissão para enviar documentos para '{category}'."
        )

    allowed_fmt = {".pdf", ".txt", ".docx", ".md"}
    dest = Path(DOCS_DIR) if category == GENERAL_CATEGORY else Path(DOCS_DIR) / category
    dest.mkdir(parents=True, exist_ok=True)
    saved, rejected = [], []
    for f in files:
        # Só o nome do arquivo: impede path traversal ("../../server.py")
        name = Path(f.filename or "").name
        ext = Path(name).suffix.lower()
        if not name or ext not in allowed_fmt:
            rejected.append(f.filename)
            continue
        if allowed is not None and (dest / name).exists():
            # Usuário comum não substitui documento já existente (ex.: um
            # arquivo do admin em "geral" com o mesmo nome)
            rejected.append(f.filename)
            continue
        (dest / name).write_bytes(await f.read())
        saved.append(name)
    if saved:
        threading.Thread(target=_rebuild_after_sync, args=("upload",), daemon=True).start()
    return {"saved": saved, "rejected": rejected, "total": len(saved), "rebuild_started": bool(saved)}


# ─── /api/stats ───────────────────────────────────────────────────────────────
@app.get("/api/stats")
def get_stats():
    stats = state.db.get_statistics()
    cache_stats = state.cache.get_statistics()
    return {
        "total_interactions": stats.get("total_interactions", 0),
        "helpful_count":      stats.get("helpful_count", 0),
        "not_helpful_count":  stats.get("not_helpful_count", 0),
        "helpful_rate":       stats.get("helpful_rate", 0),
        "cache": {
            "cached_responses": cache_stats.get("cached_responses", 0),
            "hit_rate":         cache_stats.get("hit_rate", 0),
        },
    }


@app.post("/api/cache/clear")
def cache_clear(request: Request):
    require_admin(request)
    state.cache.clear()
    return {"success": True}


# ─── /api/learning ────────────────────────────────────────────────────────────
@app.get("/api/learning/status")
def learning_status():
    try:
        from src.learning.learning_store import LearningStore
        store   = LearningStore()
        summary = store.get_summary()
        pending = state.db.get_unprocessed_feedback_count()
        return {
            "rules_count":    summary.get("rules_count", 0),
            "examples_count": summary.get("examples_count", 0),
            "pending_feedback": pending,
        }
    except Exception as e:
        return {"rules_count": 0, "examples_count": 0, "pending_feedback": 0, "error": str(e)}


@app.post("/api/learn")
def run_learning(request: Request):
    require_admin(request)
    try:
        from src.learning.feedback_learner import FeedbackLearner
        learner = FeedbackLearner(ollama_model=state.selected_model)
        result  = learner.analyze_feedback()
        if state.rag_system and state.rag_system.llm_chain:
            state.rag_system.llm_chain.reload_learning()
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/learning/reset")
def reset_learning(request: Request):
    require_admin(request)
    try:
        from src.learning.learning_store import LearningStore
        LearningStore().clear_all()  # reset() não existe: a rota sempre dava 500
        return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── /api/settings ────────────────────────────────────────────────────────────
@app.post("/api/settings/model")
def change_model(req: ModelChangeRequest, request: Request):
    require_admin(request)
    if req.model not in AVAILABLE_MODELS:
        raise HTTPException(status_code=400, detail="Modelo desconhecido.")
    state.selected_model = req.model
    if state.rag_system:
        try:
            state.rag_system.change_model(req.model)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Modelo salvo, falha em runtime: {e}")
    return {"success": True, "model": req.model}


@app.post("/api/settings/mode")
def change_mode(req: ModeChangeRequest, request: Request):
    require_admin(request)
    if req.mode not in KNOWLEDGE_MODES:
        raise HTTPException(status_code=400, detail="Modo desconhecido.")
    state.knowledge_mode = req.mode
    if state.rag_system:
        try:
            state.rag_system.change_knowledge_mode(req.mode)
        except Exception:
            pass
    return {"success": True, "mode": req.mode}


# ─── Google Drive ─────────────────────────────────────────────────────────────
from src.connectors.google_drive import GoogleDriveConnector
_drive = GoogleDriveConnector(docs_dir=DOCS_DIR)


@app.get("/api/drive/status")
def drive_status(request: Request):
    require_admin(request)
    return _drive.get_status()


@app.get("/api/drive/auth")
def drive_auth(request: Request):
    require_admin(request)
    if not _drive.has_credentials_file():
        raise HTTPException(
            status_code=400,
            detail="Arquivo config/google_credentials.json não encontrado. "
                   "Configure as credenciais OAuth2 do Google primeiro."
        )
    url = _drive.get_auth_url()
    return {"auth_url": url}


@app.get("/api/drive/callback")
def drive_callback(code: str):
    success = _drive.handle_callback(code)
    if not success:
        raise HTTPException(status_code=400, detail="Falha na autorização OAuth2.")
    # Redireciona de volta para o frontend
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/?drive_connected=1")


@app.get("/api/drive/files")
def drive_list_files(request: Request, folder_id: Optional[str] = None):
    require_admin(request)
    if not _drive.is_authenticated():
        raise HTTPException(status_code=401, detail="Google Drive não autenticado.")
    return {"files": _drive.list_files(folder_id=folder_id)}


@app.post("/api/drive/sync")
def drive_sync(request: Request, folder_id: Optional[str] = None):
    require_admin(request)
    if not _drive.is_authenticated():
        raise HTTPException(status_code=401, detail="Google Drive não autenticado.")
    result = _drive.sync(folder_id=folder_id)
    if result.get("total", 0) > 0:
        threading.Thread(target=_rebuild_after_sync, args=("Google Drive",), daemon=True).start()
    return {**result, "rebuild_started": result.get("total", 0) > 0}


@app.post("/api/drive/disconnect")
def drive_disconnect(request: Request):
    require_admin(request)
    _drive.revoke()
    return {"success": True}


# ─── Confluence ────────────────────────────────────────────────────────────────
from src.connectors.confluence import ConfluenceConnector
_confluence = ConfluenceConnector(docs_dir=DOCS_DIR)


class ConfluenceConfigRequest(BaseModel):
    url:   str
    email: str
    token: str


@app.get("/api/confluence/status")
def confluence_status(request: Request):
    require_admin(request)
    return _confluence.get_status()


@app.post("/api/confluence/config")
def confluence_config(req: ConfluenceConfigRequest, request: Request):
    require_admin(request)
    _confluence.save_config(req.url, req.email, req.token)
    status = _confluence.get_status()
    if not status["connected"]:
        raise HTTPException(status_code=400, detail="Configuração salva, mas não foi possível conectar. Verifique URL, email e token.")
    return {"success": True, "status": status}


@app.get("/api/confluence/spaces")
def confluence_spaces(request: Request):
    require_admin(request)
    if not _confluence.is_configured():
        raise HTTPException(status_code=400, detail="Confluence não configurado.")
    return {"spaces": _confluence.list_spaces()}


@app.get("/api/confluence/pages")
def confluence_pages(space_key: str, request: Request, limit: int = 50):
    require_admin(request)
    if not _confluence.is_configured():
        raise HTTPException(status_code=400, detail="Confluence não configurado.")
    return {"pages": _confluence.list_pages(space_key, limit=limit)}


@app.post("/api/confluence/sync")
def confluence_sync(space_key: str, request: Request, max_pages: int = 100):
    require_admin(request)
    if not _confluence.is_configured():
        raise HTTPException(status_code=400, detail="Confluence não configurado.")
    result = _confluence.sync_space(space_key, max_pages=max_pages)
    if result.get("total", 0) > 0:
        threading.Thread(target=_rebuild_after_sync, args=("Confluence",), daemon=True).start()
    return {**result, "rebuild_started": result.get("total", 0) > 0}


@app.post("/api/confluence/sync-page")
def confluence_sync_page(page_id: str, request: Request):
    require_admin(request)
    if not _confluence.is_configured():
        raise HTTPException(status_code=400, detail="Confluence não configurado.")
    return _confluence.sync_page(page_id)


# ─── Web Scraper ──────────────────────────────────────────────────────────────
from src.connectors.web_scraper import WebScraperConnector
_scraper = WebScraperConnector(docs_dir=DOCS_DIR)

class ScrapeRequest(BaseModel):
    url:       str
    depth:     int   = 0
    max_pages: int   = 50

@app.get("/api/scraper/status")
def scraper_status(request: Request):
    require_admin(request)
    return {"available": True, "docs_dir": DOCS_DIR}

@app.post("/api/scraper/sync")
def scraper_sync(req: ScrapeRequest, request: Request):
    require_admin(request)
    if not req.url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL inválida. Use http:// ou https://")
    depth = max(0, min(req.depth, 3))
    max_p = max(1, min(req.max_pages, 100))
    try:
        result = _scraper.sync(url=req.url, depth=depth, max_pages=max_p)
        if result.get("total", 0) > 0:
            threading.Thread(target=_rebuild_after_sync, args=("Web Scraper",), daemon=True).start()
        return {**result, "rebuild_started": result.get("total", 0) > 0}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Frontend ─────────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse(str(FRONT_DIR / "index.html"))

# Serve arquivos estáticos da pasta frontend (CSS, JS, imagens, se houver)
if FRONT_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONT_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)