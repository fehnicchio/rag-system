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

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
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
from src.utils import list_documents, load_config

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
        # Histórico de conversa (últimas N trocas)
        self.chat_history: list = []
        self.MAX_HISTORY = 6   # últimas 6 trocas (12 mensagens)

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
def get_status():
    s = state.rag_system.get_status() if state.rag_system else None
    docs = list_documents(DOCS_DIR)
    return {
        "initialized":      state.rag_system is not None,
        "system_ready":     bool(s and s["system_ready"]),
        "vector_store_ready": bool(s and s["vector_store_ready"]),
        "model":            state.selected_model,
        "knowledge_mode":   state.knowledge_mode,
        "documents_count":  len(docs),
        "documents":        [os.path.basename(d) for d in docs],
    }


# ─── /api/init — inicialização manual (fallback se lifespan falhou) ──────────
@app.post("/api/init")
def initialize(req: InitRequest):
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
def build_knowledge_base():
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
def _prepare_query(req: "QueryRequest") -> tuple:
    """Valida a pergunta, aplica troca de modelo e retorna (question, mode)."""
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Pergunta vazia.")
    if not state.rag_system or not state.rag_system.get_status()["system_ready"]:
        raise HTTPException(status_code=400, detail="Sistema não está pronto. Construa a base de conhecimento primeiro.")

    # Permite trocar modelo/modo por query sem mudar o estado global
    if req.model_name and req.model_name != state.selected_model:
        try:
            state.rag_system.change_model(req.model_name)
            state.selected_model = req.model_name
        except Exception:
            pass

    return question, req.knowledge_mode or state.knowledge_mode


def _cached_response(question: str, mode: str, use_cache: bool):
    """Resposta do cache semântico (no formato do /api/query) ou None."""
    if not use_cache:
        return None
    cached = state.cache.get_semantic(
        question, knowledge_mode=mode, model_name=state.selected_model
    )
    if not cached:
        return None
    interaction_id = state.db.save_interaction(
        question=question, answer=cached["answer"], sources=cached["sources"], model_used="cache"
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
def query(req: QueryRequest):
    question, mode = _prepare_query(req)

    cached = _cached_response(question, mode, req.use_cache)
    if cached:
        return cached

    start  = time.time()
    result = state.rag_system.query(
        question,
        knowledge_mode=mode,
        chat_history=state.chat_history[-state.MAX_HISTORY:],
    )
    elapsed = round(time.time() - start, 2)

    if result.get("error"):
        # Erro (ex.: Ollama fora do ar): antes a mensagem de erro era salva
        # no cache e devolvida como "resposta" nas perguntas seguintes.
        raise HTTPException(status_code=503, detail=result["answer"])

    return _finish_query(
        question, result["answer"], result["sources"], mode, elapsed, result.get("timings")
    )


def _finish_query(question, answer, sources, mode, elapsed, timings=None) -> dict:
    """Histórico, cache e banco — comum a /api/query e /api/query/stream."""
    state.chat_history.append({"question": question, "answer": answer})
    if len(state.chat_history) > state.MAX_HISTORY:
        state.chat_history = state.chat_history[-state.MAX_HISTORY:]

    state.cache.set(
        question=question, answer=answer, sources=sources,
        knowledge_mode=mode, model_name=state.selected_model,
    )

    interaction_id = state.db.save_interaction(
        question=question, answer=answer, sources=sources, model_used=state.selected_model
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
def query_stream(req: QueryRequest):
    """
    Igual a /api/query, mas a resposta chega aos poucos (NDJSON: um JSON por linha).
      {"type": "token", "text": "..."}         — pedaço da resposta
      {"type": "done", ...campos do /api/query} — fim (já salvo em cache/banco)
      {"type": "error", "detail": "..."}       — falha (nada é salvo)
    O tempo total é o mesmo; o que muda é a primeira palavra aparecer em segundos.
    """
    question, mode = _prepare_query(req)  # erros de validação → HTTP 400 normal

    def events():
        cached = _cached_response(question, mode, req.use_cache)
        if cached:
            yield json.dumps({"type": "done", **cached}, ensure_ascii=False) + "\n"
            return

        start = time.time()
        for event in state.rag_system.query_stream(
            question,
            knowledge_mode=mode,
            chat_history=state.chat_history[-state.MAX_HISTORY:],
        ):
            if event["type"] == "done":
                elapsed = round(time.time() - start, 2)
                final = _finish_query(
                    question, event["answer"], event["sources"], mode, elapsed, event.get("timings")
                )
                yield json.dumps({"type": "done", **final}, ensure_ascii=False) + "\n"
            else:
                yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


# ─── /api/feedback ────────────────────────────────────────────────────────────
@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest):
    has_rating  = req.is_helpful is not None
    has_comment = bool(req.comment and req.comment.strip())
    if not has_rating and not has_comment:
        raise HTTPException(status_code=400, detail="Adicione uma avaliação ou comentário.")
    if not state.db.interaction_exists(req.interaction_id):
        raise HTTPException(status_code=404, detail="Interação não encontrada.")

    state.db.save_feedback(
        interaction_id=req.interaction_id,
        is_helpful=req.is_helpful,
        comment=(req.comment or "").strip(),
    )
    return {"success": True}


# ─── /api/chat/reset ──────────────────────────────────────────────────────────
@app.post("/api/chat/reset")
def chat_reset():
    """Limpa o histórico de conversa da sessão atual."""
    state.chat_history = []
    return {"success": True}


# ─── /api/documents ───────────────────────────────────────────────────────────
@app.get("/api/documents")
def get_documents():
    docs = list_documents(DOCS_DIR)
    names = [os.path.basename(d) for d in docs]
    return {"documents": [{"name": n} for n in names], "count": len(names)}


@app.delete("/api/documents/{filename}")
def delete_document(filename: str):
    """Remove um documento da base. Dispara rebuild automático."""
    # Segurança: impede path traversal
    safe = Path(filename).name
    target = Path(DOCS_DIR) / safe
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Arquivo '{safe}' não encontrado.")
    target.unlink()
    logger.info(f"🗑 Documento removido: {safe}")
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
    return {"success": True, "deleted": safe, "rebuild_started": bool(remaining)}


@app.post("/api/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    allowed = {".pdf", ".txt", ".docx", ".md"}
    dest    = Path(DOCS_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    saved, rejected = [], []
    for f in files:
        # Só o nome do arquivo: impede path traversal ("../../server.py")
        name = Path(f.filename or "").name
        ext = Path(name).suffix.lower()
        if not name or ext not in allowed:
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
def cache_clear():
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
def run_learning():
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
def reset_learning():
    try:
        from src.learning.learning_store import LearningStore
        LearningStore().clear_all()  # reset() não existe: a rota sempre dava 500
        return {"success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── /api/settings ────────────────────────────────────────────────────────────
@app.post("/api/settings/model")
def change_model(req: ModelChangeRequest):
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
def change_mode(req: ModeChangeRequest):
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
def drive_status():
    return _drive.get_status()


@app.get("/api/drive/auth")
def drive_auth():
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
def drive_list_files(folder_id: Optional[str] = None):
    if not _drive.is_authenticated():
        raise HTTPException(status_code=401, detail="Google Drive não autenticado.")
    return {"files": _drive.list_files(folder_id=folder_id)}


@app.post("/api/drive/sync")
def drive_sync(folder_id: Optional[str] = None):
    if not _drive.is_authenticated():
        raise HTTPException(status_code=401, detail="Google Drive não autenticado.")
    result = _drive.sync(folder_id=folder_id)
    if result.get("total", 0) > 0:
        threading.Thread(target=_rebuild_after_sync, args=("Google Drive",), daemon=True).start()
    return {**result, "rebuild_started": result.get("total", 0) > 0}


@app.post("/api/drive/disconnect")
def drive_disconnect():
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
def confluence_status():
    return _confluence.get_status()


@app.post("/api/confluence/config")
def confluence_config(req: ConfluenceConfigRequest):
    _confluence.save_config(req.url, req.email, req.token)
    status = _confluence.get_status()
    if not status["connected"]:
        raise HTTPException(status_code=400, detail="Configuração salva, mas não foi possível conectar. Verifique URL, email e token.")
    return {"success": True, "status": status}


@app.get("/api/confluence/spaces")
def confluence_spaces():
    if not _confluence.is_configured():
        raise HTTPException(status_code=400, detail="Confluence não configurado.")
    return {"spaces": _confluence.list_spaces()}


@app.get("/api/confluence/pages")
def confluence_pages(space_key: str, limit: int = 50):
    if not _confluence.is_configured():
        raise HTTPException(status_code=400, detail="Confluence não configurado.")
    return {"pages": _confluence.list_pages(space_key, limit=limit)}


@app.post("/api/confluence/sync")
def confluence_sync(space_key: str, max_pages: int = 100):
    if not _confluence.is_configured():
        raise HTTPException(status_code=400, detail="Confluence não configurado.")
    result = _confluence.sync_space(space_key, max_pages=max_pages)
    if result.get("total", 0) > 0:
        threading.Thread(target=_rebuild_after_sync, args=("Confluence",), daemon=True).start()
    return {**result, "rebuild_started": result.get("total", 0) > 0}


@app.post("/api/confluence/sync-page")
def confluence_sync_page(page_id: str):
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
def scraper_status():
    return {"available": True, "docs_dir": DOCS_DIR}

@app.post("/api/scraper/sync")
def scraper_sync(req: ScrapeRequest):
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