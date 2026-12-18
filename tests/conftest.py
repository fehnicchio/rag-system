"""
Configuração global dos testes.

Roda antes de qualquer import do projeto: aponta banco, cache e segredo de
login para um diretório temporário. Sem isso, importar server.py criaria o
admin no banco REAL (data/rag_feedback.db), com uma senha que ficaria só na
saída do pytest.
"""
import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="rag-tests-")
os.environ.setdefault("RAG_DB_PATH", os.path.join(_TMP, "rag_feedback.db"))
os.environ.setdefault("RAG_CACHE_DB", os.path.join(_TMP, "response_cache.db"))
os.environ.setdefault("ADMIN_PASSWORD", "senha-de-teste-123")

from src.auth import auth_manager  # noqa: E402
from pathlib import Path           # noqa: E402

auth_manager.SECRET_KEY_FILE = Path(_TMP) / ".secret_key"
