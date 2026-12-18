# src/auth/auth_manager.py
"""
Autenticação própria, sem dependências externas (sem PyJWT/bcrypt).

- Senhas: hash PBKDF2-HMAC-SHA256 com salt aleatório por usuário.
- Sessão: token assinado (HMAC-SHA256) no estilo JWT simplificado —
  payload em base64 + assinatura, com expiração embutida. O segredo
  (SECRET_KEY) é gerado uma vez e salvo em disco; se for perdido ou
  trocado, todos os tokens emitidos antes deixam de ser válidos
  (força um novo login — não é uma falha, é o comportamento esperado).

Formato do token: "<payload_b64>.<assinatura_hex>"
Payload: {"sub": username, "role": "admin"|"user", "exp": timestamp_unix}
"""
import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from pathlib import Path

logger = logging.getLogger(__name__)

SECRET_KEY_FILE = Path("data/.secret_key")   # fica fora do Git (.gitignore)
TOKEN_TTL_HOURS = 12

PBKDF2_ITERATIONS = 200_000
PBKDF2_ALGO       = "sha256"


# ─── Segredo de assinatura ──────────────────────────────────────────────────
def _load_or_create_secret() -> bytes:
    """Carrega o segredo de assinatura de tokens, gerando um na primeira vez."""
    SECRET_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    if SECRET_KEY_FILE.exists():
        return SECRET_KEY_FILE.read_bytes()
    secret = secrets.token_bytes(32)
    SECRET_KEY_FILE.write_bytes(secret)
    logger.info(f"🔑 Novo segredo de autenticação gerado em {SECRET_KEY_FILE}")
    return secret


_SECRET = None


def _get_secret() -> bytes:
    # Carregado no primeiro uso (não no import): os testes podem apontar
    # SECRET_KEY_FILE para um diretório temporário antes.
    global _SECRET
    if _SECRET is None:
        _SECRET = _load_or_create_secret()
    return _SECRET


# ─── Senhas ─────────────────────────────────────────────────────────────────
def hash_password(password: str) -> str:
    """Retorna 'salt_hex$hash_hex' para armazenar no banco."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        PBKDF2_ALGO, password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS
    ).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Compara a senha informada com o hash salvo (comparação em tempo constante)."""
    try:
        salt, digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    check = hashlib.pbkdf2_hmac(
        PBKDF2_ALGO, password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ITERATIONS
    ).hex()
    return hmac.compare_digest(check, digest)


# ─── Tokens de sessão ─────────────────────────────────────────────────────────
def _b64_encode(data: dict) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_decode(token_part: str) -> dict:
    padding = "=" * (-len(token_part) % 4)
    raw = base64.urlsafe_b64decode(token_part + padding)
    return json.loads(raw)


def _sign(payload_b64: str) -> str:
    return hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()


def create_token(username: str, role: str, ttl_hours: float = TOKEN_TTL_HOURS) -> str:
    payload = {
        "sub": username,
        "role": role,
        "exp": int(time.time()) + int(ttl_hours * 3600),
    }
    payload_b64 = _b64_encode(payload)
    signature   = _sign(payload_b64)
    return f"{payload_b64}.{signature}"


def verify_token(token: str) -> dict | None:
    """
    Valida assinatura e expiração. Retorna {"username", "role"} ou None.
    """
    if not token or "." not in token:
        return None
    payload_b64, signature = token.rsplit(".", 1)
    expected = _sign(payload_b64)
    if not hmac.compare_digest(expected, signature):
        return None
    try:
        payload = _b64_decode(payload_b64)
    except Exception:
        return None
    if payload.get("exp", 0) < time.time():
        return None
    username = payload.get("sub")
    role     = payload.get("role")
    if not username or role not in ("admin", "user"):
        return None
    return {"username": username, "role": role}
