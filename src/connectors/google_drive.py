# src/connectors/google_drive.py
"""
Conector Google Drive para o RAG System.

Fluxo OAuth2:
  1. /api/drive/auth       → retorna URL de autorização do Google
  2. Usuário autoriza no browser → Google redireciona para /api/drive/callback
  3. /api/drive/sync       → lista arquivos e baixa para data/documents/

Dependências:
    pip install google-auth google-auth-oauthlib google-api-python-client

Configuração:
  - Crie um projeto em console.cloud.google.com
  - Ative a Google Drive API
  - Crie credenciais OAuth2 (tipo: Aplicativo da web)
  - Adicione http://localhost:8000/api/drive/callback como URI de redirecionamento
  - Baixe o JSON de credenciais e salve como config/google_credentials.json
"""
import io
import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

CREDENTIALS_FILE = Path("config/google_credentials.json")
TOKEN_FILE       = Path("config/google_token.json")
SCOPES           = ["https://www.googleapis.com/auth/drive.readonly"]
REDIRECT_URI     = "http://localhost:8000/api/drive/callback"

# Formatos suportados: mapa mime-type → extensão
SUPPORTED_MIME = {
    "application/pdf":                                                  ".pdf",
    "text/plain":                                                       ".txt",
    "text/markdown":                                                    ".md",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    # Google Docs exportados como txt
    "application/vnd.google-apps.document":                            ".txt",
}


class GoogleDriveConnector:
    """Gerencia autenticação OAuth2 e download de arquivos do Google Drive."""

    def __init__(self, docs_dir: str = "data/documents"):
        self.docs_dir = Path(docs_dir)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self._creds = None

    # ─── Verificações ──────────────────────────────────────────────────────────

    def has_credentials_file(self) -> bool:
        """Verifica se o arquivo de credenciais OAuth foi configurado."""
        return CREDENTIALS_FILE.exists()

    def is_authenticated(self) -> bool:
        """Verifica se já existe token salvo e válido."""
        try:
            creds = self._load_token()
            return creds is not None and creds.valid
        except Exception:
            return False

    def get_status(self) -> dict:
        return {
            "configured":     self.has_credentials_file(),
            "authenticated":  self.is_authenticated(),
            "token_file":     str(TOKEN_FILE),
            "credentials_file": str(CREDENTIALS_FILE),
        }

    # ─── OAuth2 ────────────────────────────────────────────────────────────────

    def get_auth_url(self) -> str:
        """Gera a URL de autorização do Google."""
        from google_auth_oauthlib.flow import Flow
        flow = Flow.from_client_secrets_file(
            str(CREDENTIALS_FILE),
            scopes=SCOPES,
            redirect_uri=REDIRECT_URI,
        )
        auth_url, _ = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="consent",
        )
        # Salva o flow state para o callback
        TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        (TOKEN_FILE.parent / "drive_flow_state.json").write_text(
            json.dumps({"redirect_uri": REDIRECT_URI})
        )
        return auth_url

    def handle_callback(self, code: str) -> bool:
        """Troca o código de autorização pelo token e salva em disco."""
        try:
            from google_auth_oauthlib.flow import Flow
            flow = Flow.from_client_secrets_file(
                str(CREDENTIALS_FILE),
                scopes=SCOPES,
                redirect_uri=REDIRECT_URI,
            )
            flow.fetch_token(code=code)
            creds = flow.credentials
            TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
            TOKEN_FILE.write_text(creds.to_json())
            logger.info("✅ Token Google Drive salvo.")
            return True
        except Exception as e:
            logger.error(f"Erro no callback OAuth: {e}")
            return False

    def revoke(self):
        """Remove o token salvo (desconecta)."""
        if TOKEN_FILE.exists():
            TOKEN_FILE.unlink()
        self._creds = None

    def _load_token(self):
        """Carrega token do disco, refreshando se necessário."""
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request

        if not TOKEN_FILE.exists():
            return None

        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            TOKEN_FILE.write_text(creds.to_json())
        return creds

    def _get_service(self):
        from googleapiclient.discovery import build
        creds = self._load_token()
        if not creds or not creds.valid:
            raise RuntimeError("Não autenticado. Faça a autorização OAuth2 primeiro.")
        return build("drive", "v3", credentials=creds)

    # ─── Listagem e download ───────────────────────────────────────────────────

    def list_files(self, folder_id: Optional[str] = None, max_results: int = 50) -> list:
        """Lista arquivos suportados no Drive (ou em uma pasta específica)."""
        service = self._get_service()

        mime_filter = " or ".join(
            f"mimeType='{m}'" for m in SUPPORTED_MIME
        )
        query = f"({mime_filter}) and trashed=false"
        if folder_id:
            query += f" and '{folder_id}' in parents"

        result = service.files().list(
            q=query,
            pageSize=max_results,
            fields="files(id, name, mimeType, modifiedTime, size)",
        ).execute()

        files = result.get("files", [])
        return [
            {
                "id":       f["id"],
                "name":     f["name"],
                "mimeType": f["mimeType"],
                "modified": f.get("modifiedTime", ""),
                "size":     f.get("size", "?"),
                "ext":      SUPPORTED_MIME.get(f["mimeType"], ""),
            }
            for f in files
        ]

    def download_file(self, file_id: str, file_name: str, mime_type: str) -> Path:
        """Baixa um arquivo do Drive para data/documents/."""
        from googleapiclient.http import MediaIoBaseDownload

        service = self._get_service()
        ext = SUPPORTED_MIME.get(mime_type, ".txt")

        # Google Docs são exportados como texto
        if mime_type == "application/vnd.google-apps.document":
            request = service.files().export_media(
                fileId=file_id,
                mimeType="text/plain",
            )
        else:
            request = service.files().get_media(fileId=file_id)

        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

        # Nome do arquivo: sanitiza e garante extensão correta
        safe_name = "".join(c for c in Path(file_name).stem if c.isalnum() or c in " _-")
        dest = self.docs_dir / f"gdrive_{safe_name}{ext}"
        dest.write_bytes(buf.getvalue())
        logger.info(f"  ✅ Baixado: {dest.name}")
        return dest

    def sync(self, folder_id: Optional[str] = None) -> dict:
        """
        Sincroniza arquivos do Drive para data/documents/.
        Retorna resumo do que foi baixado.
        """
        logger.info("🔄 Sincronizando Google Drive...")
        files = self.list_files(folder_id=folder_id)

        downloaded, skipped, failed = [], [], []
        for f in files:
            try:
                path = self.download_file(f["id"], f["name"], f["mimeType"])
                downloaded.append({"name": f["name"], "saved_as": path.name})
            except Exception as e:
                logger.error(f"  ❌ Erro ao baixar {f['name']}: {e}")
                failed.append({"name": f["name"], "error": str(e)})

        logger.info(f"✅ Drive sync: {len(downloaded)} baixados, {len(failed)} erros.")
        return {
            "downloaded": downloaded,
            "failed":     failed,
            "total":      len(downloaded),
        }
