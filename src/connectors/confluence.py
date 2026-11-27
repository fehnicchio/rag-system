# src/connectors/confluence.py
"""
Conector Confluence para o RAG System.

Suporta Confluence Cloud e Server/Data Center via API REST.

Configuração (via frontend ou variáveis de ambiente):
  CONFLUENCE_URL   = https://sua-empresa.atlassian.net
  CONFLUENCE_EMAIL = seu@email.com
  CONFLUENCE_TOKEN = token de API (https://id.atlassian.com/manage-profile/security/api-tokens)

Para Confluence Server/Data Center:
  CONFLUENCE_URL   = https://confluence.suaempresa.com
  CONFLUENCE_EMAIL = seu_usuario
  CONFLUENCE_TOKEN = sua_senha  (ou Personal Access Token)

Dependências:
    pip install requests beautifulsoup4
"""
import logging
import os
import re
from pathlib import Path
from typing import Optional

import requests
from requests.auth import HTTPBasicAuth

logger = logging.getLogger(__name__)

CONFIG_FILE = Path("config/confluence_config.json")


class ConfluenceConnector:
    """Puxa páginas do Confluence e salva como .txt em data/documents/."""

    def __init__(self, docs_dir: str = "data/documents"):
        self.docs_dir = Path(docs_dir)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self._config: dict = self._load_config()

    # ─── Configuração ──────────────────────────────────────────────────────────

    def _load_config(self) -> dict:
        """Carrega config salva ou variáveis de ambiente."""
        import json
        if CONFIG_FILE.exists():
            try:
                return json.loads(CONFIG_FILE.read_text())
            except Exception:
                pass
        return {
            "url":   os.getenv("CONFLUENCE_URL", ""),
            "email": os.getenv("CONFLUENCE_EMAIL", ""),
            "token": os.getenv("CONFLUENCE_TOKEN", ""),
        }

    def save_config(self, url: str, email: str, token: str):
        """Salva credenciais em disco (token armazenado localmente)."""
        import json
        cfg = {"url": url.rstrip("/"), "email": email, "token": token}
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(cfg, indent=2))
        self._config = cfg
        logger.info("✅ Configuração Confluence salva.")

    def is_configured(self) -> bool:
        return bool(
            self._config.get("url")
            and self._config.get("email")
            and self._config.get("token")
        )

    def get_status(self) -> dict:
        configured = self.is_configured()
        connected  = False
        spaces     = []
        if configured:
            try:
                spaces    = self.list_spaces(limit=1)
                connected = True
            except Exception:
                pass
        return {
            "configured": configured,
            "connected":  connected,
            "url":        self._config.get("url", ""),
            "email":      self._config.get("email", ""),
        }

    # ─── API helpers ───────────────────────────────────────────────────────────

    def _auth(self) -> HTTPBasicAuth:
        return HTTPBasicAuth(self._config["email"], self._config["token"])

    def _get(self, path: str, params: dict = None) -> dict:
        base = self._config["url"].rstrip("/")
        url  = f"{base}/wiki/rest/api{path}"
        resp = requests.get(url, auth=self._auth(), params=params or {}, timeout=15)
        resp.raise_for_status()
        return resp.json()

    # ─── Listagem ──────────────────────────────────────────────────────────────

    def list_spaces(self, limit: int = 25) -> list:
        """Lista todos os espaços acessíveis."""
        data = self._get("/space", {"limit": limit, "type": "global"})
        return [
            {"key": s["key"], "name": s["name"]}
            for s in data.get("results", [])
        ]

    def list_pages(self, space_key: str, limit: int = 50) -> list:
        """Lista páginas de um espaço."""
        data = self._get(
            "/content",
            {
                "spaceKey": space_key,
                "type":     "page",
                "limit":    limit,
                "expand":   "version",
            },
        )
        return [
            {
                "id":       p["id"],
                "title":    p["title"],
                "modified": p.get("version", {}).get("when", ""),
            }
            for p in data.get("results", [])
        ]

    # ─── Download e conversão ──────────────────────────────────────────────────

    def _html_to_text(self, html: str) -> str:
        """Converte HTML do Confluence em texto limpo."""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            # Remove scripts e estilos
            for tag in soup(["script", "style", "ac:structured-macro"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
        except ImportError:
            # Fallback sem beautifulsoup4
            text = re.sub(r"<[^>]+>", " ", html)

        # Limpa linhas em branco excessivas
        lines = [l.strip() for l in text.splitlines()]
        return "\n".join(l for l in lines if l)

    def download_page(self, page_id: str, title: str) -> Path:
        """Baixa o conteúdo de uma página e salva como .txt."""
        data   = self._get(f"/content/{page_id}", {"expand": "body.storage"})
        html   = data.get("body", {}).get("storage", {}).get("value", "")
        text   = self._html_to_text(html)

        safe   = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")
        dest   = self.docs_dir / f"confluence_{safe[:60]}.txt"
        dest.write_text(f"# {title}\n\n{text}", encoding="utf-8")
        logger.info(f"  ✅ Salvo: {dest.name}")
        return dest

    def sync_space(self, space_key: str, max_pages: int = 100) -> dict:
        """
        Sincroniza todas as páginas de um espaço Confluence.
        Retorna resumo do que foi baixado.
        """
        logger.info(f"🔄 Sincronizando espaço Confluence: {space_key}...")
        pages = self.list_pages(space_key, limit=max_pages)

        downloaded, failed = [], []
        for page in pages:
            try:
                path = self.download_page(page["id"], page["title"])
                downloaded.append({"title": page["title"], "saved_as": path.name})
            except Exception as e:
                logger.error(f"  ❌ Erro em '{page['title']}': {e}")
                failed.append({"title": page["title"], "error": str(e)})

        logger.info(f"✅ Confluence sync: {len(downloaded)} páginas, {len(failed)} erros.")
        return {
            "space_key":  space_key,
            "downloaded": downloaded,
            "failed":     failed,
            "total":      len(downloaded),
        }

    def sync_page(self, page_id: str) -> dict:
        """Sincroniza uma única página pelo ID."""
        data  = self._get(f"/content/{page_id}")
        title = data.get("title", page_id)
        try:
            path = self.download_page(page_id, title)
            return {"success": True, "saved_as": path.name, "title": title}
        except Exception as e:
            return {"success": False, "error": str(e), "title": title}
