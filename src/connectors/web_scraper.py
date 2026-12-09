# src/connectors/web_scraper.py
"""
Conector Web Scraper para o RAG System.

Baixa páginas web e as converte em texto limpo para a base de conhecimento.
Suporta URL única ou crawling recursivo (seguindo links internos até N níveis).

Dependências (já no requirements.txt):
    pip install requests beautifulsoup4
"""
import logging
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Tipos de conteúdo aceitos
ACCEPTED_CONTENT_TYPES = ("text/html", "application/xhtml+xml")

# Tags HTML cujo conteúdo é removido antes da extração de texto
NOISE_TAGS = [
    "script", "style", "nav", "header", "footer",
    "aside", "form", "noscript", "iframe", "svg",
]

# User-Agent genérico para evitar bloqueios simples
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; RAGSystemBot/1.0; "
        "+https://github.com/fehnicchio/rag-system)"
    )
}


class WebScraperConnector:
    """Faz scraping de páginas web e salva como .txt em data/documents/."""

    def __init__(self, docs_dir: str = "data/documents"):
        self.docs_dir = Path(docs_dir)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self._session = requests.Session()
        self._session.headers.update(HEADERS)

    # ─── Utilitários ───────────────────────────────────────────────────────────

    def _safe_filename(self, url: str) -> str:
        """Converte uma URL em nome de arquivo seguro."""
        parsed = urlparse(url)
        # domínio + path, sem query/fragment
        name = parsed.netloc + parsed.path
        name = re.sub(r"[^\w\-]", "_", name)
        name = re.sub(r"_+", "_", name).strip("_")
        return f"web_{name[:80]}.txt"

    def _same_domain(self, base_url: str, link: str) -> bool:
        """Verifica se um link pertence ao mesmo domínio da URL base."""
        return urlparse(base_url).netloc == urlparse(link).netloc

    def _normalize_url(self, url: str) -> str:
        """Remove fragment e trailing slash para evitar duplicatas."""
        parsed = urlparse(url)
        clean = parsed._replace(fragment="")
        return clean.geturl().rstrip("/")

    # ─── Extração de texto ─────────────────────────────────────────────────────

    def _html_to_text(self, html: str, url: str = "") -> str:
        """Converte HTML em texto limpo, removendo navegação e ruído."""
        soup = BeautifulSoup(html, "html.parser")

        # Remove tags de ruído
        for tag in soup(NOISE_TAGS):
            tag.decompose()

        # Tenta pegar o conteúdo principal (article, main, #content, etc.)
        main = (
            soup.find("article")
            or soup.find("main")
            or soup.find(id=re.compile(r"content|main|article", re.I))
            or soup.find(class_=re.compile(r"content|main|article|post", re.I))
            or soup.body
            or soup
        )

        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        text  = main.get_text(separator="\n") if main else soup.get_text(separator="\n")

        # Limpa linhas em branco excessivas
        lines = [l.strip() for l in text.splitlines()]
        body  = "\n".join(l for l in lines if l)

        header = f"# {title}\nFonte: {url}\n\n" if title else f"Fonte: {url}\n\n"
        return header + body

    def _extract_links(self, html: str, base_url: str) -> list:
        """Extrai links internos de uma página HTML."""
        soup  = BeautifulSoup(html, "html.parser")
        links = []
        for tag in soup.find_all("a", href=True):
            href = tag["href"].strip()
            # Ignora âncoras, mailto, javascript, etc.
            if href.startswith(("#", "mailto:", "javascript:", "tel:")):
                continue
            full = self._normalize_url(urljoin(base_url, href))
            if self._same_domain(base_url, full) and full not in links:
                links.append(full)
        return links

    # ─── Download de uma página ────────────────────────────────────────────────

    def fetch_page(self, url: str) -> Optional[tuple[str, str]]:
        """
        Baixa uma página e retorna (html, url_final).
        Retorna None se a página não for HTML ou houver erro.
        """
        try:
            resp = self._session.get(url, timeout=15, allow_redirects=True)
            resp.raise_for_status()
            ct = resp.headers.get("Content-Type", "")
            if not any(t in ct for t in ACCEPTED_CONTENT_TYPES):
                logger.debug(f"  ⏭ Ignorado (Content-Type: {ct}): {url}")
                return None
            return resp.text, resp.url
        except requests.RequestException as e:
            logger.warning(f"  ❌ Erro ao acessar {url}: {e}")
            return None

    def save_page(self, url: str) -> Optional[Path]:
        """Baixa uma URL, converte para texto e salva. Retorna o Path ou None."""
        result = self.fetch_page(url)
        if result is None:
            return None
        html, final_url = result
        text = self._html_to_text(html, final_url)
        dest = self.docs_dir / self._safe_filename(final_url)
        dest.write_text(text, encoding="utf-8")
        logger.info(f"  ✅ Salvo: {dest.name} ({len(text):,} chars)")
        return dest

    # ─── Sync ─────────────────────────────────────────────────────────────────

    def sync(
        self,
        url: str,
        depth: int = 0,
        max_pages: int = 50,
        delay: float = 0.5,
    ) -> dict:
        """
        Sincroniza uma URL (e opcionalmente suas subpáginas) para data/documents/.

        Args:
            url:       URL inicial a scraping.
            depth:     Profundidade de crawling (0 = só a URL raiz;
                       1 = raiz + links diretos; 2 = mais um nível, etc.)
            max_pages: Limite de páginas para evitar crawls infinitos.
            delay:     Intervalo entre requisições (segundos) para ser gentil.

        Returns:
            dict com listas downloaded, failed e total.
        """
        url = self._normalize_url(url)
        logger.info(f"🔄 Web Scraper — URL: {url} | depth={depth} | max={max_pages}")

        visited:    set  = set()
        queue:      list = [(url, 0)]          # (url, nível_atual)
        downloaded: list = []
        failed:     list = []

        while queue and len(visited) < max_pages:
            current_url, level = queue.pop(0)
            if current_url in visited:
                continue
            visited.add(current_url)

            logger.info(f"  [{level}/{depth}] {current_url}")
            result = self.fetch_page(current_url)

            if result is None:
                failed.append({"url": current_url, "error": "Erro ao baixar ou não é HTML"})
                continue

            html, final_url = result
            text = self._html_to_text(html, final_url)
            dest = self.docs_dir / self._safe_filename(final_url)
            try:
                dest.write_text(text, encoding="utf-8")
                downloaded.append({"url": final_url, "saved_as": dest.name})
            except Exception as e:
                failed.append({"url": final_url, "error": str(e)})
                continue

            # Crawling: adiciona links internos se ainda não atingiu a profundidade
            if level < depth:
                links = self._extract_links(html, final_url)
                for link in links:
                    if link not in visited:
                        queue.append((link, level + 1))

            if delay > 0 and queue:
                time.sleep(delay)

        logger.info(
            f"✅ Web Scraper: {len(downloaded)} páginas, "
            f"{len(failed)} erros, {len(visited)} visitadas."
        )
        return {
            "url":        url,
            "depth":      depth,
            "downloaded": downloaded,
            "failed":     failed,
            "total":      len(downloaded),
            "visited":    len(visited),
        }
