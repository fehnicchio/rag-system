# src/utils.py
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Carregar variáveis de ambiente
load_dotenv()

def load_config(config_path='config/config.yaml'):
    """Carregar configurações do arquivo YAML"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"✅ Config carregada de: {config_path}")
        return config
    except FileNotFoundError:
        logger.error(f"❌ Arquivo de config não encontrado: {config_path}")
        raise
    except Exception as e:
        logger.error(f"❌ Erro ao carregar config: {e}")
        raise

def ensure_directories_exist(config):
    """Garantir que diretórios existem"""
    paths = config.get('paths', {})
    for key, path in paths.items():
        if isinstance(path, str):
            Path(path).mkdir(parents=True, exist_ok=True)
            logger.info(f"✅ Diretório '{path}' pronto")

def list_documents(documents_path):
    """
    Listar documentos disponíveis, incluindo os dentro de subpastas
    (cada subpasta = uma categoria usada no controle de acesso multi-usuário).
    """
    documents = []
    supported_formats = ('.pdf', '.txt', '.docx', '.md')

    base = Path(documents_path)
    if not base.exists():
        logger.warning(f"Diretório '{documents_path}' não existe")
        return documents

    for path in base.rglob('*'):
        if path.is_file() and path.suffix.lower() in supported_formats:
            documents.append(str(path))

    return documents


# Categoria usada para arquivos soltos direto em data/documents/ (sem subpasta).
# Esses são tratados como "conhecimento geral": visíveis a qualquer usuário
# autenticado, sem precisar de permissão explícita.
GENERAL_CATEGORY = "geral"


def get_document_category(doc_path, documents_path) -> str:
    """
    Retorna a categoria de um documento = nome da primeira subpasta dentro
    de data/documents/. Arquivos soltos na raiz caem em GENERAL_CATEGORY.
    """
    try:
        rel = Path(doc_path).resolve().relative_to(Path(documents_path).resolve())
    except ValueError:
        return GENERAL_CATEGORY
    parts = rel.parts
    return parts[0] if len(parts) > 1 else GENERAL_CATEGORY


def list_categories(documents_path) -> list:
    """Lista as categorias (subpastas) que já existem em data/documents/."""
    base = Path(documents_path)
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith('.'))

# Teste rápido
if __name__ == "__main__":
    config = load_config()
    print("✅ Config carregada:", config.keys())
    ensure_directories_exist(config)
    print("✅ Diretórios prontos")


def enable_hf_offline_if_cached(config_path='config/config.yaml') -> bool:
    """
    Liga o modo offline do Hugging Face só se os modelos configurados
    (embeddings e reranker) já estiverem no cache local.

    Offline, o startup não tenta acessar a rede (que trava por até ~1 minuto
    sem internet ou com falha de DNS). Mas, se um modelo ainda não foi baixado
    (ex.: logo depois de trocar o modelo no config.yaml), o modo offline
    impediria o download — então nesse caso ele fica desligado.

    Deve ser chamada antes de importar transformers / sentence-transformers.
    Retorna True se o modo offline foi ligado.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        repos = [cfg['embeddings']['model'], (cfg.get('reranker') or {}).get('model')]
        cached = all(
            isinstance(try_to_load_from_cache(repo, 'config.json'), str)
            for repo in repos if repo
        )
    except Exception:
        cached = False

    if cached:
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    return cached

