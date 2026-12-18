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
    """Listar documentos disponíveis"""
    documents = []
    supported_formats = ('.pdf', '.txt', '.docx', '.md')
    
    if not os.path.exists(documents_path):
        logger.warning(f"Diretório '{documents_path}' não existe")
        return documents
    
    for file in os.listdir(documents_path):
        if file.endswith(supported_formats):
            full_path = os.path.join(documents_path, file)
            documents.append(full_path)
    
    return documents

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

