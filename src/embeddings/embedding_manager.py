# src/embeddings/embedding_manager.py
from langchain_huggingface import HuggingFaceEmbeddings
import logging

logger = logging.getLogger(__name__)

# Modelo padrão (o valor efetivo vem de config/config.yaml → embeddings.model).
# Multilíngue: 384 dimensões, máximo de 128 tokens por texto.
DEFAULT_EMBEDDING_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'


def load_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL, device: str = 'cpu'):
    """Carrega um modelo de embeddings normalizados (cosseno = produto interno)."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True},
    )


class EmbeddingManager:
    """Gerenciar modelo de embeddings"""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, device: str = 'cpu'):
        """
        Inicializar embedding model

        Args:
            model_name: Nome do modelo HuggingFace
            device:     'cpu' ou 'cuda'
        """
        self.model_name = model_name
        logger.info(f"Carregando modelo de embeddings: {model_name}")

        try:
            self.embeddings = load_embeddings(model_name, device)
            logger.info("✅ Embedding model carregado com sucesso")
        except Exception as e:
            logger.error(f"❌ Erro ao carregar embedding model: {e}")
            raise

    def get_embeddings(self):
        """Retornar objeto embeddings"""
        return self.embeddings

    def get_tokenizer(self):
        """
        Tokenizador do modelo de embeddings (para medir os chunks em tokens).
        Usa os arquivos já baixados junto com o modelo. Retorna None se não
        for possível carregá-lo — aí o chunking volta a contar caracteres.
        """
        if not hasattr(self, '_tokenizer'):
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            except Exception as e:
                logger.warning(f"⚠️  Tokenizador indisponível ({e}); chunking por caracteres.")
                self._tokenizer = None
        return self._tokenizer

    def embed_text(self, text):
        """Embeddar texto individual"""
        try:
            return self.embeddings.embed_query(text)
        except Exception as e:
            logger.error(f"Erro ao embeddar texto: {e}")
            return None


# Teste
if __name__ == "__main__":
    em = EmbeddingManager()
    embedding = em.embed_text("Isso é um teste de embedding")
    print(f"✅ Embedding criado com dimensão: {len(embedding)}")
