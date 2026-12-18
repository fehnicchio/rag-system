# src/rag_system.py
import os
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import (
    load_config, ensure_directories_exist, list_documents,
    get_document_category, GENERAL_CATEGORY,
)
from src.embeddings.embedding_manager import EmbeddingManager
from src.retrieval.vector_store import VectorStore, IndexOutdatedError
from src.generation.llm_chain import RAGChain
from src.ranking.reranker import DocumentReranker

logger = logging.getLogger(__name__)


class RAGSystem:
    """
    Sistema RAG completo.
    Pipeline: FAISS → Cross-Encoder Reranker → LLM (Ollama)

    Suporta:
      - Múltiplos modelos Ollama (troca em runtime)
      - Modos de conhecimento: docs_only | hybrid
      - Aprendizado contínuo via FeedbackLearner
    """

    # Quantos candidatos o FAISS entrega ao reranker (etapa de recall).
    # Pode ser sobrescrito em config.yaml → retrieval.pool_size
    RETRIEVAL_POOL_SIZE = 40
    # Usuário com acesso restrito: candidatos extras antes do filtro de categoria
    RESTRICTED_POOL_FACTOR = 3

    def __init__(
        self,
        config_path: str = 'config/config.yaml',
        model_name: str = 'mistral',
        knowledge_mode: str = 'docs_only',
    ):
        logger.info("=" * 50)
        logger.info("Inicializando Sistema RAG")
        logger.info("=" * 50)

        self.config         = load_config(config_path)
        self.model_name     = model_name
        self.knowledge_mode = knowledge_mode

        ensure_directories_exist(self.config)

        self._init_embeddings()
        self._init_vector_store()
        self._init_llm_chain()

        logger.info("✅ Sistema RAG inicializado com sucesso!\n")

    # ─── Inicialização ─────────────────────────────────────────────────────────

    def _init_embeddings(self):
        emb_cfg = self.config['embeddings']
        self.embedding_manager = EmbeddingManager(
            model_name=emb_cfg['model'],
            device=emb_cfg.get('device', 'cpu'),
        )

    def _init_vector_store(self):
        self.vector_store = VectorStore(
            embeddings=self.embedding_manager.get_embeddings(),
            index_path=self.config['paths']['faiss_index'],
            embedding_model=self.config['embeddings']['model'],
            chunking=self._chunking_signature(),
        )
        try:
            self.vector_store.load_index()
            self.retriever_ready = True
            logger.info("✅ Índice FAISS carregado")
        except IndexOutdatedError as e:
            # O server.py reconstrói a base no startup quando o sistema não
            # está pronto e há documentos.
            logger.warning(f"⚠️  {e}")
            self.retriever_ready = False
        except FileNotFoundError:
            logger.info("ℹ️  Índice não encontrado. Construa a base primeiro.")
            self.retriever_ready = False
        except Exception as e:
            logger.error(f"❌ Índice existe mas não pôde ser carregado: {e}")
            self.retriever_ready = False

    def _chunking_signature(self) -> str:
        d = self.config.get('documents', {})
        return f"{d.get('chunk_tokens')}/{d.get('chunk_overlap_tokens')} tokens"

    def _init_llm_chain(self):
        try:
            # O LLM é local (Ollama): não há chave de API. Antes era exigida
            # OPENAI_API_KEY e, sem um .env, o sistema nunca ficava pronto.
            if not self.retriever_ready:
                self.llm_chain = None
                logger.warning("⚠️  LLM Chain não inicializado (índice ausente)")
                return

            # Carrega o cross-encoder uma vez só; antes era recarregado
            # do disco a cada rebuild (upload, sync, delete).
            if getattr(self, 'reranker', None) is None:
                rr_cfg = self.config.get('reranker', {})
                self.reranker = DocumentReranker(
                    model_name=rr_cfg.get('model', DocumentReranker.DEFAULT_MODEL),
                    min_score=rr_cfg.get('min_score', DocumentReranker.MIN_RELEVANCE_SCORE),
                    # Fallback sem cross-encoder reaproveita o modelo já carregado
                    fallback_embeddings=self.embedding_manager.get_embeddings(),
                )

            pool_size    = self._calculate_pool_size()
            final_k      = self.config['retrieval']['k']

            logger.info(
                f"📐 Retrieval: FAISS={pool_size} chunks → "
                f"Re-rank → top {final_k}"
            )

            base_retriever = self.vector_store.get_retriever(k=pool_size)
            # Para usuários com acesso restrito, o filtro de categoria remove
            # candidatos ANTES do reranker; buscar mais candidatos garante que
            # sobrem trechos permitidos suficientes.
            total = self._index_size()
            restricted_pool = self.compute_pool_size(pool_size * self.RESTRICTED_POOL_FACTOR, total or pool_size)
            restricted_retriever = self.vector_store.get_retriever(k=restricted_pool)
            retriever      = self._create_reranking_retriever(
                base_retriever, self.reranker, final_k,
                restricted_retriever=restricted_retriever,
                documents_path=self.config['paths']['documents'],
            )

            self.llm_chain = RAGChain(
                retriever      = retriever,
                temperature    = self.config['generation']['temperature'],
                max_tokens     = self.config['generation']['max_tokens'],
                model_name     = self.model_name,
                knowledge_mode = self.knowledge_mode,
                documents_path = self.config['paths']['documents'],
            )

        except Exception as e:
            logger.error(f"Erro ao inicializar LLM: {e}")
            self.llm_chain = None

    def _index_size(self):
        try:
            return self.vector_store.vector_store.index.ntotal
        except Exception:
            return None

    def _calculate_pool_size(self) -> int:
        """Calcula pool de documentos para o FAISS (busca ampla antes do rerank)."""
        desired = self.config.get('retrieval', {}).get('pool_size', self.RETRIEVAL_POOL_SIZE)
        try:
            total = self.vector_store.vector_store.index.ntotal
        except Exception:
            return desired
        pool = self.compute_pool_size(desired, total)
        logger.info(f"  Vetores FAISS: {total} → pool={pool}")
        return pool

    @staticmethod
    def compute_pool_size(desired: int, total: int) -> int:
        """
        Limita o pool ao tamanho do índice.

        Antes era min(max(desired, total), total), que sempre resultava em
        `total` — o FAISS devolvia o índice inteiro e o reranker pontuava
        todos os chunks a cada pergunta.
        """
        return max(1, min(desired, total))

    def _create_reranking_retriever(self, base_retriever, reranker, top_k: int,
                                    restricted_retriever=None, documents_path=None):
        """Wrapper que aplica Cross-Encoder após busca vetorial."""

        class RerankerRetriever:
            def __init__(self, base_ret, rerank, k):
                self.base_retriever = base_ret
                self.restricted_retriever = restricted_retriever or base_ret
                self.reranker       = rerank
                self.top_k          = k

            def invoke(self, query, allowed_categories=None):
                if allowed_categories is None:
                    candidates = self.base_retriever.invoke(query)
                else:
                    # Filtra ANTES do reranker: assim os top_k finais são os
                    # melhores entre os trechos que o usuário pode ver. Filtrar
                    # depois podia deixar o usuário sem nenhum trecho.
                    allowed = set(allowed_categories) | {GENERAL_CATEGORY}
                    candidates = [
                        d for d in self.restricted_retriever.invoke(query)
                        if get_document_category(d.metadata.get("source", ""), documents_path) in allowed
                    ]
                return self.reranker.rerank(query, candidates, top_k=self.top_k)

            def get_relevant_documents(self, query):
                return self.invoke(query)

        return RerankerRetriever(base_retriever, reranker, top_k)

    # ─── Troca de modelo / modo em runtime ────────────────────────────────────

    def change_model(self, new_model: str):
        """Troca o modelo Ollama sem reconstruir o índice FAISS."""
        if not self.llm_chain:
            raise RuntimeError("LLM Chain não inicializado. Construa a base primeiro.")
        self.llm_chain.change_model(new_model)
        self.model_name = new_model
        logger.info(f"✅ Modelo alterado para: {new_model}")

    def change_knowledge_mode(self, new_mode: str):
        """Troca o modo de conhecimento em runtime."""
        if not self.llm_chain:
            raise RuntimeError("LLM Chain não inicializado.")
        self.llm_chain.change_knowledge_mode(new_mode)
        self.knowledge_mode = new_mode
        logger.info(f"✅ Modo alterado para: {new_mode}")

    # ─── API pública ───────────────────────────────────────────────────────────

    def build_knowledge_base(self) -> bool:
        """Constrói o índice FAISS a partir dos documentos em disco."""
        logger.info("Construindo base de conhecimento...")

        doc_paths = list_documents(self.config['paths']['documents'])
        if not doc_paths:
            logger.error("❌ Nenhum documento encontrado")
            return False

        logger.info(f"📄 {len(doc_paths)} documentos encontrados")

        try:
            docs_cfg  = self.config['documents']
            tokenizer = self.embedding_manager.get_tokenizer()
            if tokenizer is not None:
                # Chunks medidos em tokens do próprio modelo de embeddings
                chunk_size, chunk_overlap = docs_cfg['chunk_tokens'], docs_cfg['chunk_overlap_tokens']
            else:
                chunk_size, chunk_overlap = docs_cfg['chunk_size'], docs_cfg['chunk_overlap']
            chunks = self.vector_store.load_documents(
                document_paths = doc_paths,
                chunk_size     = chunk_size,
                chunk_overlap  = chunk_overlap,
                tokenizer      = tokenizer,
            )

            if not chunks:
                logger.error("❌ Nenhum chunk gerado")
                return False

            logger.info(f"  Total de chunks: {len(chunks)}")
            self.vector_store.build_index(chunks, save=True)

            self.retriever_ready = True
            self._init_llm_chain()

            logger.info("✅ Base de conhecimento construída!")
            return True

        except Exception as e:
            logger.error(f"❌ Erro: {e}")
            return False

    def query(self, question: str, knowledge_mode: str = None, chat_history: list = None,
              allowed_categories: list = None) -> dict:
        """
        Faz uma pergunta ao sistema RAG.

        Args:
            question:           Pergunta do usuário
            knowledge_mode:     Sobrescreve o modo padrão se informado
            chat_history:       Trocas anteriores [{"question", "answer"}] (opcional)
            allowed_categories: Categorias que o usuário pode ver (None = sem restrição)

        Returns:
            {"answer": str, "sources": list[dict]}
        """
        if not self.retriever_ready or not self.llm_chain:
            return {
                "answer":  "❌ Sistema não está pronto. Construa a base de conhecimento primeiro.",
                "sources": [],
                "error":   True,
            }
        return self.llm_chain.query(
            question, knowledge_mode=knowledge_mode, chat_history=chat_history,
            allowed_categories=allowed_categories,
        )

    def query_stream(self, question: str, knowledge_mode: str = None, chat_history: list = None,
                     allowed_categories: list = None):
        """Versão em streaming de query(). Ver RAGChain.query_stream."""
        if not self.retriever_ready or not self.llm_chain:
            yield {"type": "error",
                   "detail": "Sistema não está pronto. Construa a base de conhecimento primeiro."}
            return
        yield from self.llm_chain.query_stream(
            question, knowledge_mode=knowledge_mode, chat_history=chat_history,
            allowed_categories=allowed_categories,
        )

    def reset(self):
        """
        Descarta o índice (em memória e em disco) quando não há mais documentos.
        O server.py já chamava este método, mas ele não existia — o erro era
        engolido e o sistema seguia respondendo com o índice antigo.
        """
        import shutil
        self.vector_store.vector_store = None
        self.llm_chain       = None
        self.retriever_ready = False
        index_path = Path(self.config['paths']['faiss_index'])
        if index_path.exists():
            shutil.rmtree(index_path)
        logger.info("🗑 Índice FAISS descartado (sem documentos).")

    def get_status(self) -> dict:
        return {
            "embeddings_ready":   True,
            "vector_store_ready": self.retriever_ready,
            "llm_ready":          self.llm_chain is not None,
            "system_ready":       self.retriever_ready and self.llm_chain is not None,
            "model":              self.model_name,
            "knowledge_mode":     self.knowledge_mode,
        }


# ── Teste standalone ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    rag = RAGSystem()
    print("\n📊 Status:")
    print(rag.get_status())