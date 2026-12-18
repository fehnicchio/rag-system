# src/ranking/reranker.py
import numpy as np
import logging

logger = logging.getLogger(__name__)


class DocumentReranker:
    """
    Re-ranking de documentos usando Cross-Encoder.

    Diferença entre Bi-Encoder (abordagem anterior) e Cross-Encoder:
    - Bi-Encoder: embed(query) + embed(doc) → similaridade cosseno
      → rápido, mas query e doc são comparados de forma independente
    - Cross-Encoder: modelo(query + doc) → score de relevância direto
      → mais lento, mas entende a relação entre query e doc,
        muito mais preciso para reranking

    O fluxo correto é:
      1. FAISS (Bi-Encoder, rápido) busca um pool amplo de candidatos
      2. Cross-Encoder (lento, preciso) reordena esse pool
    """

    # Modelo padrão (o valor efetivo vem de config/config.yaml → reranker.model).
    # Multilíngue, treinado no mMARCO (MS MARCO traduzido, inclui português).
    # O anterior, 'cross-encoder/ms-marco-MiniLM-L-6-v2', só entende inglês.
    DEFAULT_MODEL = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'

    # Score mínimo para aceitar um documento como relevante. No cross-encoder
    # o score é um logit (sem faixa fixa); no fallback é similaridade de
    # cosseno (0–1). As escalas são diferentes, por isso há dois valores.
    MIN_RELEVANCE_SCORE = 0.10
    FALLBACK_MIN_SCORE  = 0.30

    # Limite de entrada do modelo, em tokens (não caracteres).
    MAX_LENGTH_TOKENS = 512

    def __init__(self, model_name: str = DEFAULT_MODEL, min_score: float = None,
                 fallback_embeddings=None):
        """
        Inicializar o Cross-Encoder.

        Args:
            model_name:          modelo HuggingFace cross-encoder a usar
            min_score:           score mínimo do cross-encoder (logit)
            fallback_embeddings: embeddings já carregados, usados se o
                                 cross-encoder não puder ser carregado
        """
        self.min_score = self.MIN_RELEVANCE_SCORE if min_score is None else min_score
        self._fallback_embeddings = fallback_embeddings
        self._last_used_fallback = False
        # Maior score da última consulta, mesmo quando nada passou do corte.
        # Usado pela avaliação para calibrar o min_score (ver
        # evaluation/calibrate_threshold.py). Só é confiável fora do servidor,
        # onde há uma consulta por vez.
        self.last_top_score = None
        try:
            from sentence_transformers import CrossEncoder
            logger.info(f"Carregando Cross-Encoder: {model_name}")
            # max_length em TOKENS: o próprio CrossEncoder trunca pares longos.
            self.model = CrossEncoder(model_name, max_length=self.MAX_LENGTH_TOKENS)
            self.model_name = model_name
            self._use_cross_encoder = True
            logger.info("✅ Cross-Encoder carregado com sucesso")
        except ImportError:
            logger.warning(
                "⚠️  sentence-transformers não instalado. "
                "Instale com: pip install sentence-transformers\n"
                "    Usando fallback por similaridade de embedding (menos preciso)."
            )
            self._use_cross_encoder = False
            self._init_fallback()
        except Exception as e:
            logger.error(f"Erro ao carregar Cross-Encoder ({e}). Usando fallback.")
            self._use_cross_encoder = False
            self._init_fallback()

    def _init_fallback(self):
        """Fallback: similaridade de cosseno com o modelo de embeddings do sistema."""
        if self._fallback_embeddings is not None:
            self.embeddings = self._fallback_embeddings
        else:
            from src.embeddings.embedding_manager import load_embeddings
            self.embeddings = load_embeddings()
        logger.info("✅ Fallback bi-encoder pronto")

    # ─────────────────────────────────────────────────────────────────────────
    # API pública
    # ─────────────────────────────────────────────────────────────────────────

    def rerank(self, query: str, documents: list, top_k: int = 3) -> list:
        self.last_top_score = None
        if not documents:
            return []

        scored = self.rerank_with_scores(query, documents, top_k=top_k)
        self.last_top_score = float(scored[0][1])

        # Filtrar docs abaixo do score mínimo (na escala de quem pontuou)
        threshold = self.FALLBACK_MIN_SCORE if self._last_used_fallback else self.min_score
        filtered = [(doc, score) for doc, score in scored if score >= threshold]

        if not filtered:
            # Nenhum doc relevante: retorna vazio para o LLM dizer que não
            # encontrou. Antes o melhor doc era usado mesmo assim, e no modo
            # docs_only o modelo respondia com base num trecho irrelevante.
            logger.warning(
                f"⚠️  Nenhum doc acima de {threshold:.2f} "
                f"(melhor score: {scored[0][1]:.4f}) — sem contexto relevante."
            )
            return []

        logger.info(
            f"✅ Filtro de relevância: {len(filtered)}/{len(scored)} docs aceitos "
            f"(threshold={threshold:.2f})"
        )

        return [doc for doc, _score in filtered]

    

    def rerank_with_scores(self, query: str, documents: list, top_k: int = 3) -> list:
        """
        Re-rankear e retornar (documento, score).

        Args:
            query, documents, top_k: idem a rerank()

        Returns:
            Lista de tuplas (Document, float) ordenada por score decrescente
        """
        if not documents:
            return []

        logger.info(f"Re-ranking {len(documents)} documentos → top {top_k}...")
        self._last_used_fallback = False

        if self._use_cross_encoder:
            scored = self._cross_encoder_scores(query, documents)
        else:
            scored = self._biencoder_scores(query, documents)

        # Ordenar por score decrescente e pegar top_k
        scored.sort(key=lambda x: x[1], reverse=True)
        result = scored[:top_k]

        # Log dos vencedores
        for i, (doc, score) in enumerate(result):
            source = doc.metadata.get('source', 'Desconhecido')
            logger.info(f"  {i+1}. score={score:.4f}  |  {source[:80]}")

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Implementações internas
    # ─────────────────────────────────────────────────────────────────────────

    def _cross_encoder_scores(self, query: str, documents: list) -> list:
        """
        Usa Cross-Encoder para pontuar cada par (query, documento).

        O modelo recebe query + texto do documento concatenados e retorna
        diretamente um score de relevância — muito mais preciso que cosine
        similarity entre embeddings independentes.
        """
        try:
            # O chunk vai inteiro: o limite do modelo é em tokens e o
            # CrossEncoder já trunca pelo max_length. O corte antigo por
            # caracteres (512) descartava o meio de chunks de 800 chars.
            pairs = [[query, doc.page_content] for doc in documents]

            scores = self.model.predict(pairs)  # ndarray de floats

            return list(zip(documents, scores.tolist()))

        except Exception as e:
            logger.error(f"Erro no Cross-Encoder: {e}. Usando fallback.")
            return self._biencoder_scores(query, documents)

    def _biencoder_scores(self, query: str, documents: list) -> list:
        """
        Fallback: similaridade de cosseno entre embeddings (menos preciso).
        Usado quando o cross-encoder não carregou ou falhou nesta consulta.
        """
        if not hasattr(self, 'embeddings'):
            # O cross-encoder carregou mas falhou agora: antes, self.embeddings
            # não existia aqui e o fallback quebrava com AttributeError.
            if self._fallback_embeddings is not None:
                self.embeddings = self._fallback_embeddings
            else:
                from src.embeddings.embedding_manager import load_embeddings
                self.embeddings = load_embeddings()
        self._last_used_fallback = True
        query_emb = np.array(self.embeddings.embed_query(query))
        doc_embs  = np.array(self.embeddings.embed_documents([d.page_content for d in documents]))
        return [(doc, float(np.dot(query_emb, emb))) for doc, emb in zip(documents, doc_embs)]


# ─── Teste standalone ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    from langchain_core.documents import Document

    reranker = DocumentReranker()

    test_query = "O que é visão computacional?"
    test_docs = [
        Document(page_content="Python é uma linguagem de programação de alto nível.", metadata={"source": "doc_python.pdf"}),
        Document(page_content="Visão computacional é o campo de IA que ensina máquinas a interpretar imagens e vídeos.", metadata={"source": "doc_visao.pdf"}),
        Document(page_content="Redes neurais convolucionais (CNNs) revolucionaram a visão computacional.", metadata={"source": "doc_cnn.pdf"}),
        Document(page_content="Banco de dados relacionais usam SQL para consultas.", metadata={"source": "doc_sql.pdf"}),
        Document(page_content="YOLO é um algoritmo de detecção de objetos em tempo real amplamente usado em visão computacional.", metadata={"source": "doc_yolo.pdf"}),
        Document(page_content="Processamento de linguagem natural é outra área da IA.", metadata={"source": "doc_nlp.pdf"}),
    ]

    print(f"\nQuery: '{test_query}'")
    print(f"Documentos candidatos: {len(test_docs)}")
    print("\nResultado do reranking (top 3):")

    results = reranker.rerank_with_scores(test_query, test_docs, top_k=3)
    for i, (doc, score) in enumerate(results, 1):
        print(f"  {i}. [{score:.4f}] {doc.metadata['source']}: {doc.page_content[:60]}...")