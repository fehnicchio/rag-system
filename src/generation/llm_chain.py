# src/generation/llm_chain.py
from langchain_ollama import OllamaLLM
import logging
import re
import time

from src.utils import get_document_category, GENERAL_CATEGORY

logger = logging.getLogger(__name__)

# Respostas quando nenhum trecho relevante é encontrado. Os textos de
# docs_only são os mesmos que o prompt pede ao modelo; aqui são devolvidos
# sem chamar o LLM (economiza ~20 s em CPU e não há o que gerar).
NOT_FOUND_PT = "Não encontrei essa informação nos documentos carregados."
NOT_FOUND_EN = "I could not find this information in the provided documents."
UNANSWERABLE = "unanswerable"   # formato do modo concise / SQuAD 2.0

_PT_HINTS = re.compile(
    r"[ãõçáéíóúâêôà]|\b(o que|qual|quais|quem|onde|quando|como|por que|porque|"
    r"quanto|quantos|não|é|são|da|dos|das|um|uma|para)\b",
    re.IGNORECASE,
)


def not_found_answer(question: str, mode: str) -> str:
    """Resposta padrão quando não há contexto relevante, no idioma da pergunta."""
    if mode == 'concise':
        return UNANSWERABLE
    return NOT_FOUND_PT if _PT_HINTS.search(question or "") else NOT_FOUND_EN


def postprocess_answer(answer: str, mode: str) -> str:
    """
    No modo concise, padroniza a recusa: o modelo às vezes responde
    "Unanswerable (o contexto não diz ...)" em vez de só "unanswerable".
    """
    text = (answer or "").strip()
    if mode == 'concise':
        if text.lower().startswith("answer:"):
            text = text[len("answer:"):].strip()
        if text.lower().startswith(UNANSWERABLE):
            return UNANSWERABLE
    return text


# Prompts por modo de conhecimento
PROMPTS = {
    'docs_only': """You are an accurate assistant specialized in document analysis.

RULES:
1. Base your answer STRICTLY on the provided documents context below. Do not use outside knowledge.
2. If the context does not contain enough information to answer the question, reply ONLY with:
   - In Portuguese: "Não encontrei essa informação nos documentos carregados."
   - In English: "I could not find this information in the provided documents."
3. LANGUAGE CONSISTENCY: Always respond in the EXACT same language as the question (if the question is in English, reply in English; if in Portuguese, reply in Portuguese).
4. CONCISENESS: Be direct and precise. Do not add boilerplate metadata, disclaimers, or repetitive phrases like "[resposta]" or "with reference to the documents".
{rules_block}{examples_block}{history_block}

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:""",

    'hybrid': """You are an intelligent assistant specialized in document analysis.

RULES:
1. Primary Source: Prioritize answering based on the provided document context.
2. Fallback: If and ONLY IF the answer is not present in the documents, use your general knowledge to answer clearly.
3. LANGUAGE CONSISTENCY: Always respond in the EXACT same language as the question (if English, reply in English; if Portuguese, reply in Portuguese).
4. CITATION & ORIGIN FORMAT:
   - When answered from documents: Provide the direct answer clearly. If specific source names are requested, append "(Source: document_name)" at the very end.
   - When answered from general knowledge: Clearly prefix the response (e.g., "Not found in the documents, but generally: ...").
5. Clean Output: Never output literal placeholder tags like "[resposta]".
{rules_block}{examples_block}{history_block}

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:""",

    # Extração curta, no estilo do SQuAD: a resposta é o trecho exato do
    # contexto. Usado pela avaliação; antes o modelo respondia com frases
    # inteiras ("The Duchy of Normandy was founded in 911.") e perdia F1/EM
    # mesmo acertando o fato.
    'concise': """You extract answers from documents.

Reply with the shortest exact span copied from the CONTEXT that answers the QUESTION.
- Copy the words exactly as they appear in the context. Do not rephrase.
- Usually 1 to 5 words: a name, date, number, place or short phrase.
- No full sentences, no explanations, no parentheses, no final period.
- If the context does not contain the answer, reply exactly: unanswerable

Examples of the expected format:
QUESTION: In what year was the company founded?
ANSWER: 1998
QUESTION: Who wrote the report?
ANSWER: Maria Souza

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:""",
}


# Modelos que "pensam" antes de responder (bloco <think>). Em RAG o raciocínio
# só gasta tempo — em CPU pode dobrar a resposta — e suja o texto com tags.
THINKING_MODEL_PREFIXES = ("qwen3", "deepseek-r1")


def reasoning_flag(model_name: str):
    """False para desligar o raciocínio; None (padrão do Ollama) para os demais.

    Enviar think=false a um modelo sem raciocínio pode gerar erro no Ollama,
    por isso o parâmetro só é passado para os modelos que o suportam.
    """
    base = model_name.split(":")[0].lower()
    return False if base.startswith(THINKING_MODEL_PREFIXES) else None


class RAGChain:
    """
    Cadeia de RAG com suporte a múltiplos modelos Ollama,
    modos de conhecimento e aprendizado contínuo via few-shot.
    """

    MAX_FEW_SHOT_EXAMPLES = 3
    MAX_RULES = 10
    # Histórico curto: cada troca extra aumenta o prompt e o tempo de resposta
    MAX_HISTORY_TURNS = 3
    MAX_HISTORY_ANSWER_CHARS = 300
    # Mantém o modelo carregado na memória entre perguntas (padrão Ollama: 5m)
    KEEP_ALIVE = "30m"

    def __init__(
        self,
        retriever,
        api_key=None,
        temperature=0.2,
        max_tokens=500,
        model_name='mistral',
        knowledge_mode='docs_only',
        documents_path='data/documents',
    ):
        """
        Args:
            retriever:       Retriever com re-ranking
            api_key:         Mantido por compatibilidade (não usado com Ollama)
            temperature:     Criatividade do LLM (0–1)
            max_tokens:      Tamanho máximo da resposta
            model_name:      Nome do modelo Ollama
            knowledge_mode:  'docs_only' | 'hybrid'
        """
        self.model_name     = model_name
        self.knowledge_mode = knowledge_mode
        self.retriever      = retriever
        self.temperature    = temperature
        self.max_tokens     = max_tokens
        self.documents_path = documents_path

        logger.info(f"Inicializando LLM: model={model_name} | mode={knowledge_mode}")
        self._load_llm(model_name)

        # LearningStore (opcional)
        try:
            from src.learning.learning_store import LearningStore
            self.learning_store = LearningStore()
            logger.info("✅ LearningStore conectado")
        except Exception as e:
            logger.warning(f"⚠️ LearningStore não disponível: {e}")
            self.learning_store = None

        logger.info("✅ RAGChain pronto")

    # ── Carregamento do LLM ───────────────────────────────────────────────────

    def _load_llm(self, model_name: str):
        """Carrega (ou recarrega) o LLM Ollama."""
        try:
            self.llm = OllamaLLM(
                model=model_name,
                temperature=self.temperature,
                # Antes max_tokens era aceito mas nunca repassado ao Ollama,
                # então a geração não tinha limite de tamanho.
                num_predict=self.max_tokens,
                keep_alive=self.KEEP_ALIVE,
                reasoning=reasoning_flag(model_name),
            )
            logger.info(f"✅ LLM Ollama carregado: {model_name}")
        except Exception as e:
            logger.error(f"Erro ao carregar LLM '{model_name}': {e}")
            raise

    def change_model(self, new_model: str):
        """Troca o modelo em runtime sem reiniciar todo o sistema."""
        logger.info(f"🔄 Trocando modelo: {self.model_name} → {new_model}")
        self._load_llm(new_model)
        self.model_name = new_model
        logger.info(f"✅ Modelo alterado para: {new_model}")

    def change_knowledge_mode(self, new_mode: str):
        """Troca o modo de conhecimento em runtime."""
        if new_mode not in PROMPTS:
            raise ValueError(f"Modo inválido: {new_mode}. Use: {list(PROMPTS.keys())}")
        self.knowledge_mode = new_mode
        logger.info(f"✅ Modo de conhecimento alterado para: {new_mode}")

    # ── Blocos de aprendizado ─────────────────────────────────────────────────

    def _build_rules_block(self) -> str:
        if not self.learning_store:
            return ""
        # Só as regras mais recentes: cada análise de feedback adiciona até 8,
        # e sem limite o prompt (e o tempo de resposta em CPU) cresce para sempre.
        rules = self.learning_store.load_rules()[-self.MAX_RULES:]
        if not rules:
            return ""
        rules_text = "\n".join(f"- {r['rule']}" for r in rules)
        return f"\nREGRAS DE COMPORTAMENTO (siga obrigatoriamente):\n{rules_text}\n"

    def _build_examples_block(self) -> str:
        if not self.learning_store:
            return ""
        examples = self.learning_store.load_examples(limit=self.MAX_FEW_SHOT_EXAMPLES)
        if not examples:
            return ""
        block = "\nEXEMPLOS DE RESPOSTAS DE QUALIDADE:\n"
        for i, ex in enumerate(examples, 1):
            block += f"\nExemplo {i}:\n  Pergunta: {ex['question']}\n  Resposta: {ex['good_answer']}\n"
        return block + "\n"

    # ── Query ─────────────────────────────────────────────────────────────────

    def _build_history_block(self, chat_history) -> str:
        if not chat_history:
            return ""
        turns = chat_history[-self.MAX_HISTORY_TURNS:]
        block = "\nCONVERSATION SO FAR (use only to resolve references like 'it' or 'that'):\n"
        for t in turns:
            answer = t["answer"]
            if len(answer) > self.MAX_HISTORY_ANSWER_CHARS:
                answer = answer[:self.MAX_HISTORY_ANSWER_CHARS] + "..."
            block += f"User: {t['question']}\nAssistant: {answer}\n"
        return block

    def _filter_by_category(self, docs: list, allowed_categories) -> list:
        """
        Remove chunks de categorias (subpastas) que o usuário não pode ver.

        allowed_categories=None → sem filtro (admin: acesso total).
        Documentos soltos na raiz de data/documents/ (GENERAL_CATEGORY) são
        sempre liberados. O retriever já filtra antes do reranker; isto é uma
        segunda trava, para nunca entregar ao LLM um trecho restrito.
        """
        if allowed_categories is None:
            return docs
        allowed = set(allowed_categories) | {GENERAL_CATEGORY}
        kept = [
            d for d in docs
            if get_document_category(d.metadata.get("source", ""), self.documents_path) in allowed
        ]
        if len(kept) < len(docs):
            logger.warning(f"🔒 {len(docs) - len(kept)} chunk(s) restrito(s) removido(s) após o reranker")
        return kept

    def _prepare(self, question: str, mode: str, chat_history, allowed_categories=None) -> tuple:
        """Retrieval + montagem do prompt. Retorna (prompt, docs, segundos_retrieval)."""
        t0 = time.perf_counter()
        if allowed_categories is None:
            docs = self.retriever.invoke(question)          # FAISS + reranker
        else:
            # Filtro de categoria antes do reranker (ver RAGSystem)
            docs = self.retriever.invoke(question, allowed_categories=allowed_categories)
        docs = self._filter_by_category(docs, allowed_categories)
        retrieval_sec = time.perf_counter() - t0

        context  = "\n\n---\n\n".join(doc.page_content for doc in docs)
        if not docs:
            context = "(no relevant documents were found for this question)"
        template = PROMPTS.get(mode, PROMPTS['hybrid'])
        prompt = template.format(
            rules_block    = self._build_rules_block(),
            # Exemplos aprendidos são perguntas e respostas reais de outros
            # usuários — podem citar documentos restritos. Só para acesso total.
            examples_block = self._build_examples_block() if allowed_categories is None else "",
            history_block  = self._build_history_block(chat_history),
            context        = context,
            question       = question,
        )
        return prompt, docs, retrieval_sec

    @staticmethod
    def _format_sources(docs) -> list:
        return [
            {
                "content": doc.page_content[:200],
                "source":  doc.metadata.get("source", "Desconhecido"),
            }
            for doc in docs
        ]

    def query(self, question: str, knowledge_mode: str = None, chat_history: list = None,
              allowed_categories: list = None) -> dict:
        """
        Faz uma pergunta ao RAG.

        Args:
            question:       Pergunta do usuário
            knowledge_mode: Sobrescreve o modo padrão se informado
            chat_history:   Trocas anteriores [{"question", "answer"}] (opcional)
            allowed_categories: Categorias que o usuário pode ver (None = sem restrição)

        Returns:
            {"answer": str, "sources": list[dict], "contexts": list[str],
             "error": bool, "timings": dict}
            Com error=True, "answer" traz a mensagem de erro — não deve ir
            para cache nem para o histórico.
        """
        mode = knowledge_mode or self.knowledge_mode
        logger.info(f"Processando: '{question[:80]}' | modelo={self.model_name} | modo={mode}")

        try:
            prompt, docs, retrieval_sec = self._prepare(question, mode, chat_history, allowed_categories)

            if not docs and mode != 'hybrid':
                # Nada relevante nos documentos: no hybrid o modelo ainda pode
                # usar conhecimento geral; nos demais modos não há o que gerar.
                logger.info("Sem contexto relevante — resposta 'não encontrei' sem chamar o LLM")
                return {
                    "answer":     not_found_answer(question, mode),
                    "sources":    [],
                    "contexts":   [],
                    "error":      False,
                    "no_context": True,
                    "timings":    {"retrieval_sec": round(retrieval_sec, 2), "generation_sec": 0.0},
                }

            t0 = time.perf_counter()
            response = self.llm.invoke(prompt)
            generation_sec = time.perf_counter() - t0
            answer = response.content if hasattr(response, "content") else str(response)
            answer = postprocess_answer(answer, mode)

            timings = {"retrieval_sec": round(retrieval_sec, 2),
                       "generation_sec": round(generation_sec, 2)}
            logger.info(f"⏱ retrieval={timings['retrieval_sec']}s | geração={timings['generation_sec']}s")

            return {
                "answer":   answer,
                "sources":  self._format_sources(docs),
                # Texto completo dos trechos usados (sources traz só uma prévia
                # de 200 caracteres) — usado pela avaliação RAGAS.
                "contexts": [doc.page_content for doc in docs],
                "error":    False,
                "no_context": False,
                "timings":  timings,
            }

        except Exception as e:
            logger.error(f"Erro ao processar pergunta: {e}")
            return {
                "answer":  f"Desculpe, ocorreu um erro: {str(e)}",
                "sources": [],
                "error":   True,
                "timings": {},
            }

    def query_stream(self, question: str, knowledge_mode: str = None, chat_history: list = None,
                     allowed_categories: list = None):
        """
        Versão em streaming de query(). Gera eventos (dicts):
          {"type": "token", "text": "..."}                  — pedaço da resposta
          {"type": "done",  "answer", "sources", "timings"} — fim, resposta completa
          {"type": "error", "detail": "..."}                — falha (nada foi salvo)
        """
        mode = knowledge_mode or self.knowledge_mode
        logger.info(f"Processando (stream): '{question[:80]}' | modelo={self.model_name} | modo={mode}")

        try:
            prompt, docs, retrieval_sec = self._prepare(question, mode, chat_history, allowed_categories)

            if not docs and mode != 'hybrid':
                logger.info("Sem contexto relevante — resposta 'não encontrei' sem chamar o LLM")
                answer = not_found_answer(question, mode)
                yield {"type": "token", "text": answer}
                yield {
                    "type":    "done",
                    "answer":  answer,
                    "sources": [],
                    "timings": {"retrieval_sec": round(retrieval_sec, 2),
                                "first_token_sec": 0.0, "generation_sec": 0.0},
                }
                return

            t0 = time.perf_counter()
            first_token_sec = None
            parts = []
            for chunk in self.llm.stream(prompt):
                text = chunk.content if hasattr(chunk, "content") else str(chunk)
                if not text:
                    continue
                if first_token_sec is None:
                    first_token_sec = time.perf_counter() - t0
                parts.append(text)
                yield {"type": "token", "text": text}
            generation_sec = time.perf_counter() - t0

            timings = {
                "retrieval_sec":   round(retrieval_sec, 2),
                "first_token_sec": round(first_token_sec or generation_sec, 2),
                "generation_sec":  round(generation_sec, 2),
            }
            logger.info(
                f"⏱ retrieval={timings['retrieval_sec']}s | "
                f"1º token={timings['first_token_sec']}s | geração={timings['generation_sec']}s"
            )
            yield {
                "type":    "done",
                "answer":  postprocess_answer("".join(parts), mode),
                "sources": self._format_sources(docs),
                "timings": timings,
            }

        except Exception as e:
            logger.error(f"Erro ao processar pergunta (stream): {e}")
            yield {"type": "error", "detail": f"Desculpe, ocorreu um erro: {str(e)}"}

    # ── Utilitários ───────────────────────────────────────────────────────────

    def reload_learning(self):
        """Força recarregamento do LearningStore (log apenas)."""
        if self.learning_store:
            summary = self.learning_store.get_summary()
            logger.info(
                f"🔄 Aprendizado recarregado: "
                f"{summary['rules_count']} regras | {summary['examples_count']} exemplos"
            )

    def get_learning_status(self) -> dict:
        if not self.learning_store:
            return {"available": False}
        summary = self.learning_store.get_summary()
        return {
            "available":      True,
            "rules_count":    summary["rules_count"],
            "examples_count": summary["examples_count"],
            "rules":          self.learning_store.load_rules(),
        }

    def get_status(self) -> dict:
        return {
            "model":          self.model_name,
            "knowledge_mode": self.knowledge_mode,
            "learning":       self.get_learning_status(),
        }


# ── Teste standalone ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("✅ LLMChain pronto para usar")
    print("Modelos disponíveis via Ollama: mistral, llama2, neural-chat, openchat, deepseek-r1")
    print("Modos: docs_only, hybrid")