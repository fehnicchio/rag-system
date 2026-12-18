# evaluation/evaluate_squad.py
"""
Avaliação do RAG System usando SQuAD 2.0.

Por que SQuAD?
- Padrão ouro da indústria para QA
- Perguntas baseadas em contextos reais da Wikipedia
- Inclui perguntas sem resposta (testa se RAG sabe dizer "não sei")
- Permite comparar com benchmarks públicos

Uso:
    python evaluation/evaluate_squad.py
    python evaluation/evaluate_squad.py --samples 20
    python evaluation/evaluate_squad.py --topic technology
    python evaluation/evaluate_squad.py --no-ragas

Calibrar o corte do reranker (min_score):
    python evaluation/evaluate_squad.py --samples 50 --unanswerable 20 \
        --off-topic 12 --min-score -100 --no-ragas
    python evaluation/calibrate_threshold.py evaluation/squad_<data>.json
"""

import sys
import json
import logging
import argparse
import re
from pathlib import Path
from datetime import datetime
from difflib import SequenceMatcher

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ─── Tópicos disponíveis no SQuAD ────────────────────────────────────────────
# Para filtrar perguntas por tema específico

TOPICS = {
    "technology":   ["computer", "software", "internet", "technology", "digital"],
    "science":      ["science", "research", "biology", "physics", "chemistry"],
    "history":      ["history", "war", "century", "ancient", "historical"],
    "geography":    ["country", "city", "river", "mountain", "located"],
    "general":      None,  # sem filtro
}


# ─── Perguntas fora do assunto ────────────────────────────────────────────────
# Nada nos documentos responde a estas perguntas (nem nos contextos do SQuAD,
# nem nos demais arquivos de data/documents). As perguntas sem resposta do
# SQuAD 2.0 são do mesmo assunto do texto; estas medem o outro caso, o de uma
# pergunta que não tem nada a ver com a base, e são o que o corte do reranker
# deve barrar. Metade em português, como no uso real.

OFF_TOPIC_TITLE = "off-topic"

OFF_TOPIC_QUESTIONS = [
    "Qual é a política de férias da empresa?",
    "How do I reset my VPN password?",
    "Quem ganhou a Copa do Mundo de 2002?",
    "What is a good recipe for chocolate cake?",
    "Como peço reembolso de despesas de viagem?",
    "What time does the cafeteria open on Saturdays?",
    "Qual o prazo para entregar a declaração do imposto de renda?",
    "Which airline has the most legroom in economy class?",
    "Como trocar o pneu de um carro?",
    "What is the dress code for the annual meeting?",
    "Quantos dias de licença-paternidade eu tenho?",
    "How much does a monthly gym membership cost downtown?",
]


def off_topic_questions(n: int) -> list[dict]:
    """As primeiras n perguntas fora do assunto, no formato das do SQuAD."""
    return [
        {"question": q, "ground_truth": "", "all_answers": [],
         "title": OFF_TOPIC_TITLE, "id": f"off-topic-{i}"}
        for i, q in enumerate(OFF_TOPIC_QUESTIONS[:max(0, n)])
    ]


# ─── Carregar Dataset SQuAD ───────────────────────────────────────────────────

def load_squad_dataset(
    n_samples: int = 20,
    topic: str = "general",
    only_answerable: bool = True,
    n_unanswerable: int = 0,
) -> list[dict]:
    """
    Carrega amostras do SQuAD 2.0.

    Args:
        n_samples:        Quantas perguntas COM resposta carregar
        topic:            Filtrar por tópico (technology, science, etc.)
        only_answerable:  Usar só perguntas com resposta definida
        n_unanswerable:   Quantas perguntas SEM resposta acrescentar. As
                          perguntas com resposta continuam as mesmas de uma
                          rodada sem esta opção, então os números de EM/F1
                          com resposta seguem comparáveis.
    """
    logger.info(f"Carregando SQuAD 2.0 (topic={topic}, n={n_samples})...")

    from datasets import load_dataset

    ds = load_dataset(
        'rajpurkar/squad_v2',
        split='validation',
        streaming=True
    )

    keywords = TOPICS.get(topic)
    questions = []

    # only_answerable=False sem n_unanswerable: comportamento antigo (as
    # perguntas sem resposta entram na ordem do dataset, até n_samples)
    unanswerable_limit = n_unanswerable if (only_answerable or n_unanswerable) else n_samples
    n_answerable = n_unanswerable_taken = 0

    for sample in ds:
        if n_answerable >= n_samples and n_unanswerable_taken >= unanswerable_limit:
            break

        has_answer = bool(sample['answers']['text'])
        if has_answer and n_answerable >= n_samples:
            continue
        if not has_answer and n_unanswerable_taken >= unanswerable_limit:
            continue

        # Filtrar por tópico
        if keywords:
            context_lower = sample['context'].lower()
            if not any(kw in context_lower for kw in keywords):
                continue

        # Pegar primeira resposta como ground truth
        answers = sample['answers']['text']
        ground_truth = answers[0] if answers else ""

        if has_answer:
            n_answerable += 1
        else:
            n_unanswerable_taken += 1

        questions.append({
            "question":     sample['question'],
            "ground_truth": ground_truth,
            "all_answers":  answers,
            "context":      sample['context'],
            "title":        sample.get('title', ''),
            "id":           sample.get('id', ''),
        })

    logger.info(f"✅ {len(questions)} pergunta(s) carregada(s) do SQuAD 2.0")

    if questions:
        logger.info(f"  Exemplo: {questions[0]['question']}")
        logger.info(f"  Resposta: {questions[0]['ground_truth']}")
        logger.info(f"  Tópico: {questions[0]['title']}")

    return questions


# ─── Preparar Documentos ──────────────────────────────────────────────────────

def clean_evaluation_docs(docs_dir: str = "data/documents"):
    """Remove docs anteriores para evitar contaminação."""
    import shutil
    docs_path = Path(docs_dir)
    
    # Remover apenas docs de avaliações anteriores
    for f in docs_path.glob("squad_v2_contexts.txt"):
        f.unlink()
    for f in docs_path.glob("amnesty_qa_contexts.txt"):
        f.unlink()
    
    logger.info("✅ Documentos de avaliação anteriores removidos")

def prepare_squad_documents(
    questions: list[dict],
    docs_dir: str = "data/documents"
) -> int:
    """
    Salva os contextos do SQuAD como documentos para o RAG indexar.
    Cada contexto único vira um chunk separado para melhor retrieval.
    """
    docs_path = Path(docs_dir)
    docs_path.mkdir(parents=True, exist_ok=True)

    output_file = docs_path / "squad_v2_contexts.txt"
    logger.info(f"Salvando contextos SQuAD em {output_file}...")

    # Agrupar por título (tópico)
    by_title = {}
    for q in questions:
        title = q.get('title', 'Unknown')
        if title not in by_title:
            by_title[title] = set()
        by_title[title].add(q['context'])

    total_chunks = 0
    with open(output_file, 'w', encoding='utf-8') as f:
        for title, contexts in by_title.items():
            f.write(f"# {title}\n\n")
            for ctx in contexts:
                f.write(f"{ctx.strip()}\n\n")
                total_chunks += 1

    logger.info(f"✅ {total_chunks} contexto(s) únicos salvos")
    return total_chunks


# ─── Métricas Específicas do SQuAD ───────────────────────────────────────────

def normalize_answer(text: str) -> str:
    """Normaliza resposta para comparação (remove artigos, pontuação, espaços)."""
    text = text.lower()
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Respostas que significam "não há resposta no contexto"
_NO_ANSWER_MARKERS = ("unanswerable", "não encontrei", "could not find", "cannot find")


def is_no_answer(prediction: str) -> bool:
    """True se a resposta é uma recusa (vazia, 'unanswerable', 'não encontrei'...)."""
    text = (prediction or "").strip().lower()
    return not text or any(text.startswith(m) or m in text[:80] for m in _NO_ANSWER_MARKERS)


def compute_exact_match(prediction: str, ground_truths: list[str]) -> float:
    """
    Exact Match: 1.0 se a resposta normalizada bate exatamente.
    Pergunta sem resposta (ground_truths vazio): 1.0 se o sistema recusou,
    como no SQuAD 2.0 oficial.
    """
    if not any(ground_truths):
        return 1.0 if is_no_answer(prediction) else 0.0
    pred_normalized = normalize_answer(prediction)
    for gt in ground_truths:
        if pred_normalized == normalize_answer(gt):
            return 1.0
    return 0.0


def compute_f1_score(prediction: str, ground_truths: list[str]) -> float:
    """
    F1 Score por tokens: métrica padrão do SQuAD.
    Mede sobreposição de palavras entre resposta e ground truth.
    """
    if not any(ground_truths):
        return 1.0 if is_no_answer(prediction) else 0.0
    pred_tokens = normalize_answer(prediction).split()

    best_f1 = 0.0
    for gt in ground_truths:
        gt_tokens = normalize_answer(gt).split()

        if not pred_tokens or not gt_tokens:
            continue

        common = set(pred_tokens) & set(gt_tokens)
        if not common:
            continue

        precision = len(common) / len(pred_tokens)
        recall    = len(common) / len(gt_tokens)
        f1        = 2 * precision * recall / (precision + recall)
        best_f1   = max(best_f1, f1)

    return best_f1


def compute_squad_metrics(results: list[dict]) -> dict:
    """
    Calcula métricas padrão do SQuAD (EM e F1).

    Com perguntas sem resposta (--unanswerable), separa também:
      has_ans_*            — só perguntas com resposta (comparável às rodadas antigas)
      no_ans_accuracy      — perguntas sem resposta que o sistema recusou (acerto)
      false_refusal_rate   — perguntas com resposta que o sistema recusou (erro)
    """
    exact_matches, f1_scores = [], []
    has_ans_em, has_ans_f1, false_refusals = [], [], []
    no_ans_correct, off_topic_correct = [], []
    has_sources, response_times = [], []
    errors = 0

    for r in results:
        if r.get("error"):
            errors += 1
            continue

        answer      = r.get("answer", "")
        all_answers = r.get("all_answers", [r.get("ground_truth", "")])
        answerable  = any(all_answers)

        em = compute_exact_match(answer, all_answers)
        f1 = compute_f1_score(answer, all_answers)
        exact_matches.append(em)
        f1_scores.append(f1)

        if answerable:
            has_ans_em.append(em)
            has_ans_f1.append(f1)
            false_refusals.append(1.0 if is_no_answer(answer) else 0.0)
        elif r.get("title") == OFF_TOPIC_TITLE:
            off_topic_correct.append(em)
        else:
            no_ans_correct.append(em)

        has_sources.append(1.0 if r.get("sources") else 0.0)
        response_times.append(r.get("response_time", 0))

    def avg(lst): return sum(lst) / len(lst) if lst else 0.0

    metrics = {
        "exact_match":       round(avg(exact_matches), 4),
        "f1_score":          round(avg(f1_scores), 4),
        "has_sources_rate":  round(avg(has_sources), 4),
        "avg_response_time": round(avg(response_times), 2),
        "total_questions":   len(results),
        "errors":            errors,
        "success_rate":      round((len(results) - errors) / len(results), 4) if results else 0,
        "false_refusal_rate": round(avg(false_refusals), 4),
    }
    if no_ans_correct:
        metrics.update({
            "has_ans_questions": len(has_ans_em),
            "has_ans_exact_match": round(avg(has_ans_em), 4),
            "has_ans_f1_score":    round(avg(has_ans_f1), 4),
            "no_ans_questions":    len(no_ans_correct),
            "no_ans_accuracy":     round(avg(no_ans_correct), 4),
        })
    if off_topic_correct:
        metrics.update({
            "off_topic_questions": len(off_topic_correct),
            "off_topic_accuracy":  round(avg(off_topic_correct), 4),
        })
    return metrics


# ─── Rodar Perguntas ─────────────────────────────────────────────────────────

def _top_score(rag):
    """Maior score do reranker na última pergunta (None se indisponível)."""
    return getattr(getattr(rag, "reranker", None), "last_top_score", None)


def run_questions(rag, questions: list[dict]) -> list[dict]:
    """Executa cada pergunta no RAG."""
    import time
    results = []

    for i, q in enumerate(questions, 1):
        logger.info(f"  [{i}/{len(questions)}] {q['question'][:70]}...")

        start = time.time()
        try:
            response = rag.query(q["question"], knowledge_mode="concise")
            response_time = time.time() - start

            result = {
                "question":      q["question"],
                "ground_truth":  q["ground_truth"],
                "all_answers":   q.get("all_answers", []),
                "answer":        response["answer"],
                "sources":       response["sources"],
                "contexts":      response.get("contexts", []),
                "no_context":    response.get("no_context", False),
                # Maior score do reranker, mesmo quando nada passou do corte:
                # é o dado que calibrate_threshold.py usa.
                "top_score":     _top_score(rag),
                "response_time": response_time,
                "title":         q.get("title", ""),
                "error":         False,
            }

            em = compute_exact_match(response["answer"], q.get("all_answers", [q["ground_truth"]]))
            f1 = compute_f1_score(response["answer"], q.get("all_answers", [q["ground_truth"]]))

            logger.info(f"    ✅ {response_time:.1f}s | EM={em:.2f} | F1={f1:.2f} | Fontes={len(response['sources'])}")

        except Exception as e:
            response_time = time.time() - start
            logger.error(f"    ❌ {e}")
            result = {
                "question":      q["question"],
                "ground_truth":  q["ground_truth"],
                "all_answers":   q.get("all_answers", []),
                "answer":        "",
                "sources":       [],
                "response_time": response_time,
                "title":         q.get("title", ""),
                "error":         True,
                "error_msg":     str(e),
            }

        results.append(result)

    return results


# ─── Relatório ────────────────────────────────────────────────────────────────

def print_report(report: dict):
    meta    = report["metadata"]
    m       = report["squad_metrics"]
    ragas   = report.get("ragas_metrics", {})

    print(f"\n{'='*65}")
    print(f"  RAG SYSTEM — RELATÓRIO SQuAD 2.0")
    print(f"{'='*65}")
    print(f"  Dataset  : SQuAD 2.0 (rajpurkar/squad_v2)")
    print(f"  Tópico   : {meta['topic']}")
    print(f"  Data     : {meta['timestamp'][:19]}")
    print(f"  Modelo   : {meta['model']}")
    print(f"  Amostras : {meta['total_samples']}")
    print(f"{'='*65}")

    print(f"\n📊 MÉTRICAS SQuAD (Padrão da Indústria)")
    print(f"  {'Exact Match (EM)':<40} {m['exact_match']:.2%}")
    print(f"  {'F1 Score (sobreposição de tokens)':<40} {m['f1_score']:.2%}")
    print(f"  {'Respostas com fontes':<40} {m['has_sources_rate']:.2%}")
    print(f"  {'Taxa de sucesso':<40} {m['success_rate']:.2%}")
    print(f"  {'Tempo médio por pergunta':<40} {m['avg_response_time']:.1f}s")
    print(f"  {'Erros':<40} {m['errors']}")
    print(f"  {'Recusas indevidas (tinham resposta)':<40} {m.get('false_refusal_rate', 0):.2%}")

    if "no_ans_accuracy" in m:
        print(f"\n🚫 PERGUNTAS SEM RESPOSTA (resistência a alucinação)")
        print(f"  {'Com resposta: EM':<40} {m['has_ans_exact_match']:.2%}  ({m['has_ans_questions']} perguntas)")
        print(f"  {'Com resposta: F1':<40} {m['has_ans_f1_score']:.2%}")
        print(f"  {'Sem resposta: recusou corretamente':<40} {m['no_ans_accuracy']:.2%}  ({m['no_ans_questions']} perguntas)")
    if "off_topic_accuracy" in m:
        print(f"  {'Fora do assunto: recusou corretamente':<40} {m['off_topic_accuracy']:.2%}  ({m['off_topic_questions']} perguntas)")
    if meta.get("min_score") is not None:
        print(f"  {'Corte do reranker (min_score)':<40} {meta['min_score']}")

    if ragas:
        print(f"\n🎯 MÉTRICAS RAGAS")
        print(f"  {'Faithfulness':<40} {ragas.get('faithfulness', 0):.2%}")
        print(f"  {'Answer Relevancy':<40} {ragas.get('answer_relevancy', 0):.2%}")
        print(f"  {'Context Precision':<40} {ragas.get('context_precision', 0):.2%}")

    # Score geral
    scores = [m['f1_score'], m['has_sources_rate'], m['success_rate']]
    if ragas:
        scores += [ragas.get('faithfulness', 0), ragas.get('answer_relevancy', 0)]

    overall = sum(scores) / len(scores)
    grade   = (
        "🏆 Excelente"       if overall >= 0.80 else
        "✅ Bom"             if overall >= 0.65 else
        "⚠️  Regular"        if overall >= 0.45 else
        "❌ Precisa melhorar"
    )

    print(f"\n{'─'*65}")
    print(f"  SCORE GERAL : {overall:.2%}  {grade}")
    print(f"{'='*65}")

    # Benchmark de referência
    print(f"\n📌 REFERÊNCIA DO MERCADO (SQuAD 2.0)")
    print(f"  GPT-4 (OpenAI)     : EM ~85%  | F1 ~90%")
    print(f"  GPT-3.5            : EM ~75%  | F1 ~83%")
    print(f"  BERT Large         : EM ~80%  | F1 ~83%")
    print(f"  Mistral 7B (meta)  : EM ~55%  | F1 ~65%")
    print(f"  Seu Sistema        : EM {m['exact_match']:.0%}    | F1 {m['f1_score']:.0%}")
    print(f"{'='*65}")

    # Detalhes por pergunta
    print(f"\n📝 DETALHES")
    print(f"{'─'*65}")
    for i, r in enumerate(report["results"], 1):
        status = "❌" if r.get("error") else "✅"
        em = compute_exact_match(r["answer"], r.get("all_answers", [r["ground_truth"]]))
        f1 = compute_f1_score(r["answer"], r.get("all_answers", [r["ground_truth"]]))
        print(f"\n  {status} [{i}] [{r.get('title','?')[:30]}]")
        print(f"      Q: {r['question'][:75]}")
        print(f"      GT: {r['ground_truth'][:60] or '(sem resposta)'}")
        print(f"      RAG: {r['answer'][:80].strip()}...")
        print(f"      EM={em:.2f} | F1={f1:.2f} | {r['response_time']:.1f}s")

    print(f"\n{'='*65}\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Avaliação RAG com SQuAD 2.0")
    parser.add_argument("--samples",     type=int,   default=20,
                        help="Número de amostras (padrão: 20)")
    parser.add_argument("--topic",       type=str,   default="general",
                        choices=list(TOPICS.keys()),
                        help="Filtrar por tópico")
    parser.add_argument("--ragas-samples", type=int, default=10,
                        help="Quantas respostas avaliar com RAGAS (padrão: 10; ~6 chamadas ao LLM cada)")
    parser.add_argument("--no-ragas",    action="store_true",
                        help="Pular métricas RAGAS")
    parser.add_argument("--skip-build",  action="store_true",
                        help="Pular construção da base")
    parser.add_argument("--output",      type=str,   default=None,
                        help="Arquivo de saída JSON")
    parser.add_argument("--unanswerable", type=int,  default=0,
                        help="Acrescenta N perguntas SEM resposta do SQuAD 2.0 (mede recusas e alucinação)")
    parser.add_argument("--off-topic",   type=int,  default=0,
                        help=f"Acrescenta N perguntas fora do assunto (máx. {len(OFF_TOPIC_QUESTIONS)}); "
                             "o certo é recusar")
    parser.add_argument("--min-score",   type=float, default=None,
                        help="Sobrescreve reranker.min_score nesta rodada. Use -100 para "
                             "desligar o corte e gerar dados para calibrate_threshold.py")
    parser.add_argument("--model",       type=str,   default="mistral",
                        help="Modelo Ollama (ex.: mistral, qwen3:8b, qwen3:4b)")
    args = parser.parse_args()

    logger.info("=" * 65)
    logger.info("  RAG SYSTEM — Avaliação SQuAD 2.0")
    logger.info("=" * 65)

    # 1. Carregar dataset
    questions = load_squad_dataset(
        n_samples=args.samples,
        n_unanswerable=args.unanswerable,
        topic=args.topic
    )

    if not questions:
        logger.error("Nenhuma pergunta carregada. Tente outro tópico.")
        sys.exit(1)

    # 2. Preparar documentos
    if not args.skip_build:
        clean_evaluation_docs()
        logger.info("Preparando base de conhecimento com contextos SQuAD...")
        prepare_squad_documents(questions)

    # Fora do assunto: entram depois dos documentos, que não devem contê-las
    questions += off_topic_questions(args.off_topic)

    # 3. Inicializar RAG
    logger.info("Inicializando RAG System...")
    from src.rag_system import RAGSystem

    try:
        rag = RAGSystem(model_name=args.model)
    except Exception as e:
        logger.error(f"Erro: {e}")
        sys.exit(1)

    # 4. Construir índice
    if not args.skip_build:
        logger.info("Construindo índice FAISS...")
        if not rag.build_knowledge_base():
            logger.error("Falha ao construir base.")
            sys.exit(1)
    elif not rag.get_status()["system_ready"]:
        logger.error("Sistema não pronto. Remova --skip-build.")
        sys.exit(1)

    reranker = getattr(rag, "reranker", None)
    if args.min_score is not None:
        if reranker is None:
            logger.error("--min-score: reranker não inicializado.")
            sys.exit(1)
        if getattr(reranker, "_use_cross_encoder", True) is False:
            logger.warning("--min-score vale para o cross-encoder; o fallback usa outra escala.")
        reranker.min_score = args.min_score
        logger.info(f"Corte do reranker nesta rodada: min_score={args.min_score}")

    # 5. Rodar perguntas
    logger.info(f"Processando {len(questions)} pergunta(s)...")
    results = run_questions(rag, questions)

    # 6. Calcular métricas
    squad_metrics = compute_squad_metrics(results)

    ragas_metrics = {}
    if not args.no_ragas:
        logger.info("Executando métricas RAGAS...")
        # Importar função do evaluate_rag.py
        sys.path.insert(0, str(Path(__file__).parent))
        try:
            from evaluate_rag import compute_ragas_metrics
            ragas_metrics = compute_ragas_metrics(
                results, llm_model=args.model, max_samples=args.ragas_samples,
            )
        except Exception as e:
            logger.error(f"RAGAS falhou: {e}")

    # 7. Montar relatório
    report = {
        "metadata": {
            "timestamp":     datetime.now().isoformat(),
            "dataset":       "rajpurkar/squad_v2",
            "topic":         args.topic,
            "total_samples": len(questions),
            "unanswerable":  args.unanswerable,
            "off_topic":     args.off_topic,
            "min_score":     getattr(reranker, "min_score", None),
            "model":         getattr(rag, "model_name", "unknown"),
            "ragas_used":    bool(ragas_metrics),
        },
        "squad_metrics":  squad_metrics,
        "ragas_metrics":  ragas_metrics,
        "results":        results,
    }

    # 8. Imprimir
    print_report(report)

    # 9. Salvar
    out = args.output or f"evaluation/squad_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    logger.info(f"✅ Resultado salvo em: {out}")


if __name__ == "__main__":
    main()