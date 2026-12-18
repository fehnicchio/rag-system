# evaluation/calibrate_threshold.py
"""
Calibra o corte do reranker (reranker.min_score em config/config.yaml).

Quando nenhum trecho passa do corte, o sistema responde "não encontrei" sem
chamar o LLM. Um corte alto demais recusa perguntas que tinham resposta; um
corte baixo demais deixa passar perguntas que não têm nada a ver com os
documentos. Este script simula vários cortes sobre uma rodada já feita e
mostra o efeito de cada um, sem rodar o LLM de novo.

1. Rode a avaliação com o corte desligado, para ter a resposta do LLM em
   todas as perguntas e a nota do reranker de cada uma:

     python evaluation/evaluate_squad.py --samples 50 --unanswerable 20 \\
         --off-topic 12 --min-score -100 --no-ragas

2. Simule os cortes:

     python evaluation/calibrate_threshold.py evaluation/squad_<data>.json

Critério da recomendação: o maior corte que não aumenta as recusas indevidas
(perguntas que tinham resposta) em mais que --tolerance em relação a não ter
corte nenhum. Quanto maior o corte, mais perguntas fora do assunto ele barra.
"""

import sys
import json
import argparse
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from evaluate_squad import (  # noqa: E402
    OFF_TOPIC_TITLE, compute_exact_match, compute_f1_score, is_no_answer,
)

REFUSAL = "unanswerable"


def load_results(paths: list[str]) -> tuple[list[dict], float | None]:
    """Junta os resultados de um ou mais JSONs; devolve também o corte usado."""
    results, used = [], []
    for p in paths:
        report = json.loads(Path(p).read_text(encoding="utf-8"))
        used.append(report.get("metadata", {}).get("min_score"))
        for r in report.get("results", []):
            if r.get("error"):
                continue
            if r.get("top_score") is None:
                continue  # rodada antiga, sem a nota do reranker
            results.append(r)
    known = [u for u in used if u is not None]
    return results, (max(known) if known else None)


def kind(r: dict) -> str:
    if any(r.get("all_answers") or []):
        return "answerable"
    return "off_topic" if r.get("title") == OFF_TOPIC_TITLE else "unanswerable"


def simulate(results: list[dict], threshold: float) -> dict:
    """Métricas se o corte fosse `threshold` (abaixo dele: recusa sem LLM)."""
    buckets = {"answerable": [], "unanswerable": [], "off_topic": []}
    ans_f1, refusals = [], []
    for r in results:
        gts = r.get("all_answers") or []
        answer = REFUSAL if r["top_score"] < threshold else r.get("answer", "")
        em = compute_exact_match(answer, gts)
        buckets[kind(r)].append(em)
        if kind(r) == "answerable":
            ans_f1.append(compute_f1_score(answer, gts))
            refusals.append(1.0 if is_no_answer(answer) else 0.0)

    def avg(xs):
        return sum(xs) / len(xs) if xs else None

    every = [em for b in buckets.values() for em in b]
    return {
        "threshold":          threshold,
        "exact_match":        avg(every),
        "has_ans_em":         avg(buckets["answerable"]),
        "has_ans_f1":         avg(ans_f1),
        "false_refusal_rate": avg(refusals),
        "no_ans_accuracy":    avg(buckets["unanswerable"]),
        "off_topic_accuracy": avg(buckets["off_topic"]),
    }


def candidate_thresholds(results: list[dict], floor: float | None) -> list[float]:
    """
    Cortes que mudam o resultado: um logo abaixo de cada nota observada.
    Abaixo do corte usado na rodada não dá para simular (as perguntas
    barradas não têm resposta do LLM), então esses ficam de fora.
    """
    scores = sorted({round(r["top_score"], 4) for r in results})
    cuts = [scores[0] - 1.0] + [
        round((a + b) / 2, 3) for a, b in zip(scores, scores[1:])
    ] + [scores[-1] + 0.001]
    if floor is not None:
        cuts = [c for c in cuts if c >= floor] or [floor]
    return cuts


def recommend(rows: list[dict], tolerance: float) -> dict:
    """Maior corte cujas recusas indevidas não sobem mais que `tolerance`."""
    base = rows[0]["false_refusal_rate"] or 0.0
    ok = [r for r in rows if (r["false_refusal_rate"] or 0.0) <= base + tolerance + 1e-9]
    return max(ok, key=lambda r: r["threshold"])


def describe(values: list[float]) -> str:
    if not values:
        return "—"
    return (f"mín {min(values):7.2f} | mediana {statistics.median(values):7.2f} "
            f"| máx {max(values):7.2f}  ({len(values)})")


def pct(x):
    return "   —  " if x is None else f"{x:6.1%}"


def main():
    parser = argparse.ArgumentParser(description="Calibra reranker.min_score")
    parser.add_argument("reports", nargs="+", help="JSON(s) gerados por evaluate_squad.py")
    parser.add_argument("--tolerance", type=float, default=0.0,
                        help="Aumento aceito nas recusas indevidas (padrão: 0 = nenhuma a mais; "
                             "0.02 = 2 pontos)")
    args = parser.parse_args()

    results, used = load_results(args.reports)
    if not results:
        sys.exit("Nenhum resultado com 'top_score'. Rode evaluate_squad.py com esta versão.")

    by_kind = {k: [r["top_score"] for r in results if kind(r) == k]
               for k in ("answerable", "unanswerable", "off_topic")}
    print("\nNota do reranker (maior score por pergunta)")
    print(f"  Com resposta       {describe(by_kind['answerable'])}")
    print(f"  Sem resposta       {describe(by_kind['unanswerable'])}")
    print(f"  Fora do assunto    {describe(by_kind['off_topic'])}")

    if used is not None and used > min(r["top_score"] for r in results):
        print(f"\nAviso: a rodada usou min_score={used}. Perguntas abaixo disso já foram "
              f"recusadas sem LLM, então só dá para simular cortes a partir de {used}. "
              f"Para a curva completa, rode com --min-score -100.")

    rows = [simulate(results, t) for t in candidate_thresholds(results, used)]
    best = recommend(rows, args.tolerance)

    print(f"\n{'corte':>8}  {'EM geral':>8}  {'EM c/ resp':>10}  {'recusa indevida':>15}  "
          f"{'sem resp ok':>11}  {'fora assunto ok':>15}")
    for r in rows:
        if (r["false_refusal_rate"] or 0) > 0.30 and r is not best:
            print(f"{'…':>8}  (cortes maiores recusam mais de 30% das perguntas com resposta)")
            break
        mark = "  <- recomendado" if r is best else ""
        print(f"{r['threshold']:8.2f}  {pct(r['exact_match']):>8}  {pct(r['has_ans_em']):>10}  "
              f"{pct(r['false_refusal_rate']):>15}  {pct(r['no_ans_accuracy']):>11}  "
              f"{pct(r['off_topic_accuracy']):>15}{mark}")

    print(f"\nRecomendado (recusas indevidas até +{args.tolerance:.0%} sobre não ter corte):")
    print(f"  config/config.yaml → reranker:\n    min_score: {best['threshold']:.2f}")
    if not by_kind["off_topic"]:
        print("\nSem perguntas fora do assunto na rodada: o corte recomendado tende a ficar "
              "baixo demais para barrá-las. Rode de novo com --off-topic 12.")


if __name__ == "__main__":
    main()
