"""Testes da calibração do corte do reranker (sem Ollama nem modelos)."""
import sys
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))

from src.ranking.reranker import DocumentReranker  # noqa: E402
# ── Calibração do corte do reranker ───────────────────────────────────────────

def _cal_results():
    # (nota do reranker, respostas certas, resposta do LLM, título)
    rows = [
        (6.0, ["1066"], "1066", "Normans"),
        (2.0, ["Rollo"], "Rollo", "Normans"),
        (-1.0, ["Emma"], "Emma", "Normans"),              # com resposta, nota baixa
        (3.0, [], "Paris", "Normans"),                    # sem resposta, LLM alucina
        (-6.0, [], "something", "off-topic"),
        (-8.0, [], "something", "off-topic"),
    ]
    return [{"top_score": s, "all_answers": a, "answer": ans, "title": t}
            for s, a, ans, t in rows]


def test_simulate_threshold_refuses_below_cut():
    from calibrate_threshold import simulate
    no_cut = simulate(_cal_results(), -100)
    assert no_cut["has_ans_em"] == 1.0
    assert no_cut["false_refusal_rate"] == 0.0
    assert no_cut["off_topic_accuracy"] == 0.0

    cut = simulate(_cal_results(), 0.0)
    assert cut["off_topic_accuracy"] == 1.0
    assert abs(cut["false_refusal_rate"] - 1 / 3) < 1e-9   # "Emma" foi barrada
    assert cut["no_ans_accuracy"] == 0.0                   # nota 3.0 passa do corte


def test_recommend_highest_cut_without_false_refusals():
    from calibrate_threshold import candidate_thresholds, recommend, simulate
    results = _cal_results()
    rows = [simulate(results, t) for t in candidate_thresholds(results, None)]
    best = recommend(rows, tolerance=0.0)
    # Barra as duas fora do assunto (-6, -8) sem barrar "Emma" (-1)
    assert -6.0 < best["threshold"] <= -1.0
    assert best["off_topic_accuracy"] == 1.0
    assert best["false_refusal_rate"] == 0.0


def test_candidate_thresholds_respect_cut_used_in_run():
    from calibrate_threshold import candidate_thresholds
    cuts = candidate_thresholds(_cal_results(), 0.1)
    assert min(cuts) >= 0.1


def test_off_topic_questions_count_separately():
    from evaluate_squad import compute_squad_metrics, off_topic_questions, OFF_TOPIC_QUESTIONS
    qs = off_topic_questions(3)
    assert len(qs) == 3 and all(q["all_answers"] == [] for q in qs)
    assert len(off_topic_questions(999)) == len(OFF_TOPIC_QUESTIONS)

    results = [
        {"answer": "1066", "all_answers": ["1066"], "sources": [1]},
        {"answer": "unanswerable", "all_answers": [], "sources": []},          # SQuAD sem resposta
        {"answer": "unanswerable", "all_answers": [], "sources": [], "title": "off-topic"},
        {"answer": "algo", "all_answers": [], "sources": [1], "title": "off-topic"},
    ]
    m = compute_squad_metrics(results)
    assert m["no_ans_accuracy"] == 1.0 and m["no_ans_questions"] == 1
    assert m["off_topic_accuracy"] == 0.5 and m["off_topic_questions"] == 2


def test_run_questions_records_reranker_top_score():
    from evaluate_squad import run_questions

    class _Reranker:
        last_top_score = None

    class _Rag:
        reranker = _Reranker()

        def query(self, q, knowledge_mode=None):
            self.reranker.last_top_score = -3.5
            return {"answer": "unanswerable", "sources": [], "no_context": True}

    out = run_questions(_Rag(), [{"question": "q", "ground_truth": "", "all_answers": []}])
    assert out[0]["top_score"] == -3.5


def test_reranker_keeps_top_score_even_when_nothing_passes():
    """A avaliação precisa da nota mesmo quando o corte recusa tudo."""
    r = DocumentReranker.__new__(DocumentReranker)
    r._use_cross_encoder, r._last_used_fallback, r.min_score = True, False, 0.1

    class _CE:
        def predict(self, pairs):
            return np.array([-5.0, -2.5])
    r.model = _CE()
    docs = [Document(page_content="a", metadata={}), Document(page_content="b", metadata={})]
    assert r.rerank("q", docs, top_k=2) == []
    assert r.last_top_score == -2.5
    assert r.rerank("q", [], top_k=2) == [] and r.last_top_score is None
