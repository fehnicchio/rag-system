"""Testes da avaliação RAGAS (sem Ollama: métricas e LLM falsos)."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))

ragas = pytest.importorskip("ragas")


class _Result:
    def __init__(self, value):
        self.value = value


def _fake_metric(name, value, calls):
    class _Metric:
        def __init__(self, **kwargs):
            pass

        async def ascore(self, **kwargs):
            calls.append((name, kwargs))
            if value is None:
                raise ValueError("JSON inválido do LLM")
            return _Result(value)
    return _Metric


@pytest.fixture
def fake_ragas(monkeypatch):
    import ragas.llms
    import ragas.embeddings
    import ragas.metrics.collections as C
    calls = []
    monkeypatch.setattr(ragas.llms, "llm_factory", lambda *a, **k: object())
    monkeypatch.setattr(ragas.embeddings, "HuggingFaceEmbeddings", lambda **k: object())
    monkeypatch.setattr(C, "Faithfulness", _fake_metric("faithfulness", 0.8, calls))
    monkeypatch.setattr(C, "AnswerRelevancy", _fake_metric("answer_relevancy", 0.6, calls))
    monkeypatch.setattr(C, "ContextPrecision", _fake_metric("context_precision", None, calls))
    monkeypatch.delenv("RAGAS_DO_NOT_TRACK", raising=False)
    return calls


def _results(n):
    return [{
        "question": f"q{i}", "answer": f"a{i}", "ground_truth": f"g{i}",
        "sources": [{"content": "prévia curta", "source": "s"}],
        "contexts": ["texto completo do trecho " * 10],
        "error": False,
    } for i in range(n)]


def test_ragas_uses_full_contexts_and_averages(fake_ragas):
    from evaluate_rag import compute_ragas_metrics
    out = compute_ragas_metrics(_results(3), llm_model="qwen3:8b", max_samples=2)

    assert out["faithfulness"] == 0.8
    assert out["answer_relevancy"] == 0.6
    assert "context_precision" not in out            # todas falharam
    assert out["ragas_failures"]["context_precision"] == 2
    assert out["ragas_samples"] == 2                 # respeitou max_samples

    faith = [kw for name, kw in fake_ragas if name == "faithfulness"][0]
    assert faith["retrieved_contexts"][0].startswith("texto completo")   # não a prévia
    cp = [kw for name, kw in fake_ragas if name == "context_precision"][0]
    assert cp["reference"] == "g0"


def test_ragas_disables_telemetry(fake_ragas):
    from evaluate_rag import compute_ragas_metrics
    compute_ragas_metrics(_results(1))
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"


def test_ragas_returns_empty_when_nothing_scored(monkeypatch, fake_ragas):
    import ragas.metrics.collections as C
    calls = []
    for cls in ("Faithfulness", "AnswerRelevancy", "ContextPrecision"):
        monkeypatch.setattr(C, cls, _fake_metric(cls, None, calls))
    from evaluate_rag import compute_ragas_metrics
    assert compute_ragas_metrics(_results(2)) == {}


# ── Perguntas sem resposta (SQuAD 2.0) ────────────────────────────────────────

def test_no_answer_scoring():
    from evaluate_squad import compute_exact_match, compute_f1_score, is_no_answer
    assert is_no_answer("unanswerable")
    assert is_no_answer("Não encontrei essa informação nos documentos carregados.")
    assert is_no_answer("I could not find this information in the provided documents.")
    assert not is_no_answer("1066")
    # Sem resposta: acerto só se recusar
    assert compute_exact_match("unanswerable", []) == 1.0
    assert compute_f1_score("unanswerable", []) == 1.0
    assert compute_exact_match("1066", []) == 0.0
    # Com resposta: recusa é erro
    assert compute_exact_match("unanswerable", ["1066"]) == 0.0


def test_metrics_split_answerable_and_unanswerable():
    from evaluate_squad import compute_squad_metrics
    results = [
        {"answer": "1066", "all_answers": ["1066"], "sources": [1]},          # acerto
        {"answer": "unanswerable", "all_answers": ["Rollo"], "sources": []},  # recusa indevida
        {"answer": "unanswerable", "all_answers": [], "sources": []},          # recusa correta
        {"answer": "Paris", "all_answers": [], "sources": [1]},                # alucinou
    ]
    m = compute_squad_metrics(results)
    assert m["has_ans_exact_match"] == 0.5
    assert m["false_refusal_rate"] == 0.5
    assert m["no_ans_accuracy"] == 0.5
    assert m["exact_match"] == 0.5


def test_loader_keeps_same_answerable_questions(monkeypatch):
    """--unanswerable acrescenta perguntas sem mudar as que têm resposta."""
    import datasets
    import evaluate_squad
    stream = [
        {"question": f"q{i}", "context": "c", "title": "t", "id": str(i),
         "answers": {"text": [] if i % 3 == 0 else [f"a{i}"]}}
        for i in range(30)
    ]
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: iter(stream))

    base = evaluate_squad.load_squad_dataset(n_samples=5)
    extra = evaluate_squad.load_squad_dataset(n_samples=5, n_unanswerable=3)

    assert [q["question"] for q in base] == [q["question"] for q in extra if q["all_answers"]]
    assert sum(1 for q in extra if not q["all_answers"]) == 3
