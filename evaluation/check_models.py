# evaluation/check_models.py
"""
Verifica os modelos de embeddings e de reranking configurados em
config/config.yaml, com os seus documentos reais.

Uso:
    python evaluation/check_models.py

O que confere:
  1. Dimensão e limite de tokens do modelo de embeddings
  2. Quantos chunks dos seus documentos passam do limite (e seriam truncados)
  3. Similaridade em português: pares equivalentes x perguntas diferentes,
     e o limiar sugerido para o cache semântico
  4. Ordenação do reranker em português e o score mínimo sugerido
  5. Velocidade de embeddings e de reranking nesta máquina
  6. Se o índice FAISS salvo precisa ser reconstruído

Na primeira execução os modelos são baixados (~470 MB + ~470 MB).
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

import logging

from src.utils import load_config, list_documents
from src.retrieval.vector_store import VectorStore

logging.getLogger().setLevel(logging.WARNING)  # só o relatório na saída

problems = []


def title(t):
    print(f"\n== {t} " + "=" * max(0, 60 - len(t)))


def check(ok, msg):
    print(f"  [{'OK' if ok else 'ATENÇÃO'}] {msg}")
    if not ok:
        problems.append(msg)


def main():
    cfg = load_config(str(ROOT / "config" / "config.yaml"))
    emb_name = cfg["embeddings"]["model"]
    rr_name  = cfg.get("reranker", {}).get("model")
    chunk_tokens = cfg["documents"]["chunk_tokens"]
    overlap_tokens = cfg["documents"]["chunk_overlap_tokens"]

    from sentence_transformers import SentenceTransformer, CrossEncoder

    # ── 1. Modelo de embeddings ──────────────────────────────────────────────
    title("1. Modelo de embeddings")
    t0 = time.perf_counter()
    model = SentenceTransformer(emb_name, device=cfg["embeddings"].get("device", "cpu"))
    print(f"  {emb_name}")
    print(f"  carregado em {time.perf_counter() - t0:.1f}s")
    dim, max_tokens = model.get_sentence_embedding_dimension(), model.max_seq_length
    print(f"  dimensão: {dim} | limite: {max_tokens} tokens")

    # ── 2. Chunks x limite de tokens ─────────────────────────────────────────
    title("2. Chunks dos seus documentos")
    docs = list_documents(str(ROOT / cfg["paths"]["documents"]))
    # Mesmo corte do sistema: medido em tokens do modelo de embeddings
    chunks = (VectorStore(embeddings=None).load_documents(
        docs, chunk_tokens, overlap_tokens, tokenizer=model.tokenizer) if docs else [])
    if not chunks:
        print("  Nenhum documento em data/documents — pulando.")
    else:
        lengths = [len(model.tokenizer(c.page_content)["input_ids"]) for c in chunks]
        over = sum(1 for n in lengths if n > max_tokens)
        pct = 100 * over / len(lengths)
        chars = [len(c.page_content) for c in chunks]
        print(f"  {len(chunks)} chunks (chunk_tokens={chunk_tokens}) | tokens: "
              f"média {np.mean(lengths):.0f}, máx {max(lengths)} | caracteres: média {np.mean(chars):.0f}")
        check(over == 0, f"{over} chunks ({pct:.1f}%) passam de {max_tokens} tokens e são truncados")
        if over:
            print(f"      Sugestão: reduza documents.chunk_tokens para {chunk_tokens - (max(lengths) - max_tokens) - 2}")

        t0 = time.perf_counter()
        sample = [c.page_content for c in chunks[:50]]
        model.encode(sample, normalize_embeddings=True)
        per_chunk = (time.perf_counter() - t0) / len(sample)
        print(f"  velocidade: {per_chunk * 1000:.0f} ms por chunk → indexar tudo leva ~{per_chunk * len(chunks):.0f}s")

    # ── 3. Similaridade em português e limiar do cache ───────────────────────
    title("3. Similaridade (cache semântico)")
    same = [  # mesma pergunta, outras palavras → devem ser parecidas
        ("O que é aprendizado de máquina?", "Explique o que é machine learning"),
        ("Como funciona uma rede neural convolucional?", "Qual o funcionamento de uma CNN?"),
        ("Quando os normandos chegaram à Inglaterra?", "Em que ano os normandos invadiram a Inglaterra?"),
    ]
    different = [  # perguntas diferentes → NÃO podem reaproveitar a resposta
        ("Qual é a capital da França?", "Qual é a capital da Alemanha?"),
        ("O que é uma rede neural recorrente?", "O que é uma rede neural convolucional?"),
        ("Quem fundou a empresa?", "Quando a empresa foi fundada?"),
    ]

    def cos(a, b):
        va, vb = model.encode([a, b], normalize_embeddings=True)
        return float(np.dot(va, vb))

    s_same = [cos(a, b) for a, b in same]
    s_diff = [cos(a, b) for a, b in different]
    for (a, b), s in zip(same, s_same):
        print(f"  equivalentes {s:.3f} | {a} ~ {b}")
    for (a, b), s in zip(different, s_diff):
        print(f"  diferentes   {s:.3f} | {a} ~ {b}")

    current = cfg.get("cache", {}).get("similarity_threshold", 0.92)
    check(max(s_diff) < current,
          f"cache.similarity_threshold ({current}) maior que a similaridade entre "
          f"perguntas diferentes (máx {max(s_diff):.3f})")
    suggested = round(max(s_diff) + 0.02, 2)
    if suggested >= 0.99:
        print("  Nenhum limiar seguro: perguntas diferentes ficaram quase idênticas. "
              "Desative o cache semântico (use use_cache=false) ou troque o modelo.")
    else:
        print(f"  Sugestão de cache.similarity_threshold: >= {suggested} "
              f"(equivalentes abaixo disso simplesmente não usam o cache)")

    # ── 4. Reranker ──────────────────────────────────────────────────────────
    title("4. Reranker")
    if not rr_name:
        print("  reranker.model não configurado — pulando.")
    else:
        t0 = time.perf_counter()
        reranker = CrossEncoder(rr_name, max_length=512)
        print(f"  {rr_name} (carregado em {time.perf_counter() - t0:.1f}s)")
        query = "Quando o ducado da Normandia foi fundado?"
        relevant = [
            "O Ducado da Normandia foi criado em 911 pelo tratado de Saint-Clair-sur-Epte, "
            "entre o rei Carlos III da França e o líder viking Rollo.",
            "Rollo recebeu as terras ao redor de Rouen em 911, dando origem ao ducado.",
        ]
        irrelevant = [
            "Redes neurais convolucionais são muito usadas em visão computacional.",
            "A capital da Alemanha é Berlim, a maior cidade do país.",
            "O RAG combina busca de documentos com geração de texto.",
        ]
        t0 = time.perf_counter()
        scores = reranker.predict([[query, p] for p in relevant + irrelevant])
        elapsed = time.perf_counter() - t0
        s_rel, s_irr = scores[:len(relevant)], scores[len(relevant):]
        for p, s in zip(relevant + irrelevant, scores):
            tag = "relevante  " if p in relevant else "irrelevante"
            print(f"  {tag} {s:7.3f} | {p[:70]}")
        check(min(s_rel) > max(s_irr), "todos os trechos relevantes ficaram acima dos irrelevantes")
        current_min = cfg["reranker"].get("min_score", 0.10)
        check(min(s_rel) >= current_min, f"min_score atual ({current_min}) não descarta os relevantes")
        print(f"  Faixa: relevantes {min(s_rel):.2f} a {max(s_rel):.2f} | "
              f"irrelevantes {min(s_irr):.2f} a {max(s_irr):.2f}")
        print(f"  velocidade: {elapsed / len(scores) * 1000:.0f} ms por par → "
              f"pool de {cfg['retrieval']['pool_size']} ≈ "
              f"{elapsed / len(scores) * cfg['retrieval']['pool_size']:.1f}s por pergunta")

    # ── 5. Índice salvo ──────────────────────────────────────────────────────
    title("5. Índice FAISS")
    chunking = f"{chunk_tokens}/{overlap_tokens} tokens"
    vs = VectorStore(embeddings=None, index_path=str(ROOT / cfg["paths"]["faiss_index"]),
                     embedding_model=emb_name, chunking=chunking)
    if not vs.index_exists():
        print("  Nenhum índice salvo: será criado no próximo build.")
    else:
        saved = vs._saved_meta()
        if saved.get("embedding_model") == emb_name and saved.get("chunking") == chunking:
            print("  Índice salvo usa o modelo e o chunking atuais.")
        else:
            print(f"  Índice salvo: modelo '{saved.get('embedding_model') or 'anterior'}', "
                  f"chunking '{saved.get('chunking') or 'anterior'}'. Será reconstruído "
                  f"automaticamente ao iniciar o servidor (a avaliação também reconstrói).")

    title("Resumo")
    if problems:
        print("  Pontos de atenção:")
        for p in problems:
            print(f"   - {p}")
        sys.exit(1)
    print("  Tudo certo.")


if __name__ == "__main__":
    main()
