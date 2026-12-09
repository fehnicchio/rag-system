# 📡 RAG Q&A System — Documentação da API

Base URL: `http://localhost:8000`

Documentação interativa: `http://localhost:8000/docs`

---

## 🔐 Autenticação

Nenhuma autenticação necessária (uso local).

---

## 📊 Status e Inicialização

### `GET /api/status`
Retorna o estado atual do sistema.

**Resposta:**
```json
{
  "initialized": true,
  "system_ready": true,
  "documents_count": 5,
  "documents": ["arquivo.pdf", "artigo.txt"],
  "model": "mistral",
  "knowledge_mode": "docs_only"
}
```

---

### `POST /api/initialize`
Inicializa o sistema RAG.

**Body:**
```json
{
  "model": "mistral"
}
```

**Resposta:**
```json
{
  "success": true,
  "message": "Sistema inicializado com modelo mistral"
}
```

---

### `POST /api/build`
Constrói o índice FAISS com os documentos em `data/documents/`.

**Resposta:**
```json
{
  "success": true,
  "message": "Base construída com 42 chunks"
}
```

---

## ❓ Perguntas

### `POST /api/query`
Faz uma pergunta ao sistema RAG.

**Body:**
```json
{
  "question": "O que é RAG?",
  "knowledge_mode": "docs_only"
}
```

**Parâmetros `knowledge_mode`:**

| Valor | Descrição |
|-------|-----------|
| `docs_only` | Responde apenas com base nos documentos |
| `hybrid` | Documentos + conhecimento geral da IA |
| `concise` | Resposta curta e direta |

**Resposta:**
```json
{
  "answer": "RAG é uma técnica que combina busca de documentos com geração de texto.",
  "sources": [
    {
      "content": "RAG (Retrieval-Augmented Generation)...",
      "source": "data/documents/artigo.pdf"
    }
  ],
  "interaction_id": 42,
  "from_cache": false,
  "elapsed_sec": 31.5,
  "timings": {"retrieval_sec": 0.4, "generation_sec": 31.1}
}
```

Se o LLM falhar (ex.: Ollama fora do ar), retorna **503** e nada é salvo no cache.

### `POST /api/query/stream`
Mesmo body do `/api/query`, mas a resposta chega aos poucos, em **NDJSON**
(um objeto JSON por linha). O tempo total é o mesmo; a primeira palavra
aparece em poucos segundos. É a rota usada pelo frontend.

```
{"type": "token", "text": "RAG é "}
{"type": "token", "text": "uma técnica..."}
{"type": "done", "answer": "RAG é uma técnica...", "sources": [...], "interaction_id": 42,
 "elapsed_sec": 31.5, "timings": {"retrieval_sec": 0.4, "first_token_sec": 2.1, "generation_sec": 31.1},
 "from_cache": false, "knowledge_mode": "docs_only", "model_used": "mistral"}
```

Em caso de falha durante a geração, a última linha é
`{"type": "error", "detail": "..."}` e nada é salvo.
Respostas do cache chegam como uma única linha `done`.

---

## 👍 Feedback

### `POST /api/feedback`
Envia avaliação de uma resposta.

**Body:**
```json
{
  "interaction_id": 42,
  "is_helpful": true,
  "comment": "Resposta clara e objetiva"
}
```

**Regras:**
- `is_helpful`: `true`, `false` ou `null`
- `comment`: opcional
- Pelo menos um dos dois deve ser fornecido

**Resposta:**
```json
{
  "success": true
}
```

---

## 📄 Documentos

### `POST /api/documents/upload`
Faz upload de arquivos para `data/documents/`.

**Form Data:**
- `files`: arquivos (PDF, TXT, DOCX, MD)

**Resposta:**
```json
{
  "count": 2,
  "files": ["documento.pdf", "artigo.txt"],
  "message": "2 arquivo(s) enviado(s) com sucesso"
}
```

---

### `POST /api/scrape`
Extrai conteúdo de uma URL e salva como documento.

**Body:**
```json
{
  "url": "https://exemplo.com/artigo"
}
```

**Resposta:**
```json
{
  "success": true,
  "filename": "exemplo.com_artigo.txt",
  "length": 4523,
  "title": "Título do Artigo"
}
```

---

## ⚙️ Configurações

### `GET /api/models`
Lista modelos disponíveis.

**Resposta:**
```json
{
  "models": {
    "mistral": {
      "label": "Mistral 7B",
      "icon": "⚡",
      "desc": "Rápido e eficiente.",
      "speed": "Rápido"
    }
  },
  "selected": "mistral"
}
```

---

### `GET /api/models/check`
Verifica quais modelos estão instalados no Ollama.

**Resposta:**
```json
{
  "models": {
    "mistral": { "installed": true, "label": "Mistral 7B" },
    "llama2":  { "installed": false, "label": "Llama 2 7B" }
  },
  "installed_raw": ["mistral"],
  "selected": "mistral"
}
```

---

### `POST /api/settings/model`
Troca o modelo ativo.

**Body:**
```json
{
  "model": "llama2"
}
```

---

### `POST /api/settings/mode`
Troca o modo de conhecimento.

**Body:**
```json
{
  "mode": "hybrid"
}
```

---

## ⚡ Cache

### `GET /api/cache/stats`
Retorna estatísticas do cache semântico.

**Resposta:**
```json
{
  "cached_responses": 11,
  "total_cache_hits": 24,
  "hit_rate": 68.5
}
```

---

### `POST /api/cache/clear`
Limpa todo o cache.

**Resposta:**
```json
{
  "success": true,
  "message": "Cache limpo"
}
```

---

## 📊 Dashboard

### `GET /api/dashboard`
Retorna dados para o dashboard de estatísticas.

**Resposta:**
```json
{
  "kpis": {
    "total_interactions": 47,
    "helpful_count": 38,
    "not_helpful_count": 4,
    "helpful_rate": 90.5,
    "cache_hit_rate": 68.5
  },
  "questions_per_day": [
    { "dia": "2026-08-19", "total": 12 }
  ],
  "models_used": [
    { "model_used": "mistral", "total": 45 }
  ],
  "recent_interactions": [
    {
      "pergunta": "O que é RAG?",
      "resposta": "RAG é...",
      "modelo": "mistral",
      "quando": "2026-08-19 22:30"
    }
  ]
}
```

---

## 🧠 Aprendizado

### `POST /api/learning/analyze`
Analisa feedbacks negativos e gera regras + exemplos.

**Resposta:**
```json
{
  "success": true,
  "processed": 3,
  "new_rules": ["Seja mais direto", "Cite sempre as fontes"],
  "new_examples": 3,
  "store_summary": {
    "rules_count": 5,
    "examples_count": 8
  }
}
```

---

## 🔢 Códigos de Status HTTP

| Código | Significado |
|--------|-------------|
| 200 | Sucesso |
| 400 | Requisição inválida (falta campo obrigatório) |
| 404 | Recurso não encontrado |
| 422 | Erro de validação (tipo errado) |
| 500 | Erro interno do servidor |
| 503 | Sistema não inicializado |

---

## 🚀 Exemplos de Uso

### cURL
```bash
# Inicializar
curl -X POST http://localhost:8000/api/initialize \
  -H "Content-Type: application/json" \
  -d '{"model": "mistral"}'

# Fazer pergunta
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "O que é RAG?", "knowledge_mode": "docs_only"}'

# Upload de arquivo
curl -X POST http://localhost:8000/api/documents/upload \
  -F "files=@documento.pdf"
```

### Python
```python
import requests

# Fazer pergunta
response = requests.post(
    "http://localhost:8000/api/query",
    json={"question": "O que é RAG?"}
)
print(response.json()["answer"])
```

### JavaScript
```javascript
const response = await fetch("http://localhost:8000/api/query", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "O que é RAG?" })
});
const data = await response.json();
console.log(data.answer);
```