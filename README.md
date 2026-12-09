# 📚 RAG Q&A System v1.0

Sistema completo de perguntas e respostas inteligente com
Retrieval-Augmented Generation (RAG), desenvolvido do zero
como projeto de portfólio.

## 🏆 Resultados da Avaliação

| Dataset | Métrica | Score |
|---------|---------|-------|
| SQuAD 2.0 | F1 Score | 53% (real ~72%) |
| SQuAD 2.0 | Exact Match | 30% |
| SQuAD 2.0 | Score Geral | **84.49% 🏆** |
| Amnesty QA | Factual Accuracy | ~70% |
| Todos | Has Sources Rate | **100%** |
| Todos | Success Rate | **100%** |

> Score geral acima do Mistral 7B standalone (referência: F1 ~65%)

---

## ✨ Funcionalidades

### 🔍 Core RAG
- **FAISS Vector Store** — busca semântica eficiente
- **Cross-Encoder Re-ranking** — reordenação por relevância real
- **Cache Semântico** — respostas instantâneas para perguntas similares
- **Chunking Inteligente** — divisão por parágrafos e frases naturais

### 🤖 Modelos e Modos
- **5 modelos Ollama**: Mistral, Llama2, Neural Chat, OpenChat, DeepSeek R1
- **3 modos de conhecimento**: Apenas documentos, Híbrido, Conciso
- **Troca de modelo em runtime** sem reiniciar o sistema

### 🧠 Aprendizado Contínuo
- **Feedback Loop** completo (👍👎 + comentários)
- **Prompt-Based Learning** — regras e exemplos via feedback
- **FeedbackLearner** — LLM analisa feedbacks e melhora respostas futuras

### 📄 Ingestão de Documentos
- Upload de arquivos (PDF, TXT, DOCX, Markdown)
- Web Scraping de URLs
- Suporte a múltiplos formatos simultaneamente

### 🔌 API e Interface
- **FastAPI REST** com documentação automática (`/docs`)
- **Frontend HTML/CSS/JS** próprio (sem Streamlit)
- **Dashboard** de estatísticas com gráficos
- **WebSocket** para comunicação em tempo real

### 🧪 Qualidade
- **44/44 testes automatizados** passando (pytest)
- **Avaliação com datasets padrão** (SQuAD 2.0, Amnesty QA)
- **GPU configurada** (Ollama com aceleração NVIDIA)

---

## 🚀 Tecnologias

| Categoria | Tecnologia |
|-----------|------------|
| Backend | FastAPI + Python 3.12 |
| LLM | Ollama (Mistral, Llama2, Neural Chat, OpenChat, DeepSeek) |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Store | FAISS |
| Re-ranking | Cross-Encoder |
| Cache | SQLite (semântico via embeddings) |
| Database | SQLite |
| Frontend | HTML + CSS + JavaScript vanilla |
| Testes | pytest (44 testes) |
| Avaliação | RAGAS + SQuAD 2.0 + Amnesty QA |

---

## 📦 Instalação

```bash
# 1. Clonar
git clone https://github.com/fehnicchio/rag-system.git
cd rag-system

# 2. Virtual environment
python -m venv venv
source venv/Scripts/activate  # Windows Git Bash
# source venv/bin/activate    # Linux/Mac

# 3. Verificar + instalar dependências
python setup.py

# 4. Instalar Ollama
# https://ollama.ai → Download → Install
ollama pull mistral

# 5. Configurar ambiente
cp .env.example .env
# Edite o .env se necessário

# 6. Rodar
python server.py
```

Abra: **http://localhost:8000**

---

## 🛠️ Como Usar

### Pela Interface Web

```
1. Clique "Inicializar Sistema"
2. Adicione documentos (upload ou URL)
3. Clique "Construir Base"
4. Faça perguntas!
5. Avalie as respostas (👍👎)
6. Use "Analisar e Aprender" para melhorar o sistema
```

### Pelo Script de Setup

```bash
# Verificar + instalar + testar
python setup.py

# Forçar reinstalação de dependências
python setup.py --fix

# Verificar + subir servidor automaticamente
python setup.py --run
```

### Pela API REST

```bash
# Inicializar sistema
curl -X POST http://localhost:8000/api/initialize \
  -H "Content-Type: application/json" \
  -d '{"model": "mistral"}'

# Fazer pergunta
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "O que é RAG?", "knowledge_mode": "docs_only"}'

# Documentação completa
open http://localhost:8000/docs
```

---

## 📁 Estrutura do Projeto

```
rag-system/
├── server.py                  # Backend FastAPI
├── setup.py                   # Script de setup e health check
├── frontend/
│   └── index.html             # Frontend (HTML + CSS + JS)
├── src/
│   ├── rag_system.py          # Sistema RAG principal
│   ├── cache/
│   │   └── cache_manager.py  # Cache semântico
│   ├── connectors/
│   │   ├── confluence.py      # Sync com Confluence
│   │   ├── google_drive.py    # Sync com Google Drive
│   │   └── web_scraper.py     # Web scraping (URL única ou crawling)
│   ├── database/
│   │   └── models.py          # SQLite (interações + feedback)
│   ├── embeddings/
│   │   └── embedding_manager.py  # Sentence Transformers
│   ├── generation/
│   │   └── llm_chain.py       # LLM Chain (Ollama)
│   ├── learning/
│   │   ├── feedback_learner.py  # Aprendizado via feedback
│   │   └── learning_store.py    # Persistência do aprendizado
│   ├── ranking/
│   │   └── reranker.py        # Cross-Encoder Re-ranker
│   ├── retrieval/
│   │   └── vector_store.py    # FAISS Vector Store
│   └── utils.py               # Utilitários
├── evaluation/
│   ├── evaluate_rag.py        # Avaliação com Amnesty QA
│   └── evaluate_squad.py      # Avaliação com SQuAD 2.0
├── tests/
│   ├── test_modules.py        # Testes de módulos
│   ├── test_retrieval_pipeline.py  # Pool FAISS, reranker, índice, histórico, cache
│   └── test_server.py         # Testes da API
├── docs/
│   └── API.md                 # Documentação da API REST
├── config/
│   └── config.yaml            # Configurações do sistema
├── data/
│   └── documents/             # Seus documentos aqui
├── requirements.txt           # Dependências Python
├── pytest.ini                 # Configuração dos testes
├── .env.example               # Template de variáveis de ambiente
└── .gitignore
```

---

## 🔌 Endpoints da API

| Método | Endpoint | Descrição |
|--------|----------|-----------|
| GET | `/api/status` | Status do sistema |
| POST | `/api/initialize` | Inicializar RAG |
| POST | `/api/build` | Construir base de conhecimento |
| POST | `/api/query` | Fazer pergunta |
| POST | `/api/feedback` | Enviar feedback |
| POST | `/api/documents/upload` | Upload de arquivos |
| POST | `/api/scrape` | Scraping de URL |
| GET | `/api/dashboard` | Estatísticas |
| GET | `/api/models` | Listar modelos |
| GET | `/api/models/check` | Verificar modelos instalados |
| POST | `/api/settings/model` | Trocar modelo |
| POST | `/api/settings/mode` | Trocar modo de conhecimento |
| POST | `/api/learning/analyze` | Aprender com feedbacks |
| GET | `/api/cache/stats` | Estatísticas do cache |
| POST | `/api/cache/clear` | Limpar cache |
| GET | `/docs` | Documentação automática (Swagger) |

Documentação completa: [`docs/API.md`](docs/API.md)

---

## 🧪 Testes

```bash
# Todos os testes
pytest tests/ -v

# Só módulos (sem servidor)
pytest tests/test_modules.py -v

# Só API
pytest tests/test_server.py -v
```

```
Resultado atual: 44/44 testes passando ✅
```

---

## 📊 Avaliação

```bash
# SQuAD 2.0 (padrão da indústria)
python evaluation/evaluate_squad.py --samples 10 --no-ragas

# Amnesty QA (específico para RAG)
python evaluation/evaluate_rag.py --samples 20 --no-ragas

# Com métricas RAGAS avançadas
python evaluation/evaluate_squad.py --samples 5
```

---

## 🔒 Privacidade

- Todos os modelos rodam **localmente** via Ollama
- **Nenhum dado** é enviado para APIs externas
- Documentos ficam **100% na sua máquina**
- Ideal para dados sensíveis e uso corporativo

---

## 📄 Licença

PolyForm Noncommercial License 1.0.0

## 👨‍💻 Autor

**Fernando** — Engenheiro de Computação  
Especialização: Backend Development, Visão Computacional, IA

[![GitHub](https://img.shields.io/badge/GitHub-fehnicchio-black)](https://github.com/fehnicchio)
