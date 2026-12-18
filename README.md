# RAG Q&A System

Sistema de perguntas e respostas sobre documentos próprios, baseado em
Retrieval-Augmented Generation (RAG). Roda inteiramente local: os modelos
são servidos pelo Ollama e nenhum dado sai da máquina.

## Resultados

Avaliação com o SQuAD 2.0 (conjunto de validação), 50 perguntas com resposta,
execução apenas em CPU (Intel Core i7-6500U, 16 GB de RAM, sem GPU).

| Métrica | Mistral 7B | Qwen3 8B |
|---|---|---|
| F1 | 83,7% | 84,7% |
| Exact Match | 76,0% | 78,0% |
| Tempo médio por pergunta | 25,3 s | 28,0 s |

Com 50 perguntas, a diferença entre os dois modelos (uma pergunta no Exact
Match) está dentro da variação da amostra. Os erros, porém, mudam de perfil:
o Qwen3 acertou datas e nomes que o Mistral confundia (1185 em vez de 1082,
"Robert Guiscard" em vez de "Robert"), mas recusou uma pergunta que tinha
resposta e acrescentou palavras ao trecho esperado em outras.

Métricas RAGAS (Mistral 7B como juiz, 10 respostas):

| Métrica | Resultado |
|---|---|
| Context precision | 95,8% |
| Faithfulness | 75,0% |

A precisão de contexto indica que a busca entrega o trecho certo em quase
todas as perguntas; os erros restantes vêm da leitura do modelo. A métrica
answer relevancy (36,6%) não é informativa neste cenário: ela tenta
reconstruir a pergunta a partir da resposta, e respostas de uma ou duas
palavras não permitem isso.

Configuração: temperatura 0,2, modo `concise` (extração do trecho exato),
embeddings paraphrase-multilingual-MiniLM-L12-v2, reranker
mmarco-mMiniLMv2-L12-H384-v1, chunks de até 120 tokens, 4 trechos por
resposta. Para reproduzir:

```bash
python evaluation/evaluate_squad.py --samples 50 --model qwen3:8b --no-ragas
```

## Como funciona

```
Documentos → chunks de até 120 tokens (sobreposição de 20)
           → embeddings multilíngues (paraphrase-multilingual-MiniLM-L12-v2)
           → índice FAISS

Pergunta   → FAISS: 40 candidatos mais próximos   (recall)
           → cross-encoder multilíngue: 4 mais relevantes   (precisão)
           → LLM (Ollama) gera a resposta com base nesses trechos
```

A busca vetorial é rápida e traz um conjunto amplo de candidatos. O
cross-encoder, mais lento e mais preciso, avalia cada par
pergunta–trecho e reordena esse conjunto antes da geração.

Os dois modelos são multilíngues e funcionam com documentos e perguntas em
português. O modelo de embeddings lê no máximo 128 tokens por trecho, por isso
os chunks são medidos com o tokenizador do próprio modelo, e nenhum é truncado,
em qualquer idioma. Ao trocar o modelo ou o chunking em `config/config.yaml`,
o índice é reconstruído automaticamente.

## Funcionalidades

**Recuperação e geração**
- Busca vetorial com FAISS e reordenação com cross-encoder, ambos multilíngues
- Chunking por seções, parágrafos e frases
- Respostas em streaming: o texto aparece conforme é gerado
- Histórico curto de conversa para perguntas de continuação
- Tempo de cada etapa (busca, primeiro token, geração) registrado no log
- Quando nenhum trecho é relevante, a resposta é "não encontrei" (no idioma
  da pergunta), sem chamar o LLM, em vez de uma resposta baseada em contexto
  irrelevante

**Modelos e modos**
- Modelos via Ollama: Qwen3 8B, Qwen3 4B, Mistral 7B, Llama 2, Neural Chat,
  OpenChat e DeepSeek R1, com troca em tempo de execução
- Raciocínio (`<think>`) desligado automaticamente nos modelos que o têm
- Modos de conhecimento: apenas documentos, híbrido e conciso

**Cache**
- Cache semântico de respostas, separado por modelo e por modo, usando o
  mesmo modelo de embeddings da busca
- Expiração em 24 horas e limpeza automática quando a base muda

**Ingestão de documentos**
- Upload de PDF, DOCX, TXT e Markdown
- Conectores para Google Drive, Confluence e páginas web (com crawling)
- Reconstrução automática do índice após cada sincronização

**Multiusuário**
- Login com usuário e senha; perfis de administrador e de usuário comum
- Controle de acesso por categoria: cada subpasta de `data/documents/` é uma
  categoria, e cada usuário só consulta as categorias liberadas para ele
- Isolamento entre usuários: histórico de conversa, cache e exemplos
  aprendidos não passam conteúdo restrito de um usuário para outro

**Aprendizado por feedback**
- Avaliação das respostas (útil / não útil) com comentários
- Extração de regras de comportamento e exemplos corrigidos a partir dos
  feedbacks negativos, aplicados nas respostas seguintes

## Tecnologias

| Camada | Tecnologia |
|---|---|
| Backend | Python 3.11+, FastAPI |
| LLM | Ollama |
| Embeddings | Sentence Transformers (paraphrase-multilingual-MiniLM-L12-v2) |
| Busca vetorial | FAISS |
| Reordenação | Cross-encoder (mmarco-mMiniLMv2-L12-H384-v1) |
| Orquestração | LangChain 1.x |
| Persistência | SQLite (interações, feedback e cache) |
| Frontend | HTML, CSS e JavaScript |
| Testes | pytest (144 testes) |
| Avaliação | SQuAD 2.0, Amnesty QA, RAGAS |

## Instalação

Pré-requisitos: Python 3.11+ e [Ollama](https://ollama.com).

```bash
git clone https://github.com/fehnicchio/rag-system.git
cd rag-system

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
ollama pull mistral             # ou: ollama pull qwen3:8b

python server.py
```

A interface fica em http://localhost:8000. Na primeira execução, os modelos de
embeddings e de reordenação são baixados do Hugging Face (cerca de 1 GB).

Para conferir os modelos com os seus documentos (limite de tokens dos chunks,
similaridade em português, ordenação do reranker e limiares sugeridos):

```bash
python evaluation/check_models.py
```

O script `setup.py` verifica o ambiente (Python, Ollama, dependências e
imports do projeto):

```bash
python setup.py          # verifica e instala o que faltar
python setup.py --fix    # realinha as dependências com o requirements.txt
python setup.py --run    # verifica e sobe o servidor
```

## Multiusuário

No primeiro startup é criado um administrador. A senha é gerada
aleatoriamente e mostrada uma única vez no log do servidor; para defini-la,
use variáveis de ambiente antes do primeiro startup:

```bash
export ADMIN_USERNAME=admin
export ADMIN_PASSWORD="uma-senha-forte"
python server.py
```

Categorias são subpastas de `data/documents/`:

```
data/documents/
├── politica-geral.pdf      categoria "geral": visível para todos
├── fraude/casos.pdf        só para quem tem a categoria "fraude"
└── rh/beneficios.docx      só para quem tem a categoria "rh"
```

| | Administrador | Usuário comum |
|---|---|---|
| Consultar | Todos os documentos | "geral" e as categorias liberadas |
| Enviar documentos | Qualquer categoria, ou criar uma nova | "geral" e as suas categorias, sem substituir arquivos existentes |
| Remover documentos, construir a base, conectores | Sim | Não |
| Gerenciar usuários e categorias | Sim | Não |
| Trocar o modelo (vale para todos) | Sim | Não |

O filtro de categoria é aplicado antes do reranker, de modo que as respostas
de um usuário restrito usam os melhores trechos entre os que ele pode ver.
Respostas geradas para usuários restritos não entram no cache compartilhado,
e o histórico de conversa é separado por usuário.

Para uso fora de uma rede local, coloque o servidor atrás de HTTPS: os
tokens de login trafegam no cabeçalho de cada requisição.

## Uso

**Interface web**

1. Entre com o usuário administrador e, em Usuários, crie os demais usuários
   e libere as categorias de cada um.
2. Adicione documentos pelo painel Documentos ou por um dos conectores,
   escolhendo a categoria de destino.
3. Aguarde a reconstrução da base (automática) ou use Construir Base.
4. Escolha o modelo e o modo de conhecimento e faça as perguntas.
5. Avalie as respostas; em Aprendizado, use Analisar e Aprender para
   incorporar os feedbacks.

**API**

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "sua-senha"}' | python -c "import sys,json;print(json.load(sys.stdin)['token'])")

curl -X POST http://localhost:8000/api/query \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "O que é RAG?", "knowledge_mode": "docs_only"}'
```

Todas as rotas, exceto o login, exigem o cabeçalho `Authorization: Bearer <token>`.
A documentação interativa fica em http://localhost:8000/docs.

| Método | Endpoint | Descrição |
|---|---|---|
| POST | `/api/auth/login` | Login; devolve o token (rota pública) |
| GET | `/api/auth/me` | Usuário atual e categorias liberadas |
| POST | `/api/auth/change-password` | Troca a própria senha |
| GET/POST | `/api/admin/users` | Lista e cria usuários (admin) |
| DELETE | `/api/admin/users/{usuário}` | Remove um usuário (admin) |
| PUT | `/api/admin/users/{usuário}/categories` | Define as categorias de um usuário (admin) |
| POST | `/api/admin/users/{usuário}/reset-password` | Redefine a senha de um usuário (admin) |
| GET | `/api/categories` | Categorias visíveis para o usuário |
| GET | `/api/status` | Estado do sistema e documentos carregados |
| POST | `/api/init` | Inicializa o sistema manualmente |
| POST | `/api/build` | Reconstrói a base de conhecimento |
| GET | `/api/build/status` | Estado da última reconstrução |
| POST | `/api/query` | Faz uma pergunta |
| POST | `/api/query/stream` | Faz uma pergunta com resposta em streaming (NDJSON) |
| POST | `/api/feedback` | Registra a avaliação de uma resposta |
| POST | `/api/chat/reset` | Limpa o histórico da conversa |
| GET | `/api/documents` | Lista os documentos |
| DELETE | `/api/documents?path=...` | Remove um documento (admin) |
| POST | `/api/upload` | Envia arquivos |
| POST | `/api/scraper/sync` | Captura páginas web |
| GET | `/api/models` | Lista modelos e modos |
| POST | `/api/settings/model` | Troca o modelo |
| POST | `/api/settings/mode` | Troca o modo de conhecimento |
| GET | `/api/stats` | Estatísticas de uso e de cache |
| POST | `/api/cache/clear` | Limpa o cache |
| GET | `/api/learning/status` | Estado do aprendizado |
| POST | `/api/learn` | Processa os feedbacks pendentes |
| POST | `/api/learning/reset` | Remove o aprendizado acumulado |

Os conectores têm rotas próprias em `/api/drive/*` e `/api/confluence/*`.

## Estrutura

```
rag-system/
├── server.py                    API FastAPI
├── setup.py                     Verificação do ambiente
├── frontend/index.html          Interface web
├── config/config.yaml           Configuração (chunks, recuperação, geração)
├── src/
│   ├── rag_system.py            Orquestração do pipeline
│   ├── embeddings/              Modelo de embeddings
│   ├── retrieval/               Carregamento, chunking e índice FAISS
│   ├── ranking/                 Cross-encoder
│   ├── generation/              Prompts e chamada ao LLM
│   ├── cache/                   Cache semântico
│   ├── auth/                    Senhas (PBKDF2) e tokens de login
│   ├── database/                Usuários, interações e feedback (SQLite)
│   ├── learning/                Aprendizado por feedback
│   └── connectors/              Google Drive, Confluence e web
├── evaluation/                  Avaliação (SQuAD 2.0, Amnesty QA, RAGAS) e check_models.py
├── tests/                       Testes automatizados
├── docs/API.md                  Documentação da API
└── data/documents/              Documentos indexados
```

## Avaliação

```bash
# SQuAD 2.0: F1 e Exact Match
python evaluation/evaluate_squad.py --samples 50 --model mistral --no-ragas

# Acrescenta 20 perguntas sem resposta: mede se o sistema recusa em vez de
# inventar, e quantas perguntas com resposta ele recusou indevidamente
python evaluation/evaluate_squad.py --samples 50 --unanswerable 20 --no-ragas

# Com métricas RAGAS (faithfulness, answer relevancy, context precision),
# usando o próprio modelo do Ollama como juiz
python evaluation/evaluate_squad.py --samples 50 --model mistral --ragas-samples 10
```

O RAGAS chama o LLM cerca de seis vezes por resposta avaliada; em CPU, limite
a quantidade com `--ragas-samples`. A telemetria do RAGAS fica desligada.

### Calibrar o corte do reranker

Quando nenhum trecho recuperado atinge `reranker.min_score`, o sistema responde
"não encontrei" sem chamar o LLM. O corte serve para barrar perguntas fora do
assunto dos documentos. Para perguntas do mesmo assunto, o LLM decide se há
resposta, porque a nota do reranker não separa bem esses dois casos: as
perguntas sem resposta do SQuAD 2.0 recebem notas parecidas com as que têm
resposta.

```bash
# 1. Rodada com o corte desligado, incluindo 12 perguntas fora do assunto
python evaluation/evaluate_squad.py --samples 50 --unanswerable 20 \
    --off-topic 12 --min-score -100 --no-ragas

# 2. Simula vários cortes sobre essa rodada, sem chamar o LLM de novo
python evaluation/calibrate_threshold.py evaluation/squad_<data>.json
```

O script mostra a nota do reranker por tipo de pergunta e, para cada corte, o
EM, as recusas indevidas e quantas perguntas sem resposta e fora do assunto
foram recusadas. Ele recomenda o maior corte que não recusa nenhuma pergunta
com resposta a mais do que a rodada sem corte (ajustável com `--tolerance`).
A nota do reranker não depende do LLM, então uma rodada com um modelo serve
para os dois.

## Testes

```bash
pytest tests/
```

Os testes rodam isolados, com banco, cache, documentos e segredo de login em
diretórios temporários, e não dependem do Ollama nem do download de modelos.

## Privacidade

Os modelos rodam localmente pelo Ollama, e os documentos permanecem na
máquina. Nenhum conteúdo é enviado a APIs externas, exceto quando um
conector (Google Drive, Confluence ou web) é usado explicitamente para
buscar documentos.

## Licença

[PolyForm Noncommercial License 1.0.0](LICENSE)

## Autor

Fernando H. Velame Nicchio — Engenheiro de Computação.
Backend, visão computacional e IA.

[github.com/fehnicchio](https://github.com/fehnicchio)
