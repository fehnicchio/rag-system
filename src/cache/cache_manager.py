# src/cache/cache_manager.py
import os
import sqlite3
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class CacheManager:
    """Gerenciar cache de respostas RAG"""
    
    DEFAULT_SIMILARITY_THRESHOLD = 0.92

    def __init__(self, cache_db=None, embedding_model=None,
                 similarity_threshold=None, embeddings_provider=None):
        """
        Inicializar cache
        
        Args:
            cache_db:             Caminho do banco de cache
            embedding_model:      Modelo de embeddings (config.yaml → embeddings.model)
            similarity_threshold: Similaridade mínima para o cache semântico
            embeddings_provider:  Função que devolve os embeddings já carregados
                                  pelo RAGSystem (ou None), para não carregar o
                                  mesmo modelo duas vezes na memória
        """
        self.cache_db = cache_db or os.getenv("RAG_CACHE_DB", "data/response_cache.db")
        cache_db = self.cache_db
        self.embedding_model = embedding_model
        self.similarity_threshold = (
            self.DEFAULT_SIMILARITY_THRESHOLD if similarity_threshold is None else similarity_threshold
        )
        self._embeddings_provider = embeddings_provider
        Path(cache_db).parent.mkdir(parents=True, exist_ok=True)
        self.init_cache()
    
    def init_cache(self):
        """Criar tabela de cache"""
        conn = sqlite3.connect(self.cache_db)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS response_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question_hash TEXT UNIQUE NOT NULL,
                question_text TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                accessed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                hit_count INTEGER DEFAULT 0,
                ttl_hours INTEGER DEFAULT 24
            )
        """)

        # Migração: respostas mudam conforme o modo (docs_only / hybrid /
        # concise) e o modelo (mistral / qwen3:8b ...), então os dois fazem
        # parte da chave do cache.
        columns = {row[1] for row in cursor.execute("PRAGMA table_info(response_cache)")}
        if "knowledge_mode" not in columns:
            cursor.execute("ALTER TABLE response_cache ADD COLUMN knowledge_mode TEXT DEFAULT ''")
        if "model_name" not in columns:
            cursor.execute("ALTER TABLE response_cache ADD COLUMN model_name TEXT DEFAULT ''")
        
        conn.commit()
        conn.close()
    
    # Entrada válida = ainda dentro do TTL (antes ttl_hours era salvo mas
    # nunca verificado, e as respostas ficavam no cache para sempre).
    _NOT_EXPIRED = "datetime(created_at, '+' || ttl_hours || ' hours') > CURRENT_TIMESTAMP"

    def _hash_question(self, question, knowledge_mode='', model_name=''):
        """
        Criar hash da pergunta (+ modo) para busca rápida
        
        Normaliza pergunta (lowercase, sem espaços extras)
        """
        # Normalizar pergunta
        normalized = question.lower().strip()
        # Remover pontuação extra
        normalized = normalized.replace('?', '').replace('!', '')
        
        # Hash SHA256
        if knowledge_mode:
            normalized = f"{knowledge_mode}|{normalized}"
        if model_name:
            normalized = f"{model_name}|{normalized}"
        return hashlib.sha256(normalized.encode()).hexdigest()
    
    def get(self, question, knowledge_mode='', model_name=''):
        """
        Buscar resposta em cache
        
        Args:
            question: Pergunta do usuário
        
        Returns:
            Dict com resposta e metadados, ou None
        """
        try:
            question_hash = self._hash_question(question, knowledge_mode, model_name)
            
            conn = sqlite3.connect(self.cache_db)
            cursor = conn.cursor()
            
            cursor.execute(f"""
                SELECT id, answer, sources, hit_count, created_at
                FROM response_cache
                WHERE question_hash = ? AND {self._NOT_EXPIRED}
            """, (question_hash,))
            
            result = cursor.fetchone()
            
            if result:
                cache_id, answer, sources_json, hit_count, created_at = result
                
                # Atualizar último acesso e contador
                cursor.execute("""
                    UPDATE response_cache
                    SET accessed_at = CURRENT_TIMESTAMP, hit_count = hit_count + 1
                    WHERE id = ?
                """, (cache_id,))
                
                conn.commit()
                conn.close()  # antes a conexão ficava aberta em todo HIT
                
                sources = json.loads(sources_json) if sources_json else []
                
                logger.info(f"✅ Cache HIT: '{question[:50]}...' (acesso #{hit_count + 1})")
                
                return {
                    'answer': answer,
                    'sources': sources,
                    'from_cache': True,
                    'cached_at': created_at
                }
            
            logger.info(f"⏭️ Cache MISS: '{question[:50]}...'")
            conn.close()
            return None
        
        except Exception as e:
            logger.error(f"Erro ao buscar cache: {e}")
            return None
    
    def set(self, question, answer, sources, ttl_hours=24, knowledge_mode='', model_name=''):
        """
        Salvar resposta em cache
        
        Args:
            question: Pergunta original
            answer: Resposta do RAG
            sources: Lista de documentos fonte
            ttl_hours: Tempo de vida em horas
        """
        try:
            question_hash = self._hash_question(question, knowledge_mode, model_name)
            sources_json = json.dumps(sources)
            
            conn = sqlite3.connect(self.cache_db)
            cursor = conn.cursor()
            
            # Usar INSERT OR REPLACE para atualizar se já existe
            cursor.execute("""
                INSERT OR REPLACE INTO response_cache
                (question_hash, question_text, answer, sources, ttl_hours, knowledge_mode, model_name)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (question_hash, question, answer, sources_json, ttl_hours, knowledge_mode, model_name))
            
            conn.commit()
            conn.close()
            
            logger.info(f"💾 Cache SAVE: '{question[:50]}...'")
        
        except Exception as e:
            logger.error(f"Erro ao salvar cache: {e}")
    
    def clear(self):
        """Limpar todo o cache"""
        try:
            conn = sqlite3.connect(self.cache_db)
            cursor = conn.cursor()
            
            cursor.execute("DELETE FROM response_cache")
            
            conn.commit()
            conn.close()
            
            logger.info("✅ Cache limpo")
        
        except Exception as e:
            logger.error(f"Erro ao limpar cache: {e}")
    
    def get_statistics(self):
        """Retornar estatísticas do cache"""
        try:
            conn = sqlite3.connect(self.cache_db)
            cursor = conn.cursor()
            
            # Total de respostas em cache
            cursor.execute("SELECT COUNT(*) FROM response_cache")
            total = cursor.fetchone()[0]
            
            # Total de acessos ao cache
            cursor.execute("SELECT SUM(hit_count) FROM response_cache")
            total_hits = cursor.fetchone()[0] or 0
            
            # Taxa de acerto
            hit_rate = (total_hits / (total + total_hits) * 100) if (total + total_hits) > 0 else 0
            
            conn.close()
            
            return {
                'cached_responses': total,
                'total_cache_hits': total_hits,
                'hit_rate': hit_rate
            }
        
        except Exception as e:
            logger.error(f"Erro ao obter estatísticas: {e}")
            return {
                'cached_responses': 0,
                'total_cache_hits': 0,
                'hit_rate': 0
            }
    def _get_embeddings(self):
        """Embeddings do RAGSystem, se houver; senão carrega o modelo configurado."""
        if not hasattr(self, '_embeddings'):
            shared = self._embeddings_provider() if self._embeddings_provider else None
            if shared is not None:
                self._embeddings = shared
            else:
                from src.embeddings.embedding_manager import load_embeddings, DEFAULT_EMBEDDING_MODEL
                self._embeddings = load_embeddings(self.embedding_model or DEFAULT_EMBEDDING_MODEL)
        return self._embeddings

    def get_semantic(self, question: str, similarity_threshold: float = None,
                     knowledge_mode: str = '', model_name: str = ''):
        """
        Busca semântica no cache usando embeddings.
        Retorna resposta se encontrar pergunta similar acima do threshold.
        
        Args:
            question:             Pergunta atual
            similarity_threshold: Similaridade mínima (0-1); padrão: o do config
        
        Returns:
            Dict com resposta ou None
        """
        try:
            import numpy as np

            if similarity_threshold is None:
                similarity_threshold = self.similarity_threshold
            embeddings = self._get_embeddings()

            # Embeddar pergunta atual
            query_embedding = np.array(embeddings.embed_query(question))
            
            # Buscar todas as perguntas em cache
            conn = sqlite3.connect(self.cache_db)
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT id, question_text, answer, sources, hit_count FROM response_cache "
                f"WHERE knowledge_mode = ? AND model_name = ? AND {self._NOT_EXPIRED}",
                (knowledge_mode, model_name),
            )
            rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                return None
            
            # Embeddings das perguntas em cache ficam memorizados: antes,
            # cada busca re-embeddava TODAS as perguntas salvas (O(N) chamadas
            # ao modelo por pergunta). Agora só as novas são calculadas.
            if not hasattr(self, '_question_embeddings'):
                self._question_embeddings = {}
            missing = [r[1] for r in rows if r[1] not in self._question_embeddings]
            if missing:
                for q, vec in zip(missing, embeddings.embed_documents(missing)):
                    self._question_embeddings[q] = np.array(vec)

            # Calcular similaridade com cada pergunta em cache
            best_score = 0
            best_row   = None

            for row in rows:
                cache_id, cached_q, answer, sources_json, hit_count = row
                cached_embedding = self._question_embeddings[cached_q]
                similarity = float(np.dot(query_embedding, cached_embedding))
                
                if similarity > best_score:
                    best_score = similarity
                    best_row   = row
            
            if best_score >= similarity_threshold and best_row:
                cache_id, cached_q, answer, sources_json, hit_count = best_row
                
                # Atualizar contador
                conn = sqlite3.connect(self.cache_db)
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE response_cache SET accessed_at = CURRENT_TIMESTAMP, hit_count = hit_count + 1 WHERE id = ?",
                    (cache_id,)
                )
                conn.commit()
                conn.close()
                
                sources = json.loads(sources_json) if sources_json else []
                logger.info(
                    f"✅ Cache Semântico HIT: similaridade={best_score:.3f} "
                    f"| '{cached_q[:50]}...' → '{question[:50]}...'"
                )
                
                return {
                    'answer':     answer,
                    'sources':    sources,
                    'from_cache': True,
                    'similarity': best_score,
                    'cached_question': cached_q,
                }
            
            logger.info(f"⏭️ Cache Semântico MISS: melhor score={best_score:.3f} < {similarity_threshold}")
            return None
        
        except Exception as e:
            logger.error(f"Erro no cache semântico: {e}")
            return None

# Teste
if __name__ == "__main__":
    cache = CacheManager()
    
    # Teste 1: Salvar resposta
    cache.set(
        "O que é RAG?",
        "RAG é uma técnica que combina busca e geração...",
        [{"source": "doc1.pdf"}]
    )
    print("✅ Resposta salva em cache")
    
    # Teste 2: Buscar resposta
    result = cache.get("O que é RAG?")
    if result:
        print(f"✅ Resposta encontrada em cache: {result['answer'][:50]}...")
    
    # Teste 3: Estatísticas
    stats = cache.get_statistics()
    print(f"✅ Cache stats: {stats}")