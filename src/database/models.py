# src/database/models.py
import sqlite3
from datetime import datetime
from pathlib import Path
import json
import logging

from src.auth.auth_manager import hash_password

logger = logging.getLogger(__name__)

# Admin criado automaticamente quando ainda não existe nenhum usuário.
# Usuário: ADMIN_USERNAME (padrão "admin"). Senha: ADMIN_PASSWORD, ou uma
# senha aleatória mostrada UMA vez no log do primeiro startup. Uma senha fixa
# no código (ex.: "admin123") ficaria pública no repositório.
import os
import secrets
DEFAULT_ADMIN_USER = os.getenv("ADMIN_USERNAME", "admin")

class RAGDatabase:
    """Gerenciar banco de dados SQLite do RAG"""
    
    def __init__(self, db_path=None):
        """
        Inicializar banco de dados
        
        Args:
            db_path: Caminho do arquivo SQLite
        """
        # RAG_DB_PATH permite apontar para outro arquivo (os testes usam isso
        # para nunca tocar no banco real, onde ficam usuários e senhas)
        db_path = db_path or os.getenv("RAG_DB_PATH", "data/rag_feedback.db")
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()
    
    def init_db(self):
        """Criar tabelas se não existirem"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Tabela de perguntas/respostas
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                model_used TEXT DEFAULT 'mistral'
            )
        """)

        # Migração: quem fez cada pergunta (multiusuário). Bancos antigos
        # ganham a coluna; interações anteriores ficam sem dono (NULL).
        columns = {row[1] for row in cursor.execute("PRAGMA table_info(interactions)")}
        if "username" not in columns:
            cursor.execute("ALTER TABLE interactions ADD COLUMN username TEXT")
        
        # Tabela de feedback (👍👎)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                interaction_id INTEGER NOT NULL,
                is_helpful BOOLEAN,
                comment TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (interaction_id) REFERENCES interactions(id)
            )
        """)
        
        # Tabela de estatísticas
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS statistics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                total_interactions INTEGER DEFAULT 0,
                helpful_count INTEGER DEFAULT 0,
                not_helpful_count INTEGER DEFAULT 0,
                average_response_time REAL DEFAULT 0.0,
                last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # ── Multi-usuário ───────────────────────────────────────────────────
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('admin', 'user')),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Categorias (= subpastas de data/documents/) que cada usuário comum
        # pode consultar. Admin não precisa de linhas aqui: tem acesso total.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_categories (
                user_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                PRIMARY KEY (user_id, category),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        conn.commit()
        conn.close()

        self._bootstrap_admin()

    # ── Usuários ──────────────────────────────────────────────────────────────

    def _bootstrap_admin(self):
        """Cria o primeiro admin automaticamente se ainda não existe ninguém."""
        if self.user_count() > 0:
            return
        password = os.getenv("ADMIN_PASSWORD")
        if password:
            self.create_user(DEFAULT_ADMIN_USER, password, role="admin")
            logger.warning(f"👤 Admin '{DEFAULT_ADMIN_USER}' criado com a senha de ADMIN_PASSWORD.")
            return
        password = secrets.token_urlsafe(9)
        self.create_user(DEFAULT_ADMIN_USER, password, role="admin")
        logger.warning(
            "\n" + "=" * 60 +
            f"\n👤 Admin criado: usuário '{DEFAULT_ADMIN_USER}' | senha '{password}'"
            "\n   Anote agora — ela não será mostrada de novo."
            "\n   Troque em Minha Conta após o primeiro login.\n" + "=" * 60
        )

    def user_count(self) -> int:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM users")
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def create_user(self, username: str, password: str, role: str = "user") -> int:
        """Cria um usuário novo. Levanta sqlite3.IntegrityError se já existir."""
        if role not in ("admin", "user"):
            raise ValueError("role deve ser 'admin' ou 'user'")
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (username.strip(), hash_password(password), role),
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_user_by_username(self, username: str) -> dict | None:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username.strip(),))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

    def list_users(self) -> list[dict]:
        """Lista usuários com suas categorias permitidas (admin não tem lista — acesso total)."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, role, created_at FROM users ORDER BY username")
        users = [dict(r) for r in cursor.fetchall()]
        for u in users:
            cursor.execute("SELECT category FROM user_categories WHERE user_id = ?", (u["id"],))
            u["categories"] = [r[0] for r in cursor.fetchall()]
        conn.close()
        return users

    def delete_user(self, username: str) -> bool:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE username = ?", (username.strip(),))
        row = cursor.fetchone()
        if not row:
            conn.close()
            return False
        user_id = row[0]
        cursor.execute("DELETE FROM user_categories WHERE user_id = ?", (user_id,))
        cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        conn.close()
        return True

    def update_password(self, username: str, new_password: str) -> bool:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (hash_password(new_password), username.strip()),
        )
        changed = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return changed

    def get_user_categories(self, username: str) -> list[str]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT category FROM user_categories "
            "WHERE user_id = (SELECT id FROM users WHERE username = ?)",
            (username.strip(),),
        )
        cats = [r[0] for r in cursor.fetchall()]
        conn.close()
        return cats

    def set_user_categories(self, username: str, categories: list[str]):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE username = ?", (username.strip(),))
        row = cursor.fetchone()
        if not row:
            conn.close()
            raise ValueError(f"Usuário '{username}' não encontrado.")
        user_id = row[0]
        cursor.execute("DELETE FROM user_categories WHERE user_id = ?", (user_id,))
        cursor.executemany(
            "INSERT INTO user_categories (user_id, category) VALUES (?, ?)",
            [(user_id, c.strip()) for c in categories if c.strip()],
        )
        conn.commit()
        conn.close()
    
    def save_interaction(self, question, answer, sources, model_used='mistral', username=None):
        """
        Salvar pergunta e resposta
        
        Returns:
            interaction_id
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        sources_json = json.dumps(sources) if sources else None
        
        cursor.execute("""
            INSERT INTO interactions (question, answer, sources, model_used, username)
            VALUES (?, ?, ?, ?, ?)
        """, (question, answer, sources_json, model_used, username))
        
        interaction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return interaction_id
    
    def save_feedback(self, interaction_id, is_helpful, comment=''):
        """
        Salvar feedback do usuário
        
        Args:
            interaction_id: ID da interação
            is_helpful: True (👍) ou False (👎)
            comment: Comentário opcional
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO feedback (interaction_id, is_helpful, comment)
            VALUES (?, ?, ?)
        """, (interaction_id, is_helpful, comment))
        
        conn.commit()
        conn.close()
    
    def interaction_exists(self, interaction_id) -> bool:
        """Indica se a interação existe (para validar feedback)."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM interactions WHERE id = ?", (interaction_id,))
            return cursor.fetchone() is not None
        finally:
            conn.close()

    def get_interaction_owner(self, interaction_id):
        """Usuário que fez a pergunta (None se não existir ou se for anterior ao multiusuário)."""
        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute(
                "SELECT username FROM interactions WHERE id = ?", (interaction_id,)
            ).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def get_statistics(self):
        """Retornar estatísticas gerais"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM interactions")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM feedback WHERE is_helpful = 1")
        helpful = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM feedback WHERE is_helpful = 0")
        not_helpful = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'total_interactions': total,
            'helpful_count': helpful,
            'not_helpful_count': not_helpful,
            'helpful_rate': (helpful / (helpful + not_helpful) * 100) if (helpful + not_helpful) > 0 else 0.0
        }
    
    def get_recent_interactions(self, limit=10):
        """Retornar últimas interações"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, question, answer, timestamp
            FROM interactions
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))
        
        results = cursor.fetchall()
        conn.close()
        
        return results

    def get_negative_feedback(self, limit=50) -> list[dict]:
        """
        Retorna feedbacks negativos com comentário.
        Usado pelo FeedbackLearner e pelo painel de análise no app.
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                f.id          AS feedback_id,
                f.comment,
                f.timestamp   AS feedback_ts,
                i.id          AS interaction_id,
                i.question,
                i.answer
            FROM feedback f
            JOIN interactions i ON i.id = f.interaction_id
            WHERE f.is_helpful = 0
              AND f.comment IS NOT NULL
              AND TRIM(f.comment) != ''
            ORDER BY f.timestamp DESC
            LIMIT ?
        """, (limit,))

        rows = [dict(r) for r in cursor.fetchall()]
        conn.close()
        return rows

    def get_all_feedback(self, limit=100) -> list[dict]:
        """Retorna todos os feedbacks (positivos e negativos) com dados da interação."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                f.id          AS feedback_id,
                f.is_helpful,
                f.comment,
                f.timestamp,
                i.question,
                i.answer
            FROM feedback f
            JOIN interactions i ON i.id = f.interaction_id
            ORDER BY f.timestamp DESC
            LIMIT ?
        """, (limit,))

        rows = [dict(r) for r in cursor.fetchall()]
        conn.close()
        return rows

    def get_unprocessed_feedback_count(self) -> int:
        """Retorna quantos feedbacks negativos ainda não foram processados pelo learner."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Tabela pode não existir ainda — criar silenciosamente
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback_processed (
                feedback_id INTEGER PRIMARY KEY,
                processed_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            SELECT COUNT(*) FROM feedback f
            LEFT JOIN feedback_processed fp ON fp.feedback_id = f.id
            WHERE f.is_helpful = 0
              AND f.comment IS NOT NULL
              AND TRIM(f.comment) != ''
              AND fp.feedback_id IS NULL
        """)
        count = cursor.fetchone()[0]
        conn.commit()
        conn.close()
        return count


# Teste
if __name__ == "__main__":
    db = RAGDatabase()
    print("✅ Banco de dados criado com sucesso")