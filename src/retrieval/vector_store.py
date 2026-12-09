# src/retrieval/vector_store.py
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PDFPlumberLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class VectorStore:
    """Gerenciar FAISS vector store"""
    
    def __init__(self, embeddings, index_path='data/embeddings/faiss_index'):
        """
        Inicializar vector store
        
        Args:
            embeddings: Objeto de embeddings
            index_path: Caminho para salvar índice FAISS
        """
        self.embeddings = embeddings
        self.index_path = index_path
        self.vector_store = None
    
    def load_documents(self, document_paths, chunk_size=500, chunk_overlap=50):
        """
        Carregar documentos de vários formatos com chunking inteligente.
        Prioriza divisão por parágrafos e seções naturais.
        """
        documents = []

        for path in document_paths:
            logger.info(f"Carregando: {path}")

            try:
                if path.endswith('.pdf'):
                    loader = PDFPlumberLoader(path)
                    documents.extend(loader.load())

                elif path.endswith('.txt') or path.endswith('.md'):
                    loader = TextLoader(path, encoding='utf-8')
                    documents.extend(loader.load())

                elif path.endswith('.docx'):
                    # Upload e Google Drive aceitam .docx, mas antes ele era
                    # ignorado aqui ("Formato não suportado") e nunca indexado.
                    documents.extend(self._load_docx(path))

                else:
                    logger.warning(f"Formato não suportado: {path}")
                    continue

                logger.info(f"✅ {path} carregado ({len(documents)} docs)")

            except Exception as e:
                logger.error(f"Erro ao carregar {path}: {e}")
                continue

        if not documents:
            logger.warning("Nenhum documento foi carregado")
            return []

        logger.info(f"Dividindo {len(documents)} documentos em chunks inteligentes...")

        # ── Estratégia de chunking em camadas ──────────────────────────────────
        # Tenta preservar estrutura natural do texto:
        # 1. Divide por seções (##, ---) 
        # 2. Depois por parágrafos (\n\n)
        # 3. Depois por frases (. ! ?)
        # 4. Só usa tamanho fixo como último recurso
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n\n",   # Seções grandes
                "\n\n",     # Parágrafos
                "\n",       # Quebras de linha
                ". ",       # Fim de frase
                "! ",       # Fim de exclamação
                "? ",       # Fim de pergunta
                "; ",       # Ponto e vírgula
                ", ",       # Vírgula
                " ",        # Palavra
                "",         # Caractere (último recurso)
            ],
            keep_separator=True,  # Mantém separadores para contexto
        )

        chunked_docs = splitter.split_documents(documents)

        # Filtrar chunks muito pequenos (menos de 50 chars — ruído)
        chunked_docs = [
            doc for doc in chunked_docs
            if len(doc.page_content.strip()) >= 50
        ]

        logger.info(f"✅ {len(chunked_docs)} chunks criados (inteligente)")

        # Log de exemplo para verificar qualidade
        if chunked_docs:
            sample = chunked_docs[0].page_content[:150]
            logger.info(f"  Exemplo de chunk: '{sample}...'")

        return chunked_docs
    
    @staticmethod
    def _load_docx(path):
        """Extrai parágrafos e tabelas de um .docx (python-docx, já no requirements)."""
        from docx import Document as DocxDocument
        from langchain_core.documents import Document

        docx = DocxDocument(path)
        parts = [p.text for p in docx.paragraphs if p.text.strip()]
        for table in docx.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return [Document(page_content="\n\n".join(parts), metadata={"source": path})]

    def build_index(self, documents, save=True):
        """
        Construir índice FAISS
        
        Args:
            documents: Lista de documentos
            save: Se deve salvar índice
        """
        logger.info("Construindo índice FAISS...")
        
        try:
            self.vector_store = FAISS.from_documents(
                documents,
                self.embeddings
            )
            logger.info("✅ Índice FAISS construído")
            
            if save:
                self.save_index()
            
            return self.vector_store
        
        except Exception as e:
            logger.error(f"Erro ao construir índice: {e}")
            raise
    
    def save_index(self):
        """Salvar índice FAISS em disco"""
        if not self.vector_store:
            raise ValueError("Índice não construído ainda")
        
        # Criar diretório se não existir
        Path(self.index_path).mkdir(parents=True, exist_ok=True)
        
        self.vector_store.save_local(self.index_path)
        logger.info(f"✅ Índice salvo em: {self.index_path}")
    
    def index_exists(self) -> bool:
        """Indica se há um índice FAISS salvo em disco."""
        return (Path(self.index_path) / 'index.faiss').exists()

    def load_index(self):
        """Carregar índice FAISS salvo"""
        if not self.index_exists():
            raise FileNotFoundError(f"Índice FAISS não encontrado em: {self.index_path}")
        try:
            # O docstore é salvo em pickle; o LangChain exige opt-in explícito
            # para carregá-lo. É seguro aqui porque o arquivo foi gerado por
            # este próprio sistema (save_index) — nunca aponte index_path para
            # um índice baixado de terceiros.
            self.vector_store = FAISS.load_local(
                self.index_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info(f"✅ Índice carregado de: {self.index_path}")
            return self.vector_store
        
        except Exception as e:
            logger.error(f"Erro ao carregar índice: {e}")
            raise
    
    def search(self, query, k=3):
        """
        Buscar documentos relevantes
        
        Args:
            query: Texto da busca
            k: Número de resultados
        
        Returns:
            Lista de (document, score)
        """
        if not self.vector_store:
            raise ValueError("Vector store não inicializado")
        
        results = self.vector_store.similarity_search_with_score(query, k=k)
        return results
    
    def get_retriever(self, k=3):
        """Retornar retriever para LangChain"""
        if not self.vector_store:
            raise ValueError("Vector store não inicializado")
        
        return self.vector_store.as_retriever(
            search_kwargs={"k": k}
        )

# Teste
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from src.embeddings.embedding_manager import EmbeddingManager
    
    em = EmbeddingManager()
    vs = VectorStore(em.get_embeddings())
    
    print("✅ VectorStore pronto para usar")