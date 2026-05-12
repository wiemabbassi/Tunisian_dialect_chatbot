"""
API RAG SÉCURISÉ - Garde-fou anti-hallucination
Réponds UNIQUEMENT à partir du corpus, refuse si pertinence faible
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import json
import logging
from pathlib import Path
import numpy as np
from typing import List, Dict, Any, Optional
import re
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import time

router = APIRouter()

# Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SafeRAGSystem:
    """Système RAG avec garde-fou anti-hallucination"""
    
    def __init__(self):
        self.corpus_dir = Path("data/corpus")
        self.chunks_file = self.corpus_dir / "chunks" / "all_chunks.json"
        self.metadata_file = self.corpus_dir / "metadata" / "corpus_metadata.json"
        self.db_dir = Path("data/vector_db")
        
        # Seuils de sécurité
        self.RELEVANCE_THRESHOLD = 0.3  # Seuil minimum de pertinence
        self.MIN_CHUNKS_REQUIRED = 1    # Minimum de chunks requis
        self.MAX_ANSWER_LENGTH = 500    # Longueur maximale de réponse
        
        # Modèle d'embeddings multilingue
        self.embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        # Base de données vectorielle
        self.client = chromadb.PersistentClient(path=str(self.db_dir))
        self.collection = None
        
        # Messages de refus
        self.REFUSAL_MESSAGES = {
            "ar": "عذراً، لا توجد معلومات كافية في قاعدتنا للإجابة على سؤالك. يرجى الاتصال بمستشار زراعي مختص للحصول على مساعدة متخصصة.",
            "fr": "Désolé, je n'ai pas suffisamment d'informations dans ma base pour répondre à votre question. Veuillez contacter un conseiller agricole pour une aide spécialisée.",
            "en": "Sorry, I don't have enough information in my database to answer your question. Please contact an agricultural advisor for specialized assistance."
        }
        
        # Initialisation
        self.load_corpus()
        self.setup_vector_db()
    
    def load_corpus(self):
        """Charger le corpus depuis les fichiers"""
        try:
            if self.chunks_file.exists():
                with open(self.chunks_file, 'r', encoding='utf-8') as f:
                    self.chunks = json.load(f)
                logger.info(f"📚 {len(self.chunks)} chunks chargés")
            else:
                self.chunks = []
                logger.warning("⚠️ Aucun chunk trouvé")
            
            if self.metadata_file.exists():
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
                logger.info(f"📋 Métadonnées chargées: {self.metadata.get('total_sources', 0)} sources")
            else:
                self.metadata = {}
        
        except Exception as e:
            logger.error(f"❌ Erreur chargement corpus: {e}")
            self.chunks = []
            self.metadata = {}
    
    def setup_vector_db(self):
        """Configurer la base de données vectorielle"""
        try:
            # Créer ou récupérer la collection
            try:
                self.collection = self.client.get_collection("olive_corpus")
                logger.info("🔍 Collection existante récupérée")
            except:
                self.collection = self.client.create_collection(
                    name="olive_corpus",
                    metadata={"description": "Corpus oléicole officiel"}
                )
                logger.info("🆕 Nouvelle collection créée")
            
            # Vérifier si la collection a des documents
            count = self.collection.count()
            if count == 0 and self.chunks:
                self.index_corpus()
            else:
                logger.info(f"📊 Collection contient déjà {count} documents")
        
        except Exception as e:
            logger.error(f"❌ Erreur setup vector DB: {e}")
            self.collection = None
    
    def index_corpus(self):
        """Indexer le corpus dans la base vectorielle"""
        try:
            logger.info("🔄 Indexation du corpus...")
            
            # Préparer les documents
            documents = []
            metadatas = []
            ids = []
            
            for i, chunk in enumerate(self.chunks):
                documents.append(chunk["text"])
                metadatas.append({
                    "source": chunk["source"],
                    "title": chunk.get("metadata", {}).get("title", ""),
                    "url": chunk.get("metadata", {}).get("url", ""),
                    "chunk_id": chunk["chunk_id"],
                    "word_count": chunk.get("word_count", 0)
                })
                ids.append(chunk["chunk_id"])
            
            # Créer les embeddings
            logger.info("🧠 Création des embeddings...")
            embeddings = self.embedding_model.encode(documents)
            
            # Ajouter à la collection
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids,
                embeddings=embeddings.tolist()
            )
            
            logger.info(f"✅ {len(documents)} chunks indexés")
        
        except Exception as e:
            logger.error(f"❌ Erreur indexation: {e}")
    
    def search_corpus(self, query: str, n_results: int = 5, disease_context: Optional[Dict] = None) -> List[Dict]:
        """Rechercher dans le corpus avec contexte de maladie"""
        try:
            # Construire la requête enrichie
            enriched_query = query
            if disease_context:
                disease_name = disease_context.get("disease", "")
                confidence = disease_context.get("confidence", 0)
                if disease_name and confidence > 0.5:
                    enriched_query = f"{query} {disease_name} disease symptoms treatment"
            
            # Créer l'embedding de la requête
            query_embedding = self.embedding_model.encode([enriched_query])
            
            # Rechercher dans la collection
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            
            # Formatter les résultats
            formatted_results = []
            for i in range(len(results["documents"][0])):
                distance = results["distances"][0][i]
                similarity = 1 - distance  # Convertir distance en similarité
                
                result = {
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "similarity": similarity,
                    "distance": distance
                }
                formatted_results.append(result)
            
            logger.info(f"🔍 {len(formatted_results)} résultats trouvés")
            return formatted_results
        
        except Exception as e:
            logger.error(f"❌ Erreur recherche: {e}")
            return []
    
    def check_relevance(self, results: List[Dict]) -> bool:
        """Vérifier la pertinence des résultats"""
        if not results:
            return False
        
        # Vérifier le nombre minimum de chunks
        if len(results) < self.MIN_CHUNKS_REQUIRED:
            return False
        
        # Vérifier le seuil de pertinence
        top_similarity = results[0]["similarity"]
        if top_similarity < self.RELEVANCE_THRESHOLD:
            logger.warning(f"⚠️ Pertinence faible: {top_similarity:.3f} < {self.RELEVANCE_THRESHOLD}")
            return False
        
        return True
    
    def generate_answer(self, query: str, results: List[Dict], language: str = "ar") -> str:
        """Générer une réponse basée STRICTEMENT sur les chunks trouvés"""
        try:
            # Extraire le texte pertinent
            relevant_text = "\n\n".join([result["text"] for result in results[:3]])
            
            # Limiter la longueur
            if len(relevant_text) > 2000:
                relevant_text = relevant_text[:2000] + "..."
            
            # Réponse basée uniquement sur les chunks trouvés
            if language == "ar":
                answer = f"بناءً على المعلومات المتوفرة في قاعدتنا:\n\n{relevant_text}\n\nهذه الإجابة مبنية على المصادر الرسمية المتوفرة لدينا."
            elif language == "fr":
                answer = f"Basé sur les informations disponibles dans notre base:\n\n{relevant_text}\n\nCette réponse est basée sur les sources officielles disponibles."
            else:
                answer = f"Based on available information in our database:\n\n{relevant_text}\n\nThis answer is based on official sources available to us."
            
            # Limiter la longueur de la réponse
            if len(answer) > self.MAX_ANSWER_LENGTH:
                answer = answer[:self.MAX_ANSWER_LENGTH] + "..."
            
            return answer
        
        except Exception as e:
            logger.error(f"❌ Erreur génération réponse: {e}")
            return self.REFUSAL_MESSAGES.get(language, self.REFUSAL_MESSAGES["en"])
    
    def get_refusal_message(self, language: str = "ar") -> str:
        """Obtenir le message de refus approprié"""
        return self.REFUSAL_MESSAGES.get(language, self.REFUSAL_MESSAGES["en"])
    
    def process_query(self, query: str, disease_context: Optional[Dict] = None, 
                     language: str = "ar", max_results: int = 5) -> Dict[str, Any]:
        """Traiter une requête avec garde-fou"""
        try:
            # Nettoyer la requête
            query = query.strip()
            if not query:
                return {
                    "success": False,
                    "answer": self.get_refusal_message(language),
                    "sources": [],
                    "relevance_score": 0.0,
                    "refusal_reason": "empty_query",
                    "language": language
                }
            
            # Rechercher dans le corpus
            results = self.search_corpus(query, max_results, disease_context)
            
            # Vérifier la pertinence
            if not self.check_relevance(results):
                return {
                    "success": False,
                    "answer": self.get_refusal_message(language),
                    "sources": [],
                    "relevance_score": results[0]["similarity"] if results else 0.0,
                    "refusal_reason": "low_relevance",
                    "threshold": self.RELEVANCE_THRESHOLD,
                    "language": language
                }
            
            # Générer la réponse
            answer = self.generate_answer(query, results, language)
            
            # Extraire les sources
            sources = []
            for result in results[:3]:
                source_info = result["metadata"]
                if source_info.get("title"):
                    sources.append(source_info["title"])
            
            return {
                "success": True,
                "answer": answer,
                "sources": sources,
                "relevance_score": results[0]["similarity"],
                "chunks_used": len(results),
                "language": language
            }
        
        except Exception as e:
            logger.error(f"❌ Erreur traitement requête: {e}")
            return {
                "success": False,
                "answer": self.get_refusal_message(language),
                "sources": [],
                "relevance_score": 0.0,
                "refusal_reason": "processing_error",
                "language": language
            }

# Initialiser le système RAG
safe_rag = SafeRAGSystem()

# Modèles Pydantic
class QueryRequest(BaseModel):
    question: str
    disease_context: Optional[Dict[str, Any]] = None
    language: str = "ar"
    max_results: int = 5
    relevance_threshold: Optional[float] = None

class QueryResponse(BaseModel):
    success: bool
    answer: str
    sources: List[str]
    relevance_score: float
    chunks_used: Optional[int] = None
    language: str
    refusal_reason: Optional[str] = None
    threshold: Optional[float] = None

@router.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """Endpoint principal RAG avec garde-fou"""
    try:
        # Appliquer le seuil personnalisé si fourni
        if request.relevance_threshold is not None:
            safe_rag.RELEVANCE_THRESHOLD = request.relevance_threshold
        
        # Traiter la requête
        result = safe_rag.process_query(
            query=request.question,
            disease_context=request.disease_context,
            language=request.language,
            max_results=request.max_results
        )
        
        return QueryResponse(**result)
    
    except Exception as e:
        logger.error(f"❌ Erreur endpoint /query: {e}")
        raise HTTPException(status_code=500, detail="Erreur interne du serveur")

@router.get("/stats")
async def get_corpus_stats():
    """Statistiques du corpus"""
    try:
        stats = {
            "total_chunks": len(safe_rag.chunks),
            "total_sources": len(set(chunk["source"] for chunk in safe_rag.chunks)),
            "vector_db_size": safe_rag.collection.count() if safe_rag.collection else 0,
            "relevance_threshold": safe_rag.RELEVANCE_THRESHOLD,
            "embedding_model": str(safe_rag.embedding_model),
            "corpus_loaded": len(safe_rag.chunks) > 0,
            "vector_db_ready": safe_rag.collection is not None
        }
        
        if safe_rag.metadata:
            stats.update({
                "corpus_created_at": safe_rag.metadata.get("created_at"),
                "total_tokens": safe_rag.metadata.get("total_tokens", 0)
            })
        
        return stats
    
    except Exception as e:
        logger.error(f"❌ Erreur stats: {e}")
        raise HTTPException(status_code=500, detail="Erreur récupération statistiques")

@router.get("/health")
async def health_check():
    """Vérifier la santé du système RAG"""
    try:
        health = {
            "status": "healthy" if len(safe_rag.chunks) > 0 and safe_rag.collection else "unhealthy",
            "corpus_loaded": len(safe_rag.chunks) > 0,
            "vector_db_ready": safe_rag.collection is not None,
            "chunks_count": len(safe_rag.chunks),
            "collection_count": safe_rag.collection.count() if safe_rag.collection else 0
        }
        
        return health
    
    except Exception as e:
        logger.error(f"❌ Erreur health check: {e}")
        return {
            "status": "error",
            "error": str(e)
        }
