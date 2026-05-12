"""
API RAG SIMPLIFIÉ - Sans base vectorielle pour test rapide
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

router = APIRouter()

# Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleRAGSystem:
    """Système RAG simplifié sans vectorisation"""
    
    def __init__(self):
        self.corpus_dir = Path("data/corpus")
        self.chunks_file = self.corpus_dir / "chunks" / "all_chunks.json"
        
        # Messages de refus
        self.REFUSAL_MESSAGES = {
            "ar": "عذراً، لا توجد معلومات كافية في قاعدتنا للإجابة على سؤالك. يرجى الاتصال بمستشار زراعي مختص للحصول على مساعدة متخصصة.",
            "fr": "Désolé, je n'ai pas suffisamment d'informations dans ma base pour répondre à votre question. Veuillez contacter un conseiller agricole pour une aide spécialisée.",
            "en": "Sorry, I don't have enough information in my database to answer your question. Please contact an agricultural advisor for specialized assistance."
        }
        
        # Charger le corpus
        self.load_corpus()
    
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
        except Exception as e:
            logger.error(f"❌ Erreur chargement corpus: {e}")
            self.chunks = []
    
    def search_corpus(self, query: str, n_results: int = 5, disease_context: Optional[Dict] = None) -> List[Dict]:
        """Recherche simple par mots-clés améliorée"""
        try:
            # Mots-clés de la requête et synonymes
            query_words = query.lower().split()
            
            # Ajouter des mots-clés pertinents pour l'oléiculture (arabe + français + anglais)
            olive_keywords = [
                # Arabe
                'زيتون', 'مرض', 'شجرة', 'ورقة', 'علاج', 'صحة', 'أمراض', 'أعراض', 'فطري', 'بكتيري',
                # Français
                'olive', 'olivier', 'maladie', 'traitement', 'symptôme', 'fongique', 'feuille', 'arbre',
                'tache', 'pourriture', 'flétrissement', 'prévention', 'lutte', 'fongicide',
                # Anglais
                'disease', 'olive', 'tree', 'leaf', 'treatment', 'symptom', 'fungal', 'spot', 'wilt'
            ]
            all_keywords = query_words + olive_keywords
            
            # Rechercher dans les chunks
            scored_chunks = []
            for chunk in self.chunks:
                text = chunk.get("text", "").lower()
                score = 0
                
                # Calculer un score amélioré
                for word in all_keywords:
                    if word in text:
                        score += 1
                
                # Bonus si mots de la requête trouvés
                for word in query_words:
                    if word in text:
                        score += 2
                
                # Si score > 0, ajouter aux résultats
                if score > 0:
                    scored_chunks.append({
                        "text": chunk.get("text", ""),
                        "metadata": chunk.get("metadata", {}),
                        "similarity": min(score / (len(all_keywords) + len(query_words)), 1.0),
                        "score": score
                    })
            
            # Si aucun résultat, retourner tous les chunks avec faible score
            if not scored_chunks and self.chunks:
                for chunk in self.chunks[:3]:
                    scored_chunks.append({
                        "text": chunk.get("text", ""),
                        "metadata": chunk.get("metadata", {}),
                        "similarity": 0.2,  # Score faible mais positif
                        "score": 1
                    })
            
            # Trier par score
            scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)
            
            logger.info(f"🔍 {len(scored_chunks)} résultats trouvés")
            return scored_chunks[:n_results]
        
        except Exception as e:
            logger.error(f"❌ Erreur recherche: {e}")
            return []
    
    def check_relevance(self, results: List[Dict]) -> bool:
        """Vérifier la pertinence des résultats"""
        if not results:
            return False
        
        # Seuil de pertinence plus bas pour la recherche simple
        top_similarity = results[0]["similarity"]
        return top_similarity > 0.1
    
    def generate_answer(self, query: str, results: List[Dict], language: str = "ar") -> str:
        """Générer une réponse basée sur les chunks trouvés"""
        try:
            # Extraire le texte pertinent
            relevant_text = "\n\n".join([result["text"] for result in results[:2]])
            
            # Limiter la longueur
            if len(relevant_text) > 1000:
                relevant_text = relevant_text[:1000] + "..."
            
            # Réponse basée sur les chunks
            if language == "ar":
                answer = f"بناءً على المعلومات المتوفرة في قاعدتنا:\n\n{relevant_text}\n\nهذه الإجابة مبنية على المصادر الرسمية المتوفرة لدينا."
            elif language == "fr":
                answer = f"Basé sur les informations disponibles dans notre base:\n\n{relevant_text}\n\nCette réponse est basée sur les sources officielles disponibles."
            else:
                answer = f"Based on available information in our database:\n\n{relevant_text}\n\nThis answer is based on official sources available to us."
            
            return answer
        
        except Exception as e:
            logger.error(f"❌ Erreur génération réponse: {e}")
            return self.REFUSAL_MESSAGES.get(language, self.REFUSAL_MESSAGES["en"])
    
    def get_refusal_message(self, language: str = "ar") -> str:
        """Obtenir le message de refus approprié"""
        return self.REFUSAL_MESSAGES.get(language, self.REFUSAL_MESSAGES["en"])
    
    def process_query(self, query: str, disease_context: Optional[Dict] = None, 
                     language: str = "ar", max_results: int = 5) -> Dict[str, Any]:
        """Traiter une requête"""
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
                    "threshold": 0.1,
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

# Initialiser le système RAG simplifié
simple_rag = SimpleRAGSystem()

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
    """Endpoint RAG simplifié"""
    try:
        # Traiter la requête
        result = simple_rag.process_query(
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
            "total_chunks": len(simple_rag.chunks),
            "total_sources": len(set(chunk["source"] for chunk in simple_rag.chunks)),
            "relevance_threshold": 0.1,
            "embedding_model": "Simple keyword search",
            "corpus_loaded": len(simple_rag.chunks) > 0,
            "vector_db_ready": False
        }
        
        return stats
    
    except Exception as e:
        logger.error(f"❌ Erreur stats: {e}")
        raise HTTPException(status_code=500, detail="Erreur récupération statistiques")

@router.get("/health")
async def health_check():
    """Vérifier la santé du système RAG"""
    try:
        health = {
            "status": "healthy" if len(simple_rag.chunks) > 0 else "unhealthy",
            "corpus_loaded": len(simple_rag.chunks) > 0,
            "vector_db_ready": False,
            "chunks_count": len(simple_rag.chunks),
            "search_type": "keyword_based"
        }
        
        return health
    
    except Exception as e:
        logger.error(f"❌ Erreur health check: {e}")
        return {
            "status": "error",
            "error": str(e)
        }
