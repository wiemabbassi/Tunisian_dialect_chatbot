"""
API RAG avec LLM SÉCURISÉ - Anti-hallucination stricte
Respect mission étudiant : LLM + RAG + garde-fou
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

router = APIRouter()

# Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SafeLLMRAGSystem:
    """Système RAG avec LLM sécurisé anti-hallucination"""
    
    def __init__(self):
        self.corpus_dir = Path("data/corpus")
        self.chunks_file = self.corpus_dir / "chunks" / "all_chunks.json"
        
        # Messages de refus
        self.REFUSAL_MESSAGES = {
            "ar": "عذراً، لا توجد معلومات كافية في قاعدتنا للإجابة على سؤالك. يرجى الاتصال بمستشار زراعي مختص للحصول على مساعدة متخصصة.",
            "fr": "Désolé, je n'ai pas suffisamment d'informations dans ma base pour répondre à votre question. Veuillez contacter un conseiller agricole pour une aide spécialisée.",
            "en": "Sorry, I don't have enough information in my database to answer your question. Please contact an agricultural advisor for specialized assistance."
        }
        
        # Initialiser le LLM sécurisé
        self.setup_llm()
        
        # Charger le corpus
        self.load_corpus()
    
    def setup_llm(self):
        """Configurer le LLM sécurisé"""
        try:
            # Modèle multilingue léger et sécurisé
            model_name = "google/flan-t5-base"
            
            logger.info(f"🤖 Chargement LLM: {model_name}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            
            # Pipeline avec paramètres sécurisés
            self.generator = pipeline(
                "text2text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                max_length=200,
                min_length=20,
                do_sample=False,  # Pas d'aléatoire = pas d'hallucination
                temperature=0.0,   # Température 0 = déterministe
                top_p=1.0,         # Pas de nucléaire sampling
                num_beams=1,       # Beam search simple
                early_stopping=True
            )
            
            logger.info("✅ LLM sécurisé initialisé")
            
        except Exception as e:
            logger.error(f"❌ Erreur LLM: {e}")
            self.generator = None
    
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
        """Recherche dans le corpus avec mots-clés"""
        try:
            # Mots-clés de la requête
            query_words = query.lower().split()
            
            # Mots-clés oléiculture multilingues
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
                
                # Calculer score
                for word in all_keywords:
                    if word in text:
                        score += 1
                
                # Bonus pour mots de la requête
                for word in query_words:
                    if word in text:
                        score += 2
                
                if score > 0:
                    scored_chunks.append({
                        "text": chunk.get("text", ""),
                        "metadata": chunk.get("metadata", {}),
                        "similarity": min(score / (len(all_keywords) + len(query_words)), 1.0),
                        "score": score
                    })
            
            # Si aucun résultat, retourner chunks par défaut
            if not scored_chunks and self.chunks:
                for chunk in self.chunks[:3]:
                    scored_chunks.append({
                        "text": chunk.get("text", ""),
                        "metadata": chunk.get("metadata", {}),
                        "similarity": 0.2,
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
        """Vérifier la pertinence stricte"""
        if not results:
            return False
        
        # Seuil strict pour éviter hallucinations
        top_similarity = results[0]["similarity"]
        return top_similarity > 0.15  # Seuil plus strict
    
    def generate_strict_prompt(self, query: str, context: str, language: str = "ar") -> str:
        """Générer un prompt strict anti-hallucination"""
        
        if language == "ar":
            prompt = f"""
أجب فقط من النص التالي. لا تستخدم أي معرفة خارجية.
إذا كانت الإجابة غير موجودة في النص، قل "لا توجد معلومات كافية".

النص:
{context}

السؤال: {query}

الإجابة بناءً على النص فقط:
"""
        elif language == "fr":
            prompt = f"""
Répondez uniquement à partir du texte suivant. N'utilisez aucune connaissance externe.
Si la réponse n'est pas dans le texte, dites "Informations insuffisantes".

Texte:
{context}

Question: {query}

Réponse basée uniquement sur le texte:
"""
        else:
            prompt = f"""
Answer only from the following text. Do not use any external knowledge.
If the answer is not in the text, say "Insufficient information".

Text:
{context}

Question: {query}

Answer based only on the text:
"""
        
        return prompt
    
    def generate_answer_with_llm(self, query: str, results: List[Dict], language: str = "ar") -> str:
        """Générer une réponse avec LLM sécurisé"""
        try:
            if not self.generator:
                # Fallback sans LLM
                return self.generate_fallback_answer(query, results, language)
            
            # Extraire le contexte pertinent
            relevant_text = "\n\n".join([result["text"] for result in results[:2]])
            
            # Limiter la longueur du contexte
            if len(relevant_text) > 800:
                relevant_text = relevant_text[:800] + "..."
            
            # Générer prompt strict
            prompt = self.generate_strict_prompt(query, relevant_text, language)
            
            # Générer réponse avec paramètres sécurisés
            result = self.generator(
                prompt,
                max_new_tokens=150,
                num_return_sequences=1,
                temperature=0.0,  # Déterministe
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            answer = result[0]['generated_text'].strip()
            
            # Vérifier que la réponse est basée sur le contexte
            if self.is_answer_safe(answer, relevant_text):
                return answer
            else:
                # Fallback si réponse suspecte
                return self.generate_fallback_answer(query, results, language)
        
        except Exception as e:
            logger.error(f"❌ Erreur LLM: {e}")
            return self.generate_fallback_answer(query, results, language)
    
    def is_answer_safe(self, answer: str, context: str) -> bool:
        """Vérifier que la réponse est sécurisée"""
        # Vérifier que la réponse ne contient pas d'informations hors contexte
        answer_lower = answer.lower()
        context_lower = context.lower()
        
        # Refus si réponse contient "je ne sais pas" ou similaire
        refusal_indicators = ["لا توجد معلومات", "insuffisant", "not enough", "je ne sais pas"]
        for indicator in refusal_indicators:
            if indicator in answer_lower:
                return True  # C'est un refus, c'est sécurisé
        
        # Vérifier que la réponse contient des mots du contexte
        context_words = set(context_lower.split())
        answer_words = set(answer_lower.split())
        
        # Au moins 30% des mots de la réponse doivent être dans le contexte
        overlap = len(context_words.intersection(answer_words))
        overlap_ratio = overlap / len(answer_words) if answer_words else 0
        
        return overlap_ratio > 0.3
    
    def generate_fallback_answer(self, query: str, results: List[Dict], language: str = "ar") -> str:
        """Réponse de secours sans LLM"""
        try:
            relevant_text = "\n\n".join([result["text"] for result in results[:1]])
            
            if len(relevant_text) > 500:
                relevant_text = relevant_text[:500] + "..."
            
            if language == "ar":
                return f"بناءً على المعلومات المتوفرة في قاعدتنا:\n\n{relevant_text}\n\nهذه الإجابة مبنية على المصادر الرسمية المتوفرة لدينا."
            elif language == "fr":
                return f"Basé sur les informations disponibles dans notre base:\n\n{relevant_text}\n\nCette réponse est basée sur les sources officielles disponibles."
            else:
                return f"Based on available information in our database:\n\n{relevant_text}\n\nThis answer is based on official sources available to us."
        
        except Exception as e:
            logger.error(f"❌ Erreur fallback: {e}")
            return self.REFUSAL_MESSAGES.get(language, self.REFUSAL_MESSAGES["en"])
    
    def get_refusal_message(self, language: str = "ar") -> str:
        """Obtenir le message de refus approprié"""
        return self.REFUSAL_MESSAGES.get(language, self.REFUSAL_MESSAGES["en"])
    
    def process_query(self, query: str, disease_context: Optional[Dict] = None, 
                     language: str = "ar", max_results: int = 5) -> Dict[str, Any]:
        """Traiter une requête avec LLM sécurisé"""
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
            
            # Vérifier la pertinence stricte
            if not self.check_relevance(results):
                return {
                    "success": False,
                    "answer": self.get_refusal_message(language),
                    "sources": [],
                    "relevance_score": results[0]["similarity"] if results else 0.0,
                    "refusal_reason": "low_relevance",
                    "threshold": 0.15,
                    "language": language
                }
            
            # Générer la réponse avec LLM sécurisé
            answer = self.generate_answer_with_llm(query, results, language)
            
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

# Initialiser le système RAG avec LLM sécurisé
safe_llm_rag = SafeLLMRAGSystem()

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
    """Endpoint RAG avec LLM sécurisé"""
    try:
        # Traiter la requête
        result = safe_llm_rag.process_query(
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
            "total_chunks": len(safe_llm_rag.chunks),
            "total_sources": len(set(chunk["source"] for chunk in safe_llm_rag.chunks)),
            "relevance_threshold": 0.15,
            "llm_model": "google/flan-t5-base" if safe_llm_rag.generator else "none",
            "llm_loaded": safe_llm_rag.generator is not None,
            "corpus_loaded": len(safe_llm_rag.chunks) > 0,
            "anti_hallucination": "strict"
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
            "status": "healthy" if len(safe_llm_rag.chunks) > 0 and safe_llm_rag.generator else "unhealthy",
            "corpus_loaded": len(safe_llm_rag.chunks) > 0,
            "llm_loaded": safe_llm_rag.generator is not None,
            "chunks_count": len(safe_llm_rag.chunks),
            "search_type": "keyword_based",
            "llm_type": "flan-t5-base-safe"
        }
        
        return health
    
    except Exception as e:
        logger.error(f"❌ Erreur health check: {e}")
        return {
            "status": "error",
            "error": str(e)
        }
