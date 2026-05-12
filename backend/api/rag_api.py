from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from sklearn.metrics.pairwise import cosine_similarity

router = APIRouter()

# Modèle pour les requêtes RAG
class RAGQuery(BaseModel):
    question: str
    disease_context: Optional[Dict] = None
    language: str = "ar"
    max_results: int = 5
    relevance_threshold: float = 0.3

# Système RAG avec corpus vectorisé
class OliveRAGSystem:
    def __init__(self):
        self.embedding_model = None
        self.index = None
        self.documents = []
        self.metadata = []
        self.model_name = "paraphrase-multilingual-MiniLM-L12-v2"  # Modèle multilingue
        
    def load_embedding_model(self):
        """Charger le modèle d'embeddings multilingue"""
        try:
            self.embedding_model = SentenceTransformer(self.model_name)
            print(f"Modèle d'embeddings {self.model_name} chargé")
        except Exception as e:
            print(f"Erreur chargement modèle embeddings: {e}")
            raise
    
    def build_index(self, corpus_path: str = "data/corpus/processed_chunks.json"):
        """Construire l'index vectoriel à partir du corpus"""
        if self.embedding_model is None:
            self.load_embedding_model()
        
        try:
            # Charger le corpus prétraité
            if os.path.exists(corpus_path):
                with open(corpus_path, 'r', encoding='utf-8') as f:
                    corpus_data = json.load(f)
                
                self.documents = [doc['text'] for doc in corpus_data]
                self.metadata = [doc['metadata'] for doc in corpus_data]
                
                # Générer les embeddings
                print("Génération des embeddings...")
                embeddings = self.embedding_model.encode(
                    self.documents, 
                    show_progress_bar=True,
                    convert_to_numpy=True
                )
                
                # Créer l'index FAISS
                dimension = embeddings.shape[1]
                self.index = faiss.IndexFlatIP(dimension)  # Inner Product
                faiss.normalize_L2(embeddings)  # Normaliser pour cosine similarity
                self.index.add(embeddings)
                
                print(f"Index construit avec {len(self.documents)} documents")
                
            else:
                print(f"Corpus non trouvé à {corpus_path}")
                # Créer des données de démonstration
                self._create_demo_corpus()
                
        except Exception as e:
            print(f"Erreur construction index: {e}")
            self._create_demo_corpus()
    
    def _create_demo_corpus(self):
        """Créer un corpus de démonstration"""
        demo_docs = [
            {
                "text": "L'œil de paon est une maladie fongique de l'olivier causée par Spilocaea oleaginea. Elle se manifeste par des taches circulaires sur les feuilles.",
                "metadata": {"source": "EPPO", "type": "disease", "disease": "Peacock spot"}
            },
            {
                "text": "L'anthracnose de l'olivier est causée par Colletotrichum spp. Elle provoque des chutes de fruits et des lesions sur les feuilles et branches.",
                "metadata": {"source": "EPPO", "type": "disease", "disease": "Anthracnose"}
            },
            {
                "text": "La taille de l'olivier s'effectue généralement en fin d'hiver ou début de printemps, après les dernières gelées.",
                "metadata": {"source": "FAO", "type": "practice", "topic": "pruning"}
            },
            {
                "text": "L'irrigation de l'olivier doit être modérée. Les besoins en eau varient selon le stade phénologique et les conditions climatiques.",
                "metadata": {"source": "CIHEAM", "type": "practice", "topic": "irrigation"}
            }
        ]
        
        self.documents = [doc['text'] for doc in demo_docs]
        self.metadata = [doc['metadata'] for doc in demo_docs]
        
        # Générer embeddings
        if self.embedding_model is None:
            self.load_embedding_model()
        
        embeddings = self.embedding_model.encode(self.documents, convert_to_numpy=True)
        
        # Créer index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        
        print("Corpus de démonstration créé")
    
    def search(self, query: str, max_results: int = 5, disease_context: Dict = None) -> List[Dict]:
        """Rechercher des documents pertinents"""
        if self.index is None:
            self.build_index()
        
        # Construire la requête enrichie
        enriched_query = query
        if disease_context and disease_context.get('disease'):
            enriched_query += " " + disease_context['disease']
        
        # Encoder la requête
        query_embedding = self.embedding_model.encode([enriched_query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        # Rechercher
        scores, indices = self.index.search(query_embedding, min(max_results, len(self.documents)))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if score > 0.1:  # Seuil minimal de pertinence
                results.append({
                    "text": self.documents[idx],
                    "metadata": self.metadata[idx],
                    "relevance_score": float(score)
                })
        
        return results
    
    def is_relevant(self, results: List[Dict], threshold: float = 0.3) -> bool:
        """Vérifier si les résultats sont suffisamment pertinents"""
        if not results:
            return False
        
        max_score = max(r['relevance_score'] for r in results)
        return max_score >= threshold

# Instance globale RAG
rag_system = OliveRAGSystem()

@router.post("/search")
async def search_corpus(query: RAGQuery):
    """Rechercher dans le corpus documentaire"""
    
    try:
        # Effectuer la recherche
        results = rag_system.search(
            query.question,
            max_results=query.max_results,
            disease_context=query.disease_context
        )
        
        # Vérifier la pertinence
        is_relevant = rag_system.is_relevant(results, query.relevance_threshold)
        
        if not is_relevant:
            return {
                "success": True,
                "results": [],
                "is_relevant": False,
                "message": "Information non trouvée dans le corpus. Consultez un conseiller agricole.",
                "max_relevance_score": max([r['relevance_score'] for r in results]) if results else 0.0
            }
        
        return {
            "success": True,
            "results": results,
            "is_relevant": True,
            "message": f"Trouvé {len(results)} documents pertinents",
            "max_relevance_score": max([r['relevance_score'] for r in results])
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur recherche RAG: {str(e)}")

@router.post("/answer")
async def generate_answer(query: RAGQuery):
    """Générer une réponse basée sur le corpus"""
    
    # D'abord rechercher
    search_results = await search_corpus(query)
    
    if not search_results["is_relevant"]:
        return {
            "success": True,
            "answer": "معذرة، لا توجد معلومات كافية في قاعدة بياناتي حول هذا الموضوع. يرجى استشارة مستشار زراعي متخصص.",
            "sources": [],
            "is_relevant": False,
            "language": "ar"
        }
    
    # Construire la réponse à partir des sources
    results = search_results["results"]
    
    # Pour l'instant, retourner le texte le plus pertinent
    # (Plus tard: intégrer un LLM pour reformuler)
    best_result = results[0]
    
    # Citation de la source
    source_citation = f"المصدر: {best_result['metadata'].get('source', 'Non spécifié')}"
    
    answer = {
        "success": True,
        "answer": best_result["text"],
        "sources": [source_citation],
        "is_relevant": True,
        "language": query.language,
        "confidence": best_result["relevance_score"]
    }
    
    return answer

@router.get("/status")
async def rag_status():
    """Vérifier le statut du système RAG"""
    return {
        "embedding_model_loaded": rag_system.embedding_model is not None,
        "index_built": rag_system.index is not None,
        "documents_count": len(rag_system.documents),
        "model_name": rag_system.model_name
    }

@router.post("/index/build")
async def build_rag_index(corpus_path: str = "data/corpus/processed_chunks.json"):
    """Construire l'index RAG"""
    try:
        rag_system.build_index(corpus_path)
        return {"success": True, "message": "Index RAG construit avec succès"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur construction index: {str(e)}")
