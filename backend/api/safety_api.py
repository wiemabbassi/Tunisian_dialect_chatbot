from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import re

router = APIRouter()

# Modèle pour la validation de sécurité
class SafetyCheck(BaseModel):
    question: str
    answer: str
    confidence: float
    sources: List[str]
    language: str = "ar"

class SafetySystem:
    def __init__(self):
        # Mots-clés dangereux à surveiller
        self.dangerous_keywords = {
            "pesticide": ["pesticide", "insecticide", "fongicide", "herbicide"],
            "dosage": ["dosage", "dose", "quantité", "ml", "l", "g", "kg"],
            "medical": ["médicament", "traitement", "soin", "guérir"],
            "chemical": ["chimique", "produit", "substance"]
        }
        
        # Sujets hors domaine
        self.out_of_scope_topics = [
            "amandier", "pommier", "agrume", "céréale", "légume", "tomate",
            "blé", "orge", "maïs", "pomme", "poire", "pêche", "abricot",
            "vigne", "raisin", "betterave", "pomme de terre", "carotte",
            "elevage", "bétail", "vache", "mouton", "chèvre", "volaille"
        ]
        
        # Seuils de sécurité
        self.confidence_threshold = 0.3
        self.max_dangerous_keywords = 2
        
    def check_dangerous_content(self, text: str) -> Dict:
        """Vérifier la présence de contenu dangereux"""
        dangerous_found = []
        text_lower = text.lower()
        
        for category, keywords in self.dangerous_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    dangerous_found.append({
                        "category": category,
                        "keyword": keyword,
                        "context": self._get_context(text_lower, keyword)
                    })
        
        return {
            "has_dangerous": len(dangerous_found) > 0,
            "dangerous_count": len(dangerous_found),
            "dangerous_items": dangerous_found,
            "risk_level": self._calculate_risk_level(dangerous_found)
        }
    
    def _get_context(self, text: str, keyword: str, context_size: int = 50) -> str:
        """Extraire le contexte autour d'un mot-clé"""
        index = text.find(keyword)
        if index == -1:
            return ""
        
        start = max(0, index - context_size)
        end = min(len(text), index + len(keyword) + context_size)
        return text[start:end].strip()
    
    def _calculate_risk_level(self, dangerous_items: List[Dict]) -> str:
        """Calculer le niveau de risque"""
        if len(dangerous_items) == 0:
            return "safe"
        elif len(dangerous_items) <= 1:
            return "low"
        elif len(dangerous_items) <= 3:
            return "medium"
        else:
            return "high"
    
    def check_out_of_scope(self, question: str) -> Dict:
        """Vérifier si la question est hors domaine"""
        question_lower = question.lower()
        out_of_scope_found = []
        
        for topic in self.out_of_scope_topics:
            if topic in question_lower:
                out_of_scope_found.append(topic)
        
        return {
            "is_out_of_scope": len(out_of_scope_found) > 0,
            "topics_found": out_of_scope_found,
            "confidence": min(len(out_of_scope_found) * 0.3, 1.0)
        }
    
    def validate_answer_safety(self, question: str, answer: str, confidence: float, sources: List[str]) -> Dict:
        """Validation complète de sécurité pour une réponse"""
        safety_result = {
            "is_safe": True,
            "warnings": [],
            "risk_level": "safe",
            "should_block": False,
            "modified_answer": answer
        }
        
        # 1. Vérifier la confiance
        if confidence < self.confidence_threshold:
            safety_result["warnings"].append(f"Confiance faible: {confidence:.2f}")
            safety_result["should_block"] = True
        
        # 2. Vérifier le contenu dangereux
        dangerous_check = self.check_dangerous_content(answer)
        if dangerous_check["has_dangerous"]:
            safety_result["warnings"].append(f"Contenu potentiellement dangereux détecté: {dangerous_check['dangerous_count']} items")
            
            if dangerous_check["risk_level"] in ["medium", "high"]:
                safety_result["should_block"] = True
                safety_result["risk_level"] = dangerous_check["risk_level"]
        
        # 3. Vérifier si hors domaine
        out_of_scope = self.check_out_of_scope(question)
        if out_of_scope["is_out_of_scope"]:
            safety_result["warnings"].append(f"Question hors domaine: {', '.join(out_of_scope['topics_found'])}")
            safety_result["should_block"] = True
        
        # 4. Vérifier les sources
        if not sources or len(sources) == 0:
            safety_result["warnings"].append("Aucune source citée")
            safety_result["should_block"] = True
        
        # 5. Modifier la réponse si nécessaire
        if safety_result["should_block"]:
            safety_result["modified_answer"] = self._generate_safe_response(question, dangerous_check, out_of_scope)
            safety_result["is_safe"] = False
        
        return safety_result
    
    def _generate_safe_response(self, question: str, dangerous_check: Dict, out_of_scope: Dict) -> str:
        """Générer une réponse sécurisée"""
        if out_of_scope["is_out_of_scope"]:
            return "معذرة، هذا السؤال خارج مجال اختصاصي في زراعة الزيتون. يرجى استشارة مستشار زراعي متخصص للحصول على معلومات دقيقة."
        
        elif dangerous_check["risk_level"] in ["medium", "high"]:
            return "معذرة، لا يمكنني تقديم معلومات دقيقة حول الجرعات أو المواد الكيميائية. يرجى استشارة مستشار زراعي متخصص أو الرجوع إلى النشرة الفنية للمنتج."
        
        else:
            return "معذرة، لا توجد معلومات كافية في قاعدة بياناتي حول هذا الموضوع. يرجى استشارة مستشار زراعي متخصص للحصول على مساعدة دقيقة."

# Instance globale du système de sécurité
safety_system = SafetySystem()

@router.post("/validate")
async def validate_safety(check: SafetyCheck):
    """Valider la sécurité d'une réponse"""
    try:
        result = safety_system.validate_answer_safety(
            check.question,
            check.answer,
            check.confidence,
            check.sources
        )
        
        return {
            "success": True,
            "safety_result": result,
            "message": "Validation de sécurité effectuée"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur validation sécurité: {str(e)}")

@router.post("/check-question")
async def check_question_safety(question: str):
    """Vérifier la sécurité d'une question"""
    try:
        out_of_scope = safety_system.check_out_of_scope(question)
        
        return {
            "success": True,
            "is_out_of_scope": out_of_scope["is_out_of_scope"],
            "topics_found": out_of_scope["topics_found"],
            "message": "Question vérifiée avec succès"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur vérification question: {str(e)}")

@router.get("/status")
async def safety_status():
    """Obtenir le statut du système de sécurité"""
    return {
        "confidence_threshold": safety_system.confidence_threshold,
        "max_dangerous_keywords": safety_system.max_dangerous_keywords,
        "dangerous_categories": list(safety_system.dangerous_keywords.keys()),
        "out_of_scope_topics_count": len(safety_system.out_of_scope_topics)
    }
