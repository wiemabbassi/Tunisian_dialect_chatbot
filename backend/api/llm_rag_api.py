"""
API RAG avec LLM optionnel (non utilisé dans mission étudiant)
Pour référence seulement - NON ACTIF
"""

# Exemple avec LLM (NON UTILISÉ)
"""
from transformers import pipeline

class LLMRAGSystem:
    def __init__(self):
        # LLM local (optionnel)
        self.generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-base"
        )
    
    def generate_answer_with_llm(self, query, context, language):
        # Prompt strict pour éviter hallucinations
        prompt = f"""
        Réponds UNIQUEMENT à partir du contexte suivant en {language}:
        
        CONTEXTE:
        {context}
        
        QUESTION: {query}
        
        Réponse basée STRICTEMENT sur le contexte:
        """
        
        result = self.generator(prompt, max_length=200)
        return result[0]['generated_text']
"""

# NOTE: CETTE APPROCHE N'EST PAS UTILISÉE DANS LA MISSION
# Nous utilisons simple_rag_api.py SANS LLM
