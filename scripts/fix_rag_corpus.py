#!/usr/bin/env python3
"""
Réparation rapide du corpus RAG
"""

import sys
import os
sys.path.append('/home/wiem/Desktop/chatbot_ezzayra/backend')

from api.safe_rag_api import SafeRAGSystem

def fix_rag():
    """Réparer le système RAG"""
    print("🔧 Réparation du système RAG...")
    
    # Créer le système
    rag = SafeRAGSystem()
    
    # Forcer le chargement du corpus
    print("📚 Chargement du corpus...")
    rag.load_corpus()
    
    # Forcer l'indexation
    print("🔍 Indexation du corpus...")
    rag.setup_vector_db()
    
    # Vérifier
    if rag.collection:
        count = rag.collection.count()
        print(f"✅ Corpus indexé: {count} documents")
        
        # Test de recherche
        results = rag.search_corpus("مرض الزيتون", 3)
        print(f"🔍 Test recherche: {len(results)} résultats")
        
        if results:
            print(f"📝 Premier résultat: {results[0]['similarity']:.3f} similarité")
        
        return True
    else:
        print("❌ Échec de l'indexation")
        return False

if __name__ == "__main__":
    success = fix_rag()
    if success:
        print("🎉 RAG réparé avec succès!")
    else:
        print("❌ Échec de la réparation RAG")
