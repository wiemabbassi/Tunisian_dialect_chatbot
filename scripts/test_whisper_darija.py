#!/usr/bin/env python3
"""
Test de transcription Whisper pour darija
"""

import sys
import os
sys.path.append('/home/wiem/Desktop/chatbot_ezzayra/backend')

from api.asr_api import WhisperASR

def test_whisper_models():
    """Tester différents modèles Whisper"""
    
    print("🎤 TEST WHISPER POUR DARIJA")
    print("=" * 50)
    
    # Test avec différents modèles
    models_to_test = ["tiny", "base", "small"]
    
    for model_size in models_to_test:
        print(f"\n📋 Test modèle: {model_size}")
        print("-" * 30)
        
        try:
            # Initialiser
            whisper = WhisperASR(model_size=model_size)
            whisper.load_model()
            
            print(f"✅ Modèle {model_size} chargé")
            print(f"   Device: {whisper.device}")
            print(f"   Taille: {model_size}")
            
            # Simuler transcription (pas de fichier audio)
            print(f"   Prêt pour transcription darija")
            
        except Exception as e:
            print(f"❌ Erreur modèle {model_size}: {e}")
    
    print(f"\n🎯 RECOMMANDATION:")
    print(f"Utiliser 'small' pour meilleure qualité darija")
    print(f"Utiliser 'base' pour équilibre vitesse/qualité")

def create_audio_test():
    """Créer instructions pour test audio"""
    
    instructions = """
🎤 INSTRUCTIONS TEST TRANSCRIPTION DARIJA

1. Ouvrir: http://localhost:8080
2. Micro: Parler clairement et proche
3. Phrases test:
   - "مرض الزيتون" (maladie de l'olivier)
   - "علاج الشجرة" (traitement de l'arbre)
   - "وقت الحصاد" (période de récolte)
   - "كيفاش نعالج" (comment traiter)

4. Conseils:
   - Parler lentement et clairement
   - Environnement calme
   - 2-3 secondes d'enregistrement
   - Articuler chaque mot

5. Si transcription échoue:
   - Vérifier console navigateur
   - Tester avec "مرض الزيتون"
   - Essayer en français "maladie olivier"
"""
    
    print(instructions)

if __name__ == "__main__":
    test_whisper_models()
    create_audio_test()
