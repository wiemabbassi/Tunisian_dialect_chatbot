from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
import os
import tempfile
import json
from PIL import Image
import io

from .vision_api import classifier
from .asr_api import asr_engine
from .rag_api import rag_system
from .tts_api import tts_system
from .safety_api import safety_system

router = APIRouter()

@router.post("/complete-analysis")
async def complete_analysis(
    image: UploadFile = File(...),
    audio: UploadFile = File(...),
    language: str = "ar"
):
    """
    Analyse complète intégrant tous les modules:
    1. Classification de l'image
    2. Transcription audio
    3. Recherche RAG
    4. Validation sécurité
    5. Génération TTS
    """
    try:
        # Étape 1: Classification de l'image
        vision_result = await classify_image_step(image)
        
        # Étape 2: Transcription audio
        transcription_result = await transcribe_audio_step(audio, language)
        
        # Étape 3: Recherche RAG avec contexte
        rag_result = await search_rag_step(transcription_result["text"], vision_result)
        
        # Étape 4: Validation sécurité
        safety_result = await validate_safety_step(
            transcription_result["text"], 
            rag_result["answer"]
        )
        
        # Étape 5: Génération TTS
        tts_result = await generate_tts_step(safety_result["final_answer"])
        
        # Résultat complet
        complete_result = {
            "success": True,
            "steps": {
                "vision": vision_result,
                "asr": transcription_result,
                "rag": rag_result,
                "safety": safety_result,
                "tts": tts_result
            },
            "final_answer": safety_result["final_answer"],
            "audio_response": tts_result.get("audio_data"),
            "confidence": rag_result.get("confidence", 0.0),
            "sources": rag_result.get("sources", []),
            "is_safe": safety_result["is_safe"],
            "warnings": safety_result["warnings"]
        }
        
        return JSONResponse(content=complete_result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur analyse complète: {str(e)}")

async def classify_image_step(image: UploadFile) -> dict:
    """Étape 1: Classification de l'image"""
    try:
        # Sauvegarder temporairement l'image
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            contents = await image.read()
            tmp_file.write(contents)
            tmp_file_path = tmp_file.name
        
        # Classification
        image_pil = Image.open(tmp_file_path).convert('RGB')
        result = classifier.predict(image_pil)
        
        # Nettoyer
        os.unlink(tmp_file_path)
        
        return {
            "success": True,
            "disease": result["disease"],
            "confidence": result["confidence"],
            "all_predictions": result["all_predictions"]
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "disease": "Unknown",
            "confidence": 0.0
        }

async def transcribe_audio_step(audio: UploadFile, language: str) -> dict:
    """Étape 2: Transcription audio"""
    try:
        # Sauvegarder temporairement l'audio
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            contents = await audio.read()
            tmp_file.write(contents)
            tmp_file_path = tmp_file.name
        
        # Transcription
        result = asr_engine.transcribe(tmp_file_path, language)
        
        # Nettoyer
        os.unlink(tmp_file_path)
        
        return {
            "success": True,
            "text": result["text"],
            "language": result["language"],
            "confidence": result["confidence"]
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "text": "",
            "confidence": 0.0
        }

async def search_rag_step(question: str, vision_context: dict) -> dict:
    """Étape 3: Recherche RAG"""
    try:
        # Enrichir la question avec le contexte visuel
        disease_context = None
        if vision_context.get("success") and vision_context.get("confidence", 0) > 0.5:
            disease_context = {
                "disease": vision_context["disease"],
                "confidence": vision_context["confidence"]
            }
        
        # Recherche dans le corpus
        results = rag_system.search(question, max_results=5, disease_context=disease_context)
        
        # Vérifier la pertinence
        is_relevant = rag_system.is_relevant(results, threshold=0.3)
        
        if not is_relevant:
            return {
                "success": True,
                "answer": "معذرة، لا توجد معلومات كافية في قاعدة بياناتي حول هذا الموضوع. يرجى استشارة مستشار زراعي متخصص.",
                "sources": [],
                "is_relevant": False,
                "confidence": 0.0
            }
        
        # Construire la réponse
        best_result = results[0]
        answer = best_result["text"]
        sources = [f"المصدر: {best_result['metadata'].get('source', 'Non spécifié')}"]
        
        return {
            "success": True,
            "answer": answer,
            "sources": sources,
            "is_relevant": True,
            "confidence": best_result["relevance_score"]
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "answer": "معذرة، حدث خطأ في البحث عن المعلومات.",
            "sources": [],
            "confidence": 0.0
        }

async def validate_safety_step(question: str, answer: str) -> dict:
    """Étape 4: Validation sécurité"""
    try:
        safety_result = safety_system.validate_answer_safety(
            question=question,
            answer=answer,
            confidence=0.5,  # Valeur par défaut
            sources=["corpus"]
        )
        
        return {
            "is_safe": safety_result["is_safe"],
            "final_answer": safety_result["modified_answer"],
            "warnings": safety_result["warnings"],
            "risk_level": safety_result["risk_level"],
            "should_block": safety_result["should_block"]
        }
        
    except Exception as e:
        return {
            "is_safe": False,
            "final_answer": "معذرة، لا يمكنني traiter cette demande en toute sécurité.",
            "warnings": [f"Erreur sécurité: {str(e)}"],
            "risk_level": "high",
            "should_block": True
        }

async def generate_tts_step(text: str) -> dict:
    """Étape 5: Génération TTS"""
    try:
        audio_path = await tts_system.text_to_speech(
            text=text,
            language="ar",
            voice="ar-SA-HamedNeural"
        )
        
        # Lire et encoder en base64
        with open(audio_path, "rb") as audio_file:
            audio_data = audio_file.read()
        
        # Nettoyer
        os.unlink(audio_path)
        
        return {
            "success": True,
            "audio_data": audio_data.hex(),
            "format": "mp3"
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "audio_data": None
        }

@router.get("/test-integration")
async def test_integration():
    """Tester l'intégration de tous les modules"""
    try:
        # Test des composants
        tests = {}
        
        # Test vision
        tests["vision"] = {
            "status": "ok" if classifier.model is not None else "not_loaded",
            "classes": len(classifier.model.fc.out_features) if classifier.model else 0
        }
        
        # Test ASR
        tests["asr"] = {
            "status": "ok" if asr_engine.model is not None else "not_loaded",
            "model_size": asr_engine.model_size
        }
        
        # Test RAG
        tests["rag"] = {
            "status": "ok" if rag_system.index is not None else "not_built",
            "documents": len(rag_system.documents)
        }
        
        # Test TTS
        tests["tts"] = {
            "status": "ok",
            "voices": tts_system.supported_voices
        }
        
        # Test Safety
        tests["safety"] = {
            "status": "ok",
            "confidence_threshold": safety_system.confidence_threshold
        }
        
        overall_status = all(test["status"] == "ok" for test in tests.values())
        
        return {
            "success": True,
            "overall_status": "healthy" if overall_status else "degraded",
            "tests": tests,
            "message": "Test d'intégration complété"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur test intégration: {str(e)}")
