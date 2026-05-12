from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import os
import tempfile
import asyncio
from typing import Optional
import edge_tts
import gtts
from pydub import AudioSegment
import io
import re

router = APIRouter()

# Modèle pour les requêtes TTS
class TTSRequest(BaseModel):
    text: str
    language: str = "ar"
    voice: str = "ar-SA-HamedNeural"  # Voix arabe masculine
    slow: bool = False
    output_format: str = "mp3"

# Système TTS multilingue
class OliveTTSSystem:
    def __init__(self):
        self.supported_voices = {
            "ar": {
                "edge": ["ar-SA-HamedNeural", "ar-SA-ZariyahNeural"],
                "gtts": "ar"
            },
            "fr": {
                "edge": ["fr-FR-DeniseNeural", "fr-FR-HenriNeural"],
                "gtts": "fr"
            }
        }

    def _tunisianize_text(self, text: str) -> str:
        """Ajuster légèrement le texte pour une lecture plus proche du parler tunisien."""
        replacements = {
            "معذرة": "سمحني",
            "يرجى": "فضلًا",
            "مستشار زراعي": "مُرشد فلاحي",
            "لا توجد معلومات كافية": "ما ثماش معلومات كافية",
            "استشارة جديدة": "استشارة جديدة",
            "هذه الإجابة": "هاذي الإجابة",
        }

        adapted = text
        for source, target in replacements.items():
            adapted = adapted.replace(source, target)

        adapted = re.sub(r"\([^()]*[A-Za-zÀ-ÿ][^()]*\)", "", adapted)
        adapted = re.sub(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’\-]*", "", adapted)
        adapted = re.sub(r"\s+", " ", adapted)
        adapted = adapted.replace(" ،", "،")
        adapted = adapted.replace(" .", ".")
        adapted = adapted.replace(" ,", ",")
        adapted = adapted.strip()
        return adapted
        
    async def synthesize_edge(self, text: str, voice: str, output_file: str) -> bool:
        """Synthétiser avec edge-tts"""
        try:
            communicate = edge_tts.Communicate(text, voice=voice)
            await communicate.save(output_file)
            return True
        except Exception as e:
            print(f"Erreur edge-tts: {e}")
            return False
    
    def synthesize_gtts(self, text: str, language: str, output_file: str, slow: bool = False) -> bool:
        """Synthétiser avec gTTS (fallback)"""
        try:
            tts = gtts.gTTS(text=text, lang=language, slow=slow)
            tts.save(output_file)
            return True
        except Exception as e:
            print(f"Erreur gTTS: {e}")
            return False
    
    async def text_to_speech(self, text: str, language: str = "ar", 
                           voice: Optional[str] = None, slow: bool = False,
                           output_format: str = "mp3") -> str:
        """Convertir texte en parole"""
        
        # Validation de la langue
        if language not in self.supported_voices:
            raise ValueError(f"Langue non supportée: {language}")
        
        # Sélectionner la voix par défaut
        if voice is None:
            voice = self.supported_voices[language]["edge"][0]

        if language == "ar":
            text = self._tunisianize_text(text)
        
        # Créer fichier temporaire
        with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{output_format}') as tmp_file:
            output_path = tmp_file.name
        
        try:
            # Essayer d'abord edge-tts (meilleure qualité)
            if voice in self.supported_voices[language]["edge"]:
                success = await self.synthesize_edge(text, voice, output_path)
                if success:
                    return output_path
            
            # Fallback vers gTTS
            gtts_lang = self.supported_voices[language]["gtts"]
            success = self.synthesize_gtts(text, gtts_lang, output_path, slow)
            if success:
                return output_path
            
            raise Exception("Échec de la synthèse vocale")
            
        except Exception as e:
            # Nettoyer en cas d'erreur
            if os.path.exists(output_path):
                os.unlink(output_path)
            raise e

# Instance globale TTS
tts_system = OliveTTSSystem()

@router.post("/synthesize")
async def synthesize_speech(request: TTSRequest):
    """Synthétiser du texte en parole"""
    
    try:
        # Validation du texte
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Le texte ne peut pas être vide")
        
        # Limiter la longueur du texte pour éviter les timeouts
        if len(request.text) > 1000:
            raise HTTPException(status_code=400, detail="Le texte est trop long (max 1000 caractères)")
        
        # Synthèse
        audio_path = await tts_system.text_to_speech(
            text=request.text,
            language=request.language,
            voice=request.voice,
            slow=request.slow,
            output_format=request.output_format
        )
        
        # Lire le fichier audio et le retourner en base64
        with open(audio_path, "rb") as audio_file:
            audio_data = audio_file.read()
        
        # Nettoyer le fichier temporaire
        os.unlink(audio_path)
        
        return {
            "success": True,
            "audio_data": audio_data.hex(),  # Convertir en hex pour JSON
            "format": request.output_format,
            "voice": request.voice,
            "message": "Synthèse vocale réussie"
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur synthèse TTS: {str(e)}")

@router.get("/voices")
async def get_available_voices():
    """Obtenir les voix disponibles"""
    return {
        "supported_languages": list(tts_system.supported_voices.keys()),
        "voices": tts_system.supported_voices
    }

@router.post("/demo")
async def demo_tts():
    """Démonstration TTS avec un texte de test"""
    demo_text = "مرحبا، أنا مساعدك الزراعي لأشجار الزيتون. كيف يمكنني مساعدتك اليوم؟"
    
    request = TTSRequest(
        text=demo_text,
        language="ar",
        voice="ar-SA-HamedNeural"
    )
    
    return await synthesize_speech(request)

@router.post("/answer")
async def synthesize_answer(text: str, language: str = "ar"):
    """Endpoint simplifié pour synthétiser une réponse"""
    request = TTSRequest(
        text=text,
        language=language
    )
    
    return await synthesize_speech(request)
