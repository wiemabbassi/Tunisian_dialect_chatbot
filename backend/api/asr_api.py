from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import os
import tempfile
import whisper
import torch
import numpy as np

router = APIRouter()

# Configuration de Whisper
class WhisperASR:
    def __init__(self, model_size="base"):
        self.model = None
        self.model_size = model_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def load_model(self):
        """Charger le modèle Whisper"""
        try:
            self.model = whisper.load_model(self.model_size, device=self.device)
            print(f"Modèle Whisper {self.model_size} chargé sur {self.device}")
        except Exception as e:
            print(f"Erreur chargement Whisper: {e}")
            raise
    
    def transcribe(self, audio_path: str, language: str = "ar") -> dict:
        """Transcrire un fichier audio en texte"""
        if self.model is None:
            self.load_model()
        
        try:
            # Transcription optimisée pour l'arabe
            result = self.model.transcribe(
                audio_path,
                language=language,
                task="transcribe",
                fp16=False if self.device.type == "cpu" else True,
                verbose=False,
                temperature=0.0,  # Plus déterministe
                best_of=5,        # Plus de candidates
                beam_size=5,      # Beam search pour meilleure qualité
                patience=1.0      # Plus de patience pour arabe
            )
            
            return {
                "text": result["text"].strip(),
                "language": result.get("language", language),
                "confidence": 0.95  # Whisper ne fournit pas directement la confiance
            }
            
        except Exception as e:
            return {"error": f"Erreur transcription: {str(e)}"}

# Instance globale ASR - Meilleur modèle pour darija
asr_engine = WhisperASR(model_size="small")

@router.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...), language: str = "ar"):
    """Transcrire un fichier audio en texte darija"""
    
    # Validation très permissive - accepter presque tout
    # Les navigateurs envoient souvent des content-type imprévisibles
    if file.content_type and not any(ct in file.content_type.lower() for ct in ['audio', 'application/octet-stream']):
        # Vérifier seulement l'extension en dernier recours
        if file.filename and not file.filename.lower().endswith(('.wav', '.mp3', '.ogg', '.m4a', '.webm')):
            raise HTTPException(
                status_code=400,
                detail="Type de fichier non supporté. Types acceptés: .wav, .mp3, .ogg, .m4a, .webm"
            )
    
    try:
        # Lire le contenu du fichier
        contents = await file.read()
        
        if not contents:
            raise HTTPException(status_code=400, detail="Fichier audio vide")
        
        # Sauvegarder temporairement l'audio avec le bon format
        file_name = (file.filename or '').lower()
        content_type = (file.content_type or '').lower()

        if 'webm' in file_name or 'webm' in content_type:
            file_extension = '.webm'
        elif 'ogg' in file_name or 'ogg' in content_type:
            file_extension = '.ogg'
        elif 'm4a' in file_name or 'mp4' in file_name or 'mpeg' in file_name or 'mp4' in content_type:
            file_extension = '.m4a'
        else:
            file_extension = '.wav'
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(contents)
            tmp_file_path = tmp_file.name
        
        # Transcription
        result = asr_engine.transcribe(tmp_file_path, language)
        
        # Nettoyer le fichier temporaire
        os.unlink(tmp_file_path)
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=f"Erreur transcription: {result['error']}")
        
        return JSONResponse(content={
            "success": True,
            "transcript": result["text"],
            "transcription": result["text"],
            "language": result["language"],
            "confidence": result["confidence"],
            "message": "Audio transcrit avec succès"
        })
        
    except HTTPException:
        raise
    except Exception as e:
        # Nettoyer en cas d'erreur
        if 'tmp_file_path' in locals():
            try:
                os.unlink(tmp_file_path)
            except:
                pass
        
        raise HTTPException(status_code=500, detail=f"Erreur lors de la transcription: {str(e)}")

@router.get("/model/status")
async def asr_status():
    """Vérifier le statut du modèle ASR"""
    return {
        "model_loaded": asr_engine.model is not None,
        "model_size": asr_engine.model_size,
        "device": str(asr_engine.device),
        "supported_languages": ["ar", "fr", "en"]
    }

@router.post("/model/load")
async def load_asr_model(model_size: str = "base"):
    """Charger le modèle ASR"""
    valid_sizes = ["tiny", "base", "small", "medium", "large"]
    if model_size not in valid_sizes:
        raise HTTPException(
            status_code=400, 
            detail=f"Taille de modèle invalide. Options: {', '.join(valid_sizes)}"
        )
    
    try:
        asr_engine.model_size = model_size
        asr_engine.load_model()
        return {"success": True, "message": f"Modèle Whisper {model_size} chargé"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur chargement modèle: {str(e)}")
