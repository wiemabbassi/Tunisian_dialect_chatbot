from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import os

from api.vision_api import router as vision_router, classifier
from api.asr_api import router as asr_router, asr_engine
from api.llm_rag_final import router as rag_router, safe_llm_rag
from api.tts_api import router as tts_router
from api.safety_api import router as safety_router
from api.integrated_api import router as integrated_router

app = FastAPI(
    title="Assistant Oléicole API",
    description="API multimodale pour assistant vocal oléicole en darija",
    version="1.0.0"
)

# Configuration CORS pour PWA
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Monter les fichiers statiques
app.mount("/static", StaticFiles(directory="static"), name="static")

# Inclure les routers
app.include_router(vision_router, prefix="/api/vision", tags=["vision"])
app.include_router(asr_router, prefix="/api/asr", tags=["asr"])
app.include_router(rag_router, prefix="/api/rag", tags=["rag"])
app.include_router(tts_router, prefix="/api/tts", tags=["tts"])
app.include_router(safety_router, prefix="/api/safety", tags=["safety"])
app.include_router(integrated_router, prefix="/api/integrated", tags=["integrated"])

@app.on_event("startup")
async def startup_event():
    """Charger les modèles au démarrage"""
    print("🚀 Démarrage de l'Assistant Oléicole API...")
    
    # Charger le modèle de vision
    classifier.load_model()
    print("✅ Modèle de vision chargé")
    
    # Charger le modèle ASR
    asr_engine.load_model()
    print("✅ Modèle ASR (Whisper) chargé")
    
    # Le RAG sécurisé s'initialise automatiquement
    print("✅ Système RAG sécurisé initialisé")
    
    print("🎯 Système prêt pour les requêtes !")

@app.get("/", response_class=JSONResponse)
async def root():
    return {
        "message": "Assistant Oléicole API - Olive Disease Detection",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "classify": "/api/vision/classify",
            "docs": "/docs"
        }
    }

@app.get("/favicon.ico")
async def favicon():
    return {"message": "No favicon"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "version": "1.0.0",
        "models_loaded": {
            "vision": classifier.model is not None,
            "asr": asr_engine.model is not None,
            "rag": len(safe_llm_rag.chunks) > 0 and safe_llm_rag.llm_loaded
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("🚀 Démarrage de l'API sur http://localhost:8000")
    print("🌐 Frontend accessible sur: http://localhost:3000")
    print("📖 Documentation: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
