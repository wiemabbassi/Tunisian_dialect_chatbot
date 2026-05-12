import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import './App.css';
import 'tailwindcss/tailwind.css';

// Composants
import Header from './components/Header';
import CameraCapture from './camera/CameraCapture';
import VoiceInterface from './voice/VoiceInterface';
import ResultDisplay from './ui/ResultDisplay';
import LoadingSpinner from './ui/LoadingSpinner';

// Services API
import { apiClient } from './services/api';

function App() {
  const [isLoading, setIsLoading] = useState(false);
  const [currentStep, setCurrentStep] = useState('welcome'); // welcome, camera, voice, result
  const [photoData, setPhotoData] = useState(null);
  const [transcription, setTranscription] = useState('');
  const [visionResult, setVisionResult] = useState(null);
  const [ragResult, setRagResult] = useState(null);
  const [audioResponse, setAudioResponse] = useState(null);
  const [error, setError] = useState(null);

  // Réinitialiser l'état
  const resetState = () => {
    setPhotoData(null);
    setTranscription('');
    setVisionResult(null);
    setRagResult(null);
    setAudioResponse(null);
    setError(null);
    setCurrentStep('welcome');
  };

  // Gérer la capture photo
  const handlePhotoCapture = async (imageData) => {
    setIsLoading(true);
    setError(null);
    setPhotoData(imageData);
    
    try {
      // Classifier la photo
      const formData = new FormData();
      const blob = await fetch(imageData).then(r => r.blob());
      formData.append('file', blob, 'olive_leaf.jpg');
      
      const visionResponse = await apiClient.post('/api/vision/classify', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      
      setVisionResult(visionResponse.data.result);
      setCurrentStep('voice');
      
    } catch (err) {
      console.error('Erreur classification:', err);
      setError('فشل في تصنيف الصورة. يرجى المحاولة مرة أخرى.');
      setCurrentStep('camera');
    } finally {
      setIsLoading(false);
    }
  };

  // Gérer la transcription vocale
  const handleVoiceTranscription = async (audioBlob, audioFileName = 'voice.webm') => {
    setIsLoading(true);
    setError(null);
    
    try {
      const formData = new FormData();
      formData.append('file', audioBlob, audioFileName);
      
      const asrResponse = await apiClient.post('/api/asr/transcribe', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      
      const transcribedText = asrResponse.data.transcript || asrResponse.data.transcription || '';
      setTranscription(transcribedText);
      
      // Rechercher dans le corpus avec le contexte de la maladie
      const ragResponse = await apiClient.post('/api/rag/answer', {
        question: transcribedText,
        disease_context: visionResult,
        language: 'ar',
        max_results: 5,
        relevance_threshold: 0.3
      });
      
      setRagResult(ragResponse.data);
      
      // Générer la réponse vocale
      const isRelevant = ragResponse.data.is_relevant !== false && !ragResponse.data.refusal_reason;

      if (isRelevant && ragResponse.data.answer) {
        const ttsResponse = await apiClient.post('/api/tts/synthesize', {
          text: ragResponse.data.answer,
          language: 'ar',
          voice: 'ar-SA-HamedNeural'
        });
        
        setAudioResponse(ttsResponse.data);
        setCurrentStep('result');
      } else {
        // Message de refus si non pertinent
        const refuseResponse = await apiClient.post('/api/tts/synthesize', {
          text: ragResponse.data.answer || 'معذرة، لا توجد معلومات كافية. يرجى استشارة مستشار زراعي.',
          language: 'ar',
          voice: 'ar-SA-HamedNeural'
        });
        
        setAudioResponse(refuseResponse.data);
        setCurrentStep('result');
      }
      
    } catch (err) {
      console.error('Erreur traitement vocal:', err);
      setError('فشل في معالجة الصوت. يرجى المحاولة مرة أخرى.');
      setCurrentStep('voice');
    } finally {
      setIsLoading(false);
    }
  };

  // Jouer la réponse audio
  const playAudioResponse = () => {
    if (audioResponse && audioResponse.audio_data) {
      const audioBytes = new Uint8Array(audioResponse.audio_data.match(/.{1,2}/g).map(byte => parseInt(byte, 16)));
      const audioBlob = new Blob([audioBytes], { type: 'audio/mp3' });
      const audioUrl = URL.createObjectURL(audioBlob);
      
      const audio = new Audio(audioUrl);
      audio.play();
      
      // Nettoyer l'URL après lecture
      audio.onended = () => URL.revokeObjectURL(audioUrl);
    }
  };

  useEffect(() => {
    if (audioResponse) {
      playAudioResponse();
    }
  }, [audioResponse]);

  return (
    <Router>
      <div className="min-h-screen bg-gradient-to-b from-green-50 to-green-100" dir="rtl">
        <Header />
        
        <main className="container mx-auto px-4 py-6">
          {error && (
            <div className="bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded mb-4 text-right">
              {error}
            </div>
          )}
          
          {isLoading && <LoadingSpinner />}
          
          <Routes>
            <Route path="/" element={
              <div className="space-y-6">
                {currentStep === 'welcome' && (
                  <div className="text-center space-y-6">
                    <div className="bg-white rounded-lg shadow-lg p-8">
                      <h1 className="text-3xl font-bold text-green-800 mb-4">
                        مساعد الزيتون الذكي
                      </h1>
                      <p className="text-gray-600 mb-6">
                        مساعد صوتي متعدد الوسائط لأشجار الزيتون باللهجة التونسية
                      </p>
                      <button
                        onClick={() => setCurrentStep('camera')}
                        className="bg-green-600 text-white px-8 py-3 rounded-lg hover:bg-green-700 transition-colors"
                      >
                        ابدأ الاستشارة
                      </button>
                    </div>
                  </div>
                )}
                
                {currentStep === 'camera' && (
                  <CameraCapture
                    onCapture={handlePhotoCapture}
                    onCancel={resetState}
                  />
                )}
                
                {currentStep === 'voice' && (
                  <VoiceInterface
                    onTranscription={handleVoiceTranscription}
                    onCancel={() => setCurrentStep('camera')}
                    diseaseInfo={visionResult}
                  />
                )}
                
                {currentStep === 'result' && (
                  <ResultDisplay
                    photoData={photoData}
                    transcription={transcription}
                    visionResult={visionResult}
                    ragResult={ragResult}
                    onNewConsultation={resetState}
                    onReplayAudio={playAudioResponse}
                  />
                )}
              </div>
            } />
          </Routes>
        </main>
        
        <footer className="bg-green-800 text-white p-4 mt-8">
          <div className="container mx-auto text-center">
            <p>مساعد الزيتون - مشروع للإرشاد الزراعي الذكي</p>
          </div>
        </footer>
      </div>
    </Router>
  );
}

export default App;
