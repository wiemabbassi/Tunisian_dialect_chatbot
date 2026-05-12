import React, { useState, useRef, useCallback } from 'react';
import { Mic, MicOff, Volume2, ArrowRight, X } from 'lucide-react';

const VoiceInterface = ({ onTranscription, onCancel, diseaseInfo }) => {
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [recordingTime, setRecordingTime] = useState(0);
  const [error, setError] = useState(null);
  
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const audioFileNameRef = useRef('voice.webm');
  const audioContextRef = useRef(null);
  const analyserRef = useRef(null);
  const timerRef = useRef(null);
  const animationFrameRef = useRef(null);

  // Démarrer l'enregistrement
  const startRecording = useCallback(async () => {
    try {
      setError(null);
      audioChunksRef.current = [];
      
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        } 
      });
      
      // Configuration de l'analyse audio
      audioContextRef.current = new (window.AudioContext || window.webkitAudioContext)();
      analyserRef.current = audioContextRef.current.createAnalyser();
      const source = audioContextRef.current.createMediaStreamSource(stream);
      source.connect(analyserRef.current);
      analyserRef.current.fftSize = 256;
      
      // Configuration du MediaRecorder
      const preferredMimeType = MediaRecorder.isTypeSupported('audio/webm')
        ? 'audio/webm'
        : MediaRecorder.isTypeSupported('audio/ogg')
          ? 'audio/ogg'
          : '';

      const mediaRecorder = preferredMimeType
        ? new MediaRecorder(stream, { mimeType: preferredMimeType })
        : new MediaRecorder(stream);

      const recorderMimeType = mediaRecorder.mimeType || preferredMimeType || 'audio/webm';
      audioFileNameRef.current = recorderMimeType.includes('ogg')
        ? 'voice.ogg'
        : recorderMimeType.includes('mp4')
          ? 'voice.m4a'
          : 'voice.webm';
      mediaRecorderRef.current = mediaRecorder;
      
      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };
      
      mediaRecorder.onstop = async () => {
        setIsProcessing(true);
        
        try {
          const audioBlob = new Blob(audioChunksRef.current, { type: recorderMimeType });
          await onTranscription(audioBlob, audioFileNameRef.current);
        } catch (err) {
          console.error('Erreur traitement audio:', err);
          setError('فشل في معالجة التسجيل. يرجى المحاولة مرة أخرى.');
        } finally {
          setIsProcessing(false);
        }
        
        // Nettoyer
        stream.getTracks().forEach(track => track.stop());
        if (audioContextRef.current) {
          if (audioContextRef.current.state !== 'closed') {
            audioContextRef.current.close().catch(() => {});
          }
        }
      };
      
      mediaRecorder.start();
      setIsRecording(true);
      setRecordingTime(0);
      
      // Démarrer le timer
      timerRef.current = setInterval(() => {
        setRecordingTime(prev => prev + 1);
      }, 1000);
      
      // Démarrer la visualisation audio
      visualizeAudio();
      
    } catch (err) {
      console.error('Erreur microphone:', err);
      setError('لا يمكن الوصول إلى الميكروفون. يرجى التحقق من الأذونات.');
    }
  }, [onTranscription]);

  // Arrêter l'enregistrement
  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      
      // Arrêter le timer
      if (timerRef.current) {
        clearInterval(timerRef.current);
      }
      
      // Arrêter la visualisation
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
      
      setAudioLevel(0);
    }
  }, [isRecording]);

  // Visualisation audio
  const visualizeAudio = () => {
    if (!analyserRef.current) return;
    
    const dataArray = new Uint8Array(analyserRef.current.frequencyBinCount);
    
    const draw = () => {
      if (!isRecording) return;
      
      animationFrameRef.current = requestAnimationFrame(draw);
      analyserRef.current.getByteFrequencyData(dataArray);
      
      const average = dataArray.reduce((a, b) => a + b) / dataArray.length;
      setAudioLevel(average / 255);
    };
    
    draw();
  };

  // Formater le temps
  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  // Nettoyer au démontage
  React.useEffect(() => {
    return () => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
      }
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
      if (audioContextRef.current) {
        if (audioContextRef.current.state !== 'closed') {
          audioContextRef.current.close().catch(() => {});
        }
      }
    };
  }, []);

  return (
    <div className="max-w-2xl mx-auto">
      <div className="bg-white rounded-lg shadow-lg overflow-hidden">
        {/* En-tête */}
        <div className="bg-green-600 text-white p-4 text-right">
          <h2 className="text-xl font-bold">اطرح سؤالك</h2>
          <p className="text-sm text-green-100 mt-1">
            اضغط على الميكروفون وتحدث باللهجة التونسية
          </p>
        </div>
        
        {/* Informations sur la maladie détectée */}
        {diseaseInfo && (
          <div className="bg-blue-50 p-4 border-b">
            <div className="flex items-center justify-between">
              <div className="text-right">
                <p className="text-sm text-blue-600">المرض المحتمل:</p>
                <p className="font-bold text-blue-800">{diseaseInfo.disease}</p>
                <p className="text-xs text-blue-600">
                  ثقة: {(diseaseInfo.confidence * 100).toFixed(1)}%
                </p>
              </div>
              <Volume2 className="w-8 h-8 text-blue-600" />
            </div>
          </div>
        )}
        
        {/* Interface d'enregistrement */}
        <div className="p-8">
          <div className="text-center space-y-6">
            {/* Visualisation audio */}
            <div className="relative">
              <div className="w-32 h-32 mx-full mx-auto bg-gray-200 rounded-full flex items-center justify-center">
                <div 
                  className="absolute inset-2 bg-green-500 rounded-full transition-all duration-100"
                  style={{
                    transform: `scale(${isRecording ? 1 + audioLevel * 0.3 : 1})`,
                    opacity: isRecording ? 0.8 : 0
                  }}
                />
                
                <button
                  onClick={isRecording ? stopRecording : startRecording}
                  disabled={isProcessing}
                  className={`relative z-10 w-24 h-24 rounded-full transition-all duration-200 ${
                    isRecording 
                      ? 'bg-red-500 hover:bg-red-600 animate-pulse' 
                      : 'bg-green-600 hover:bg-green-700'
                  } disabled:opacity-50 disabled:cursor-not-allowed`}
                >
                  {isRecording ? (
                    <MicOff className="w-10 h-10 text-white mx-auto" />
                  ) : (
                    <Mic className="w-10 h-10 text-white mx-auto" />
                  )}
                </button>
              </div>
              
              {/* Temps d'enregistrement */}
              {isRecording && (
                <div className="mt-4 text-center">
                  <p className="text-2xl font-mono text-gray-700">
                    {formatTime(recordingTime)}
                  </p>
                  <p className="text-sm text-gray-500">جارٍ التسجيل...</p>
                </div>
              )}
            </div>
            
            {/* Instructions */}
            <div className="text-right space-y-2">
              <p className="text-lg font-medium text-gray-800">
                {isRecording ? 'تحدث الآن...' : 'اضغط على الميكروفون للبدء'}
              </p>
              <p className="text-sm text-gray-600">
                أمثلة على الأسئلة:
              </p>
              <div className="bg-gray-50 rounded-lg p-3 text-sm text-gray-700">
                <p>• "شنوة هاذي المرض اللي في زيتوني؟"</p>
                <p>• "وقتاش نحشّش زيتوني؟"</p>
                <p>• "كيفاش نعالج عين الطاووس؟"</p>
              </div>
            </div>
            
            {/* Traitement en cours */}
            {isProcessing && (
              <div className="bg-blue-50 rounded-lg p-4">
                <div className="flex items-center justify-center space-x-reverse space-x-2">
                  <div className="animate-spin rounded-full h-6 w-6 border-b-2 border-blue-600"></div>
                  <span className="text-blue-800">جارٍ تحليل الصوت...</span>
                </div>
              </div>
            )}
            
            {/* Erreur */}
            {error && (
              <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg text-right">
                {error}
              </div>
            )}
          </div>
        </div>
        
        {/* Contrôles */}
        <div className="bg-gray-100 p-4 flex justify-between">
          <button
            onClick={onCancel}
            disabled={isRecording || isProcessing}
            className="flex items-center space-x-reverse space-x-2 bg-gray-500 text-white px-4 py-2 rounded-lg hover:bg-gray-600 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <X className="w-5 h-5" />
            <span>رجوع</span>
          </button>
          
          {isRecording && (
            <button
              onClick={stopRecording}
              className="flex items-center space-x-reverse space-x-2 bg-red-500 text-white px-6 py-2 rounded-lg hover:bg-red-600 transition-colors"
            >
              <MicOff className="w-5 h-5" />
              <span>إيقاف التسجيل</span>
            </button>
          )}
        </div>
        
        {/* Conseils */}
        <div className="bg-yellow-50 p-4 text-right">
          <h3 className="font-bold text-yellow-800 mb-2">نصائح للتسجيل الجيد:</h3>
          <ul className="text-sm text-yellow-700 space-y-1">
            <li>• تحدث بوضوح وبصوت طبيعي</li>
            <li>• استخدم اللهجة التونسية</li>
            <li>• تجنب الضوضاء المحيطة</li>
            <li>• اقترب من الميكروفون</li>
          </ul>
        </div>
      </div>
    </div>
  );
};

export default VoiceInterface;
