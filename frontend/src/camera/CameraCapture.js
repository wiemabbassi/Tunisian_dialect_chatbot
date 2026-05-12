import React, { useState, useRef, useCallback } from 'react';
import { Camera, RotateCw, X, Check } from 'lucide-react';

const CameraCapture = ({ onCapture, onCancel }) => {
  const [stream, setStream] = useState(null);
  const [capturedImage, setCapturedImage] = useState(null);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [facingMode, setFacingMode] = useState('environment');
  const [error, setError] = useState(null);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  // Démarrer la caméra
  const startCamera = useCallback(async () => {
    try {
      setError(null);
      const constraints = {
        video: {
          facingMode: facingMode,
          width: { ideal: 1280 },
          height: { ideal: 720 }
        }
      };
      
      const mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
      setStream(mediaStream);
      
      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
      }
      
      setIsCameraActive(true);
    } catch (err) {
      console.error('Erreur caméra:', err);
      setError('لا يمكن الوصول إلى الكاميرا. يرجى التحقق من الأذونات.');
      setIsCameraActive(false);
    }
  }, [facingMode]);

  // Arrêter la caméra
  const stopCamera = useCallback(() => {
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      setStream(null);
    }
    setIsCameraActive(false);
  }, [stream]);

  // Capturer une photo
  const capturePhoto = useCallback(() => {
    if (videoRef.current && canvasRef.current) {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const context = canvas.getContext('2d');
      
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      
      // Dessiner l'image vidéo sur le canvas
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      
      // Convertir en base64
      const imageData = canvas.toDataURL('image/jpeg', 0.8);
      setCapturedImage(imageData);
      
      // Arrêter la caméra après capture
      stopCamera();
    }
  }, [stopCamera]);

  // Retourner à la caméra
  const retakePhoto = () => {
    setCapturedImage(null);
    startCamera();
  };

  // Confirmer la photo
  const confirmPhoto = () => {
    if (capturedImage) {
      onCapture(capturedImage);
    }
  };

  // Changer de caméra
  const switchCamera = () => {
    const newMode = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(newMode);
    stopCamera();
    setTimeout(() => startCamera(), 100);
  };

  // Démarrer la caméra au montage
  React.useEffect(() => {
    startCamera();
    
    return () => {
      stopCamera();
    };
  }, []);

  // Redémarrer la caméra si facingMode change
  React.useEffect(() => {
    if (isCameraActive) {
      stopCamera();
      setTimeout(() => startCamera(), 100);
    }
  }, [facingMode]);

  return (
    <div className="max-w-2xl mx-auto">
      <div className="bg-white rounded-lg shadow-lg overflow-hidden">
        {/* En-tête */}
        <div className="bg-green-600 text-white p-4 text-right">
          <h2 className="text-xl font-bold">التقاط صورة الورقة</h2>
          <p className="text-sm text-green-100 mt-1">
            صور ورقة الزيتون المصابة بوضوح تحت إضاءة جيدة
          </p>
        </div>
        
        {/* Zone de capture */}
        <div className="relative bg-black aspect-video">
          {capturedImage ? (
            <img 
              src={capturedImage} 
              alt="Captured leaf" 
              className="w-full h-full object-contain"
            />
          ) : (
            <>
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="w-full h-full object-cover"
              />
              <canvas ref={canvasRef} className="hidden" />
              
              {/* Overlay guide */}
              <div className="absolute inset-0 pointer-events-none">
                <div className="absolute inset-4 border-2 border-white border-opacity-50 rounded-lg">
                  <div className="absolute top-2 right-2 bg-black bg-opacity-50 text-white text-xs px-2 py-1 rounded">
                    ضع الورقة هنا
                  </div>
                </div>
              </div>
            </>
          )}
          
          {error && (
            <div className="absolute inset-0 bg-gray-900 flex items-center justify-center">
              <div className="text-center text-white p-4">
                <p className="mb-4">{error}</p>
                <button
                  onClick={startCamera}
                  className="bg-green-600 text-white px-4 py-2 rounded hover:bg-green-700"
                >
                  إعادة المحاولة
                </button>
              </div>
            </div>
          )}
        </div>
        
        {/* Contrôles */}
        <div className="bg-gray-100 p-4">
          {capturedImage ? (
            <div className="flex justify-center space-x-reverse space-x-4">
              <button
                onClick={retakePhoto}
                className="flex items-center space-x-reverse space-x-2 bg-gray-500 text-white px-6 py-3 rounded-lg hover:bg-gray-600 transition-colors"
              >
                <RotateCw className="w-5 h-5" />
                <span>إعادة التصوير</span>
              </button>
              
              <button
                onClick={confirmPhoto}
                className="flex items-center space-x-reverse space-x-2 bg-green-600 text-white px-6 py-3 rounded-lg hover:bg-green-700 transition-colors"
              >
                <Check className="w-5 h-5" />
                <span>تأكيد</span>
              </button>
            </div>
          ) : (
            <div className="flex justify-between items-center">
              <button
                onClick={onCancel}
                className="flex items-center space-x-reverse space-x-2 bg-red-500 text-white px-4 py-2 rounded-lg hover:bg-red-600 transition-colors"
              >
                <X className="w-5 h-5" />
                <span>إلغاء</span>
              </button>
              
              <button
                onClick={switchCamera}
                className="bg-gray-500 text-white p-3 rounded-full hover:bg-gray-600 transition-colors"
                title="تغيير الكاميرا"
              >
                <RotateCw className="w-5 h-5" />
              </button>
              
              <button
                onClick={capturePhoto}
                disabled={!isCameraActive}
                className="bg-green-600 text-white p-4 rounded-full hover:bg-green-700 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                title="التقاط صورة"
              >
                <Camera className="w-6 h-6" />
              </button>
            </div>
          )}
        </div>
        
        {/* Instructions */}
        <div className="bg-blue-50 p-4 text-right">
          <h3 className="font-bold text-blue-800 mb-2">نصائح للتصوير الجيد:</h3>
          <ul className="text-sm text-blue-700 space-y-1">
            <li>• التقط صورة في ضوء جيد (ضوء النهار المفضل)</li>
            <li>• تأكد من وضوح الورقة وتفاصيل المرض</li>
            <li>• تجنب الظلال والانعكاسات</li>
            <li>• اقترب من الورقة لإظهار التفاصيل</li>
          </ul>
        </div>
      </div>
    </div>
  );
};

export default CameraCapture;
