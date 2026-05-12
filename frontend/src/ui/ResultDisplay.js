import React, { useState } from 'react';
import { CheckCircle, AlertCircle, Volume2, RotateCcw, Leaf, FileText, X } from 'lucide-react';

const ResultDisplay = ({ 
  photoData, 
  transcription, 
  visionResult, 
  ragResult, 
  onNewConsultation, 
  onReplayAudio 
}) => {
  const [isPlaying, setIsPlaying] = useState(false);

  const handleReplayAudio = () => {
    setIsPlaying(true);
    onReplayAudio();
    setTimeout(() => setIsPlaying(false), 3000); // Approximation
  };

  const getDiseaseNameAr = (disease) => {
    const diseaseNames = {
      "Healthy": "سليم",
      "Peacock spot": "عين الطاووس",
      "Anthracnose": "الأنثراكنوز",
      "Verticillium wilt": "الذبول الفيرتيكيلي",
      "Olive leaf spot": "بقعة ورق الزيتون",
      "Olive knot": "عقدة الزيتون"
    };
    return diseaseNames[disease] || disease;
  };

  const isRelevant = ragResult?.is_relevant !== false;
  const corpusWarning = ragResult?.corpus_warning;

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Carte principale */}
      <div className="bg-white rounded-lg shadow-lg overflow-hidden">
        {/* En-tête avec statut */}
        <div className={`p-4 text-right ${
          isRelevant ? 'bg-green-600' : 'bg-orange-500'
        } text-white`}>
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-reverse space-x-2">
              {isRelevant ? (
                <CheckCircle className="w-6 h-6" />
              ) : (
                <AlertCircle className="w-6 h-6" />
              )}
              <h2 className="text-xl font-bold">
                {isRelevant ? 'تم العثور على إجابة' : 'معلومات غير متوفرة'}
              </h2>
            </div>
            <button
              onClick={handleReplayAudio}
              disabled={isPlaying}
              className="flex items-center space-x-reverse space-x-2 bg-white bg-opacity-20 px-3 py-1 rounded hover:bg-opacity-30 transition-colors disabled:opacity-50"
            >
              <Volume2 className={`w-5 h-5 ${isPlaying ? 'animate-pulse' : ''}`} />
              <span className="text-sm">{isPlaying ? 'جارٍ التشغيل...' : 'إعادة التشغيل'}</span>
            </button>
          </div>
        </div>

        <div className="p-6 space-y-6">
          {corpusWarning && (
            <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4 text-right">
              <p className="font-medium text-yellow-800 mb-1">تنبيه قاعدة المعرفة</p>
              <p className="text-sm text-yellow-700">{corpusWarning}</p>
            </div>
          )}

          {/* Photo et classification */}
          <div className="grid md:grid-cols-2 gap-6">
            {/* Photo */}
            <div>
              <h3 className="font-bold text-gray-800 mb-3 flex items-center">
                <Leaf className="w-5 h-5 ml-2 text-green-600" />
                الصورة الملتقطة
              </h3>
              <div className="bg-gray-100 rounded-lg overflow-hidden">
                <img 
                  src={photoData} 
                  alt="Olive leaf" 
                  className="w-full h-48 object-cover"
                />
              </div>
            </div>

            {/* Classification */}
            <div>
              <h3 className="font-bold text-gray-800 mb-3">نتيجة التصنيف</h3>
              <div className="bg-gray-50 rounded-lg p-4 space-y-3">
                <div className="flex justify-between items-center">
                  <span className="text-gray-600">المرض:</span>
                  <span className="font-bold text-lg">
                    {getDiseaseNameAr(visionResult?.disease)}
                  </span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-gray-600">مستوى الثقة:</span>
                  <span className="font-bold">
                    {((visionResult?.confidence || 0) * 100).toFixed(1)}%
                  </span>
                </div>
                
                {/* Barre de progression */}
                <div className="w-full bg-gray-200 rounded-full h-2">
                  <div 
                    className="bg-green-600 h-2 rounded-full transition-all duration-500"
                    style={{ width: `${(visionResult?.confidence || 0) * 100}%` }}
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Transcription */}
          <div>
            <h3 className="font-bold text-gray-800 mb-3 flex items-center">
              <Volume2 className="w-5 h-5 ml-2 text-blue-600" />
              السؤال المسجل
            </h3>
            <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
              <p className="text-blue-800 text-right" dir="rtl">
                "{transcription}"
              </p>
            </div>
          </div>

          {/* Réponse */}
          <div>
            <h3 className="font-bold text-gray-800 mb-3 flex items-center">
              <FileText className="w-5 h-5 ml-2 text-purple-600" />
              الإجابة
            </h3>
            <div className={`rounded-lg p-4 ${
              isRelevant 
                ? 'bg-green-50 border border-green-200' 
                : 'bg-orange-50 border border-orange-200'
            }`}>
              <p className={`text-right mb-3 ${
                isRelevant ? 'text-green-800' : 'text-orange-800'
              }`}>
                {ragResult?.answer}
              </p>
              
              {/* Sources */}
              {ragResult?.sources && ragResult.sources.length > 0 && (
                <div className="mt-3 pt-3 border-t border-green-200">
                  <p className="text-sm text-green-700 font-medium mb-1">المصادر:</p>
                  {ragResult.sources.map((source, index) => (
                    <p key={index} className="text-sm text-green-600">
                      • {source}
                    </p>
                  ))}
                </div>
              )}
              
              {/* Confiance */}
              {ragResult?.confidence && (
                <div className="mt-3 pt-3 border-t border-green-200">
                  <div className="flex justify-between items-center text-sm">
                    <span className="text-green-700">مستوى الثقة:</span>
                    <span className="font-bold text-green-800">
                      {(ragResult.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Message d'avertissement si non pertinent */}
          {!isRelevant && (
            <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4">
              <div className="flex items-start space-x-reverse space-x-2">
                <AlertCircle className="w-5 h-5 text-yellow-600 mt-0.5" />
                <div>
                  <p className="text-yellow-800 font-medium mb-1">
                    معلومات غير متوفرة في قاعدة البيانات
                  </p>
                  <p className="text-yellow-700 text-sm">
                    لا توجد معلومات كافية حول سؤالك في قاعدة البيانات الحالية. 
                    يرجى استشارة مستشار زراعي متخصص للحصول على مساعدة دقيقة.
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Actions */}
        <div className="bg-gray-50 p-4 flex justify-center space-x-reverse space-x-4">
          <button
            onClick={handleReplayAudio}
            disabled={isPlaying}
            className="flex items-center space-x-reverse space-x-2 bg-blue-600 text-white px-6 py-3 rounded-lg hover:bg-blue-700 transition-colors disabled:opacity-50"
          >
            <Volume2 className={`w-5 h-5 ${isPlaying ? 'animate-pulse' : ''}`} />
            <span>{isPlaying ? 'جارٍ التشغيل...' : 'استمع للإجابة'}</span>
          </button>
          
          <button
            onClick={onNewConsultation}
            className="flex items-center space-x-reverse space-x-2 bg-green-600 text-white px-6 py-3 rounded-lg hover:bg-green-700 transition-colors"
          >
            <RotateCcw className="w-5 h-5" />
            <span>استشارة جديدة</span>
          </button>
        </div>
      </div>

      {/* Informations additionnelles */}
      <div className="bg-white rounded-lg shadow-lg p-6">
        <h3 className="font-bold text-gray-800 mb-4">معلومات إضافية</h3>
        <div className="grid md:grid-cols-2 gap-4 text-sm">
          <div className="bg-gray-50 rounded-lg p-3">
            <p className="font-medium text-gray-700 mb-1">نوع التحليل:</p>
            <p className="text-gray-600">تصنيف صورة + بحث في corpus</p>
          </div>
          <div className="bg-gray-50 rounded-lg p-3">
            <p className="font-medium text-gray-700 mb-1">لغة الإجابة:</p>
            <p className="text-gray-600">اللهجة التونسية</p>
          </div>
          <div className="bg-gray-50 rounded-lg p-3">
            <p className="font-medium text-gray-700 mb-1">مصادر البيانات:</p>
            <p className="text-gray-600">FAO, EPPO, CIHEAM</p>
          </div>
          <div className="bg-gray-50 rounded-lg p-3">
            <p className="font-medium text-gray-700 mb-1">دقة الصوت:</p>
            <p className="text-gray-600">Whisper - Arabic</p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ResultDisplay;
