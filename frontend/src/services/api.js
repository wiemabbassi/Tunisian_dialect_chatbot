import axios from 'axios';

// Configuration du client API
const apiClient = axios.create({
  baseURL: process.env.REACT_APP_API_URL || 'http://localhost:8000',
  timeout: 30000, // 30 secondes timeout
  headers: {
    'Content-Type': 'application/json',
  },
});

// Intercepteur pour les requêtes
apiClient.interceptors.request.use(
  (config) => {
    console.log(`API Request: ${config.method?.toUpperCase()} ${config.url}`);
    return config;
  },
  (error) => {
    console.error('API Request Error:', error);
    return Promise.reject(error);
  }
);

// Intercepteur pour les réponses
apiClient.interceptors.response.use(
  (response) => {
    console.log(`API Response: ${response.status} ${response.config.url}`);
    return response;
  },
  (error) => {
    console.error('API Response Error:', error);
    
    if (error.response) {
      // Erreur serveur
      console.error('Server Error:', error.response.status, error.response.data);
    } else if (error.request) {
      // Erreur réseau
      console.error('Network Error:', error.request);
    } else {
      // Erreur configuration
      console.error('Config Error:', error.message);
    }
    
    return Promise.reject(error);
  }
);

// Services API
export const visionAPI = {
  classifyImage: (formData) => apiClient.post('/api/vision/classify', formData, {
    headers: { 'Content-Type': 'multipart/form-data' }
  }),
  
  getModelStatus: () => apiClient.get('/api/vision/model/status'),
  
  loadModel: (modelPath) => apiClient.post('/api/vision/model/load', { model_path: modelPath }),
};

export const asrAPI = {
  transcribeAudio: (formData, language = 'ar') => apiClient.post('/api/asr/transcribe', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    params: { language }
  }),
  
  getModelStatus: () => apiClient.get('/api/asr/model/status'),
  
  loadModel: (modelSize = 'base') => apiClient.post('/api/asr/model/load', { model_size: modelSize }),
};

export const ragAPI = {
  searchCorpus: (query) => apiClient.post('/api/rag/search', query),
  
  generateAnswer: (query) => apiClient.post('/api/rag/answer', query),
  
  getStatus: () => apiClient.get('/api/rag/status'),
  
  buildIndex: (corpusPath) => apiClient.post('/api/rag/index/build', { corpus_path: corpusPath }),
};

export const ttsAPI = {
  synthesizeSpeech: (request) => apiClient.post('/api/tts/synthesize', request),
  
  getVoices: () => apiClient.get('/api/tts/voices'),
  
  demo: () => apiClient.post('/api/tts/demo'),
  
  synthesizeAnswer: (text, language = 'ar') => apiClient.post('/api/tts/answer', { text, language }),
};

export const healthAPI = {
  checkHealth: () => apiClient.get('/health'),
};

export default apiClient;
export { apiClient };
