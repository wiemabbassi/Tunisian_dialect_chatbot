import React from 'react';

function App() {
  return (
    <div style={{ padding: '20px', textAlign: 'right', direction: 'rtl' }}>
      <h1 style={{ color: '#2d5016' }}>مساعد الزيتون</h1>
      <p>Assistant vocal oléicole en darija</p>
      
      <div style={{ marginTop: '30px', padding: '20px', border: '1px solid #ddd', borderRadius: '8px' }}>
        <h2>Test de Connexion</h2>
        <button 
          onClick={() => fetch('http://localhost:8000/health')
            .then(res => res.json())
            .then(data => alert('Backend connecté: ' + JSON.stringify(data)))
            .catch(err => alert('Erreur de connexion: ' + err.message))
          }
          style={{ 
            padding: '10px 20px', 
            backgroundColor: '#2d5016', 
            color: 'white', 
            border: 'none', 
            borderRadius: '5px',
            cursor: 'pointer'
          }}
        >
          Tester la connexion API
        </button>
      </div>
      
      <div style={{ marginTop: '20px' }}>
        <h3>Statut du système:</h3>
        <ul>
          <li>✅ Backend API: http://localhost:8000</li>
          <li>✅ Frontend: React</li>
          <li>✅ Architecture: FastAPI + React</li>
        </ul>
      </div>
    </div>
  );
}

export default App;
