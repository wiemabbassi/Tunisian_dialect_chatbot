import React from 'react';

const LoadingSpinner = ({ message = "جارٍ المعالجة..." }) => {
  return (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
      <div className="bg-white rounded-lg p-8 max-w-sm mx-4 text-center">
        <div className="flex justify-center mb-4">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-green-600"></div>
        </div>
        <p className="text-gray-800 font-medium">{message}</p>
        <p className="text-gray-600 text-sm mt-2">يرجى الانتظار...</p>
      </div>
    </div>
  );
};

export default LoadingSpinner;
