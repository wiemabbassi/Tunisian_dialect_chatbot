import React from 'react';
import { Leaf, Mic, Camera } from 'lucide-react';

const Header = () => {
  return (
    <header className="bg-green-800 text-white shadow-lg">
      <div className="container mx-auto px-4 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-reverse space-x-3">
            <Leaf className="w-8 h-8 text-green-300" />
            <div>
              <h1 className="text-xl font-bold">مساعد الزيتون</h1>
              <p className="text-sm text-green-200">استشارتك الزراعية الصوتية</p>
            </div>
          </div>
          
          <div className="flex items-center space-x-reverse space-x-4">
            <div className="flex items-center space-x-reverse space-x-2">
              <Camera className="w-5 h-5" />
              <span className="text-sm">كاميرا</span>
            </div>
            <div className="flex items-center space-x-reverse space-x-2">
              <Mic className="w-5 h-5" />
              <span className="text-sm">صوت</span>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
};

export default Header;
