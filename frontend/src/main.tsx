import React from 'react';
import ReactDOM from 'react-dom/client';
//
// Self-hosted type: IBM Plex Sans for prose, Plex Mono for every figure.
// Bundled by Vite from @fontsource, so the deployed site still makes no
// third-party request -- "recorded engine runs, no backend required" stays
// true even for the fonts. The CSS previously asked for 'JetBrains Mono' in
// nineteen places while zero webfonts were loaded, so every number rendered
// in whatever the operating system fell back to.
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-sans/600.css';
import '@fontsource/ibm-plex-sans/700.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import '@fontsource/ibm-plex-mono/600.css';
import App from './App';
import './App.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
