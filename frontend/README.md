# Frontend — React (Vite)

React frontend for Emotion Detection. It runs with
`npm run dev`, the same way as the FYP frontend.
It has NO model of its own — it calls the FastAPI backend.

Run from this folder (first time only, install once):

```powershell
npm install
npm run dev
```

Open: http://127.0.0.1:5174

The dev server port is 5174 (set in vite.config.js),
NOT 5173 — 5173 is used by the TilawatQari frontend.

Backend must be running separately on port 8000,
see ../RUN_GUIDE.md. If the page says
"Backend: NOT running", start the backend first.

Files:
- index.html — page shell, loads src/main.jsx
- src/main.jsx — React entry point
- src/App.jsx — the whole page: 3D tilt card, orbs,
  textarea, examples, predict call, top-3 bars
- src/styles.css — all styling (same 3D design as before)
- vite.config.js — dev server host + port 5174
