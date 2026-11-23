# Backend only

FastAPI backend for Emotion Detection. It does NOT serve the
frontend. The frontend is in `../frontend/` and runs separately.

Run from this folder:

```powershell
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Check: http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs

Model: `models-live/` — ExtraTrees 20 trees, accuracy 0.7913, 34 MB.
