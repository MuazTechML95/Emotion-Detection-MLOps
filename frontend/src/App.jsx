import { useEffect, useRef, useState } from "react";

// BACKEND ADDRESS - change this only if your backend runs on another port.
// Frontend (React/Vite) runs on 5174, backend (FastAPI) runs on 8000.
// They are separate servers, like the FYP: npm run dev + uvicorn.
const API_BASE = "http://127.0.0.1:8000";

const EMOJI = {
  happiness: "😊",
  sadness: "😢",
  love: "❤️",
  anger: "😡",
  worry: "😟",
  surprise: "😲",
  fun: "😄",
  relief: "😌",
  hate: "😠",
  neutral: "😐",
  enthusiasm: "🤩",
  boredom: "🥱",
  empty: "😶",
};

// Face model has its own 7 classes (separate model, separate tab).
const FACE_EMOJI = {
  angry: "😡",
  disgust: "🤢",
  fear: "😨",
  happy: "😊",
  sad: "😢",
  surprise: "😲",
  neutral: "😐",
};

const EXAMPLES = [
  { label: "😊 Happy", text: "I am so happy today" },
  { label: "😢 Sad", text: "I feel sad and lonely" },
  { label: "❤️ Love", text: "This is amazing, I love it" },
];

function Top3Bars({ top3, barsOn }) {
  return (
    <div>
      {(top3 || []).map((t) => (
        <div className="bar-row" key={t.emotion}>
          <label>
            <span>{t.emotion}</span>
            <span>{(t.probability * 100).toFixed(1)}%</span>
          </label>
          <div className="bar">
            <div
              style={{
                width: barsOn ? `${(t.probability * 100).toFixed(1)}%` : "0%",
              }}
            ></div>
          </div>
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState("text");
  const [text, setText] = useState("I am so happy today");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [backendStatus, setBackendStatus] = useState("checking…");
  const [faceStatus, setFaceStatus] = useState("");
  const [loading, setLoading] = useState(false);
  const [barsOn, setBarsOn] = useState(false);
  const cardRef = useRef(null);

  // Face tab state
  const [faceFile, setFaceFile] = useState(null);
  const [facePreview, setFacePreview] = useState("");
  const [faceResult, setFaceResult] = useState(null);
  const [faceError, setFaceError] = useState("");
  const [faceLoading, setFaceLoading] = useState(false);
  const [faceBarsOn, setFaceBarsOn] = useState(false);

  // Show backend status on page load, so a stopped backend is obvious.
  useEffect(() => {
    (async () => {
      try {
        const r = await fetch(API_BASE + "/health");
        const d = await r.json();
        setBackendStatus(
          d.status === "ok" ? "connected ✓" : "model not loaded"
        );
        setFaceStatus(d.face_model || "");
      } catch (e) {
        setBackendStatus("NOT running — start uvicorn first (see RUN_GUIDE.md)");
      }
    })();
  }, []);

  // Animate the top-3 bars after a new result arrives.
  useEffect(() => {
    if (!result) return;
    setBarsOn(false);
    const t = requestAnimationFrame(() =>
      requestAnimationFrame(() => setBarsOn(true))
    );
    return () => cancelAnimationFrame(t);
  }, [result]);

  useEffect(() => {
    if (!faceResult) return;
    setFaceBarsOn(false);
    const t = requestAnimationFrame(() =>
      requestAnimationFrame(() => setFaceBarsOn(true))
    );
    return () => cancelAnimationFrame(t);
  }, [faceResult]);

  // 3D tilt on mouse move, same as the old static page.
  function handleTilt(e) {
    const card = cardRef.current;
    if (!card) return;
    const r = card.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width - 0.5;
    const y = (e.clientY - r.top) / r.height - 0.5;
    card.style.transform = `rotateY(${x * 10}deg) rotateX(${-y * 10}deg)`;
  }

  function resetTilt() {
    if (cardRef.current) {
      cardRef.current.style.transform = "rotateY(0deg) rotateX(0deg)";
    }
  }

  async function predict(value) {
    const sentence = (value ?? text).trim();
    setError("");
    if (!sentence) {
      setError("Please type a sentence first.");
      return;
    }
    setLoading(true);
    try {
      const res = await fetch(API_BASE + "/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: sentence }),
      });
      if (!res.ok) {
        let detail = "Backend error: " + res.status;
        try {
          const errData = await res.json();
          if (errData.detail) detail = errData.detail;
        } catch (e) {
          /* keep the default detail */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      setResult(data);
    } catch (err) {
      if (err.message && err.message.includes("Failed to fetch")) {
        setError("Could not reach the backend. Is uvicorn still running on port 8000?");
      } else {
        setError(err.message);
      }
    } finally {
      setLoading(false);
    }
  }

  function chooseFacePhoto(e) {
    const f = e.target.files && e.target.files[0];
    setFaceResult(null);
    setFaceError("");
    setFaceFile(f || null);
    setFacePreview(f ? URL.createObjectURL(f) : "");
  }

  async function predictFace() {
    setFaceError("");
    if (!faceFile) {
      setFaceError("Please choose a photo first.");
      return;
    }
    setFaceLoading(true);
    try {
      const form = new FormData();
      form.append("file", faceFile);
      const res = await fetch(API_BASE + "/predict-face", {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        let detail = "Backend error: " + res.status;
        try {
          const errData = await res.json();
          if (errData.detail) detail = errData.detail;
        } catch (e) {
          /* keep the default detail */
        }
        throw new Error(detail);
      }
      const data = await res.json();
      setFaceResult(data);
    } catch (err) {
      if (err.message && err.message.includes("Failed to fetch")) {
        setFaceError("Could not reach the backend. Is uvicorn still running on port 8000?");
      } else {
        setFaceError(err.message);
      }
    } finally {
      setFaceLoading(false);
    }
  }

  return (
    <>
      <div className="bg">
        <div className="orb orb1"></div>
        <div className="orb orb2"></div>
        <div className="orb orb3"></div>
        <div className="orb orb4"></div>
      </div>
      <main className="wrap" onMouseMove={handleTilt} onMouseLeave={resetTilt}>
        <section className="card" ref={cardRef}>
          <h1>
            Emotion <span>Detection</span> ✨
          </h1>
          <p className="sub status">Backend: {backendStatus}</p>
          <div className="tabs">
            <button
              className={tab === "text" ? "tab active" : "tab"}
              onClick={() => setTab("text")}
            >
              ✍️ Text Emotion
            </button>
            <button
              className={tab === "face" ? "tab active" : "tab"}
              onClick={() => setTab("face")}
            >
              📸 Face Emotion
            </button>
          </div>

          {tab === "text" && (
            <>
              <p className="sub">
                Type a sentence. The backend model will predict its emotion,
                live from FastAPI.
              </p>
              <textarea
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="I am so happy today"
              />
              <div className="row">
                <button onClick={() => predict()} disabled={loading}>
                  {loading ? "Predicting…" : "Predict emotion"}
                </button>
                {EXAMPLES.map((ex) => (
                  <button
                    key={ex.label}
                    className="example"
                    onClick={() => {
                      setText(ex.text);
                      predict(ex.text);
                    }}
                  >
                    {ex.label}
                  </button>
                ))}
              </div>
              {error && <p className="error">{error}</p>}
              {result && (
                <div className="result show">
                  <div className="emoji">{EMOJI[result.emotion] || "💭"}</div>
                  <div className="emotion">{result.emotion}</div>
                  <Top3Bars top3={result.top3} barsOn={barsOn} />
                </div>
              )}
              <p className="note">
                Text model: ExtraTrees 20 trees · Accuracy 0.7913 · 13 emotions
              </p>
            </>
          )}

          {tab === "face" && (
            <>
              <p className="sub">
                Upload a photo with one clear face. A separate CNN model,
                trained on RAF-DB, predicts the face emotion. Your photo is
                processed in memory and never saved.
              </p>
              {faceStatus && faceStatus !== "ready" && (
                <p className="error">
                  Face model status: {faceStatus}. The face endpoint needs the
                  trained model in backend/models-face/ and TensorFlow
                  installed (pip install tensorflow-cpu).
                </p>
              )}
              <input
                type="file"
                accept="image/*"
                onChange={chooseFacePhoto}
                className="file-input"
              />
              {facePreview && (
                <img className="face-preview" src={facePreview} alt="Chosen face" />
              )}
              <div className="row">
                <button onClick={predictFace} disabled={faceLoading}>
                  {faceLoading ? "Predicting…" : "Predict face emotion"}
                </button>
              </div>
              {faceError && <p className="error">{faceError}</p>}
              {faceResult && faceResult.emotion && (
                <div className="result show">
                  <div className="emoji">
                    {FACE_EMOJI[faceResult.emotion] || "💭"}
                  </div>
                  <div className="emotion">{faceResult.emotion}</div>
                  <Top3Bars top3={faceResult.top3} barsOn={faceBarsOn} />
                  <p className="note">
                    Detector: {faceResult.detector} · Faces found:{" "}
                    {faceResult.faces_found}
                  </p>
                </div>
              )}
              {faceResult && !faceResult.emotion && (
                <p className="error">{faceResult.message}</p>
              )}
              <p className="note">
                Face model: CNN trained on RAF-DB (2017) · 7 emotions · Test
                accuracy 79.4% · shown separately from the text model on
                purpose
              </p>
            </>
          )}

          <p className="note">
            Educational demo only. Not a medical or psychological diagnosis
            tool.
          </p>
        </section>
      </main>
    </>
  );
}
