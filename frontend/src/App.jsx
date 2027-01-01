import { useEffect, useRef, useState } from "react";

// Rudy local POC page: live webcam expression labels + chat side by side.
// Continuous analysis: a downscaled frame is posted about once a second
// (frame skipping keeps CPU use sane); the server-side TriggerTracker
// requires an expression to hold ~5s and enforces a cooldown before Rudy
// checks in. Frames are analyzed locally by the backend and never saved.

const FRAME_INTERVAL_MS = 1000;
const FRAME_WIDTH = 320;

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Request failed");
  }
  return data;
}

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export default function App() {
  const [authed, setAuthed] = useState(false);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [status, setStatus] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [watching, setWatching] = useState(false);
  const [contextText, setContextText] = useState("");
  const [contextKind, setContextKind] = useState("memories");
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const busyRef = useRef(false);

  async function loadMessages() {
    setMessages(await api("/api/messages"));
  }

  useEffect(() => {
    loadMessages()
      .then(() => setAuthed(true))
      .catch(() => setAuthed(false));
  }, []);

  async function auth(action) {
    try {
      await api(`/api/${action}`, json({ username, password }));
      setPassword("");
      setAuthed(true);
      await loadMessages();
      setStatus("");
    } catch (error) {
      setStatus(error.message);
    }
  }

  function stopWatching() {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setWatching(false);
  }

  async function analyzeFrame(manual = false) {
    const video = videoRef.current;
    if (!video || !video.videoWidth || busyRef.current) return;
    busyRef.current = true;
    try {
      const canvas = document.createElement("canvas");
      canvas.width = FRAME_WIDTH;
      canvas.height = Math.round((video.videoHeight / video.videoWidth) * FRAME_WIDTH);
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.8));
      if (!blob) return;
      const result = await api(`/api/expression${manual ? "?manual=true" : ""}`, {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: blob,
      });
      setPrediction(result);
      if (result.response) await loadMessages();
    } catch (error) {
      setStatus(error.message);
      if (!manual) stopWatching();
    } finally {
      busyRef.current = false;
    }
  }

  async function startWatching() {
    try {
      stopWatching();
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      setWatching(true);
      setStatus("Rudy is watching expressions. Frames are analyzed locally and never saved.");
      timerRef.current = setInterval(() => analyzeFrame(false), FRAME_INTERVAL_MS);
    } catch (error) {
      setStatus(error.message);
    }
  }

  async function sendChat(event) {
    event.preventDefault();
    try {
      await api("/api/chat", json({ content: draft }));
      setDraft("");
      await loadMessages();
    } catch (error) {
      setStatus(error.message);
    }
  }

  async function saveContext(event) {
    event.preventDefault();
    try {
      await api(`/api/context/${contextKind}`, json({ content: contextText }));
      setContextText("");
      setStatus("Saved. Rudy will include it in his context.");
    } catch (error) {
      setStatus(error.message);
    }
  }

  if (!authed) {
    return (
      <main style={{ fontFamily: "system-ui", maxWidth: 480, margin: "2rem auto", padding: "0 1rem" }}>
        <h1>Rudy</h1>
        <p role="status">{status}</p>
        <h2>Sign in or register</h2>
        <label>Username <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" /></label>
        <br />
        <label>Password <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" /></label>
        <br />
        <button onClick={() => auth("login")}>Sign in</button>{" "}
        <button onClick={() => auth("register")}>Register</button>
        <p>Use at least 12 characters for your password.</p>
      </main>
    );
  }

  return (
    <main style={{ fontFamily: "system-ui", maxWidth: 1100, margin: "2rem auto", padding: "0 1rem" }}>
      <h1>Rudy</h1>
      <p role="status">{status}</p>
      <button onClick={async () => { stopWatching(); await api("/api/logout", { method: "POST" }); setAuthed(false); }}>
        Sign out
      </button>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "2rem", alignItems: "start" }}>
        <section>
          <h2>Expression watch</h2>
          <p>
            Camera access is optional and opt-in. While watching, a small frame is
            analyzed about once a second on this machine; images are never saved
            or sent to OpenAI — only expression numbers are stored. Predictions
            may be inaccurate and are not a diagnosis.
          </p>
          <video ref={videoRef} autoPlay playsInline muted style={{ width: "100%", background: "#111" }} />
          <p aria-live="polite">
            {prediction
              ? `Prediction: ${prediction.expression} (${Math.round(prediction.confidence * 100)}%)` +
                (prediction.triggered ? " — Rudy checked in." : "")
              : "No prediction yet."}
          </p>
          {!watching
            ? <button onClick={startWatching}>Start watching</button>
            : <button onClick={stopWatching}>Stop watching</button>}{" "}
          <button onClick={() => analyzeFrame(true)} disabled={!watching}>
            Check expression now
          </button>
          <h2>Personal context</h2>
          <p>Saved memories and skills are included in Rudy's context.</p>
          <form onSubmit={saveContext}>
            <input value={contextText} onChange={(e) => setContextText(e.target.value)} maxLength={2000} required aria-label="Memory or skill" />
            <select value={contextKind} onChange={(e) => setContextKind(e.target.value)} aria-label="Context type">
              <option value="memories">Memory</option>
              <option value="skills">Skill</option>
            </select>
            <button>Save</button>
          </form>
        </section>
        <section>
          <h2>Chat with Rudy</h2>
          <div aria-live="polite" style={{ minHeight: "8rem", maxHeight: "28rem", overflow: "auto", border: "1px solid #ccc", padding: ".5rem" }}>
            {messages.map((m, i) => (
              <p key={i} style={{ whiteSpace: "pre-wrap" }}>
                <strong>{m.role === "assistant" ? "Rudy" : "You"}:</strong> {m.content}
              </p>
            ))}
          </div>
          <form onSubmit={sendChat}>
            <input value={draft} onChange={(e) => setDraft(e.target.value)} maxLength={2000} required aria-label="Message" />
            <button>Send</button>
          </form>
        </section>
      </div>
    </main>
  );
}
