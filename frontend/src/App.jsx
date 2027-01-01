import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Pet from "./Pet.jsx";

// Rudy — a warm little companion who watches your expressions (locally)
// and checks in when one sticks around.
//
// Camera behaviour: it starts ONCE, automatically, right after sign-in —
// one permission prompt at the beginning, then it just stays on. The only
// control is a small pause/resume. Frames are downscaled and analyzed
// about once a second by the local backend; images are never saved or
// sent to OpenAI, only expression numbers are stored. The server-side
// TriggerTracker requires an expression to hold ~5s and enforces a
// cooldown before Rudy checks in.

const FRAME_INTERVAL_MS = 1000;
const FRAME_WIDTH = 320;
const MOOD_REFRESH_MS = 20000;

const EXPRESSION_META = {
  happy: { color: "#5f7d5a", note: "something's landing well" },
  happiness: { color: "#5f7d5a", note: "something's landing well" },
  sad: { color: "#5b7fa6", note: "a heavier moment" },
  sadness: { color: "#5b7fa6", note: "a heavier moment" },
  angry: { color: "#c2482e", note: "frustration in the room" },
  anger: { color: "#c2482e", note: "frustration in the room" },
  fear: { color: "#8a5fa0", note: "something feels uncertain" },
  disgust: { color: "#7d7a3a", note: "that one didn't sit right" },
  surprise: { color: "#c98a2b", note: "caught off guard" },
  neutral: { color: "#a08b74", note: "steady, just being" },
};
const metaFor = (expression) =>
  EXPRESSION_META[(expression || "").toLowerCase()] || { color: "#a08b74", note: "" };

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(
      typeof data.detail === "string" ? data.detail : "Request failed",
    );
    error.status = response.status;
    throw error;
  }
  return data;
}

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

function captureFrame(video) {
  if (!video || !video.videoWidth) return null;
  const canvas = document.createElement("canvas");
  canvas.width = FRAME_WIDTH;
  canvas.height = Math.round((video.videoHeight / video.videoWidth) * FRAME_WIDTH);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function RudyFace({ size = "" }) {
  return (
    <div className={`rudy-face ${size}`} aria-hidden="true">
      <span className="eye left" />
      <span className="eye right" />
      <span className="smile" />
    </div>
  );
}

export default function App() {
  const [session, setSession] = useState("checking"); // checking | in | out
  const [authMode, setAuthMode] = useState("login");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState("");

  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState("");
  const [checkIns, setCheckIns] = useState(() => new Set());

  // camera: idle | starting | live | paused | denied | unavailable
  const [camera, setCamera] = useState("idle");
  const [cameraNotice, setCameraNotice] = useState("");
  const [display, setDisplay] = useState(null); // smoothed {expression, confidence}
  const [lastCheckIn, setLastCheckIn] = useState(null);
  const [mood, setMood] = useState([]);

  const [contextText, setContextText] = useState("");
  const [contextKind, setContextKind] = useState("memories");
  const [contextStatus, setContextStatus] = useState("");
  const [saved, setSaved] = useState({ memories: [], skills: [] });
  const [replyNotes, setReplyNotes] = useState(() => new Map());

  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const busyRef = useRef(false);
  const cameraStartedRef = useRef(false);
  const errorStreakRef = useRef(0);
  const smoothRef = useRef({ expression: null, confidence: 0, candidate: null, candidateCount: 0 });
  const messagesEndRef = useRef(null);
  const composerRef = useRef(null);

  const loadMessages = useCallback(async () => {
    setMessages(await api("/api/messages"));
  }, []);

  const loadMood = useCallback(async () => {
    try {
      setMood(await api("/api/mood"));
    } catch {
      /* mood strip is decorative; never block the page on it */
    }
  }, []);

  const loadMemories = useCallback(async () => {
    try {
      setSaved(await api("/api/context"));
    } catch {
      /* the list is secondary; never block the page on it */
    }
  }, []);

  // ---- session ------------------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        await loadMessages();
        if (!cancelled) {
          setSession("in");
          loadMood();
        }
      } catch {
        if (!cancelled) setSession("out");
      }
    })();
    return () => { cancelled = true; };
  }, [loadMessages, loadMood]);

  async function auth(event) {
    event.preventDefault();
    setAuthBusy(true);
    setAuthError("");
    try {
      await api(`/api/${authMode}`, json({ username: username.trim(), password }));
      setPassword("");
      await loadMessages();
      setSession("in");
      loadMood();
    } catch (error) {
      setAuthError(error.message);
    } finally {
      setAuthBusy(false);
    }
  }

  // ---- camera -------------------------------------------------------------
  const stopStream = useCallback(() => {
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  const analyzeFrame = useCallback(async (manual = false) => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || busyRef.current) return;
    busyRef.current = true;
    try {
      const canvas = captureFrame(video);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.8));
      if (!blob) return;
      const result = await api(`/api/expression${manual ? "?manual=true" : ""}`, {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: blob,
      });
      errorStreakRef.current = 0;
      setCameraNotice("");

      // Smooth the overlay so it reads like a mood, not a slot machine:
      // confidence is an EMA, and the label only changes after the new
      // expression shows up twice in a row (or once, very confidently).
      const s = smoothRef.current;
      if (!s.expression || result.expression === s.expression) {
        s.expression = result.expression;
        s.candidate = null;
        s.candidateCount = 0;
        s.confidence = s.confidence
          ? s.confidence * 0.55 + result.confidence * 0.45
          : result.confidence;
      } else if (result.confidence >= 0.8) {
        s.expression = result.expression;
        s.confidence = result.confidence;
        s.candidate = null;
        s.candidateCount = 0;
      } else {
        if (s.candidate === result.expression) s.candidateCount += 1;
        else { s.candidate = result.expression; s.candidateCount = 1; }
        if (s.candidateCount >= 2) {
          s.expression = result.expression;
          s.confidence = result.confidence;
          s.candidate = null;
          s.candidateCount = 0;
        }
      }
      setDisplay({ expression: s.expression, confidence: s.confidence });

      if (result.triggered && result.response) {
        setCheckIns((prev) => new Set(prev).add(result.response));
        setLastCheckIn({ expression: result.expression, at: new Date() });
        await loadMessages();
        loadMood();
      }
    } catch (error) {
      if (error.status === 401) {
        stopStream();
        cameraStartedRef.current = false;
        setCamera("idle");
        setSession("out");
        return;
      }
      // A hiccup (weights downloading, backend busy) shouldn't kill the
      // camera. Keep watching; only speak up if it keeps failing.
      errorStreakRef.current += 1;
      if (manual || errorStreakRef.current >= 3) {
        setCameraNotice(
          `Rudy couldn't read that frame (${error.message}). ` +
          "He'll keep trying — chat still works.",
        );
      }
    } finally {
      busyRef.current = false;
    }
  }, [loadMessages, loadMood, stopStream]);

  const startCamera = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamera("unavailable");
      return;
    }
    setCamera("starting");
    setCameraNotice("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }
      setCamera("live");
      if (timerRef.current) clearInterval(timerRef.current);
      timerRef.current = setInterval(() => analyzeFrame(false), FRAME_INTERVAL_MS);
      analyzeFrame(false);
    } catch (error) {
      if (error.name === "NotAllowedError" || error.name === "SecurityError") {
        setCamera("denied");
      } else if (error.name === "NotFoundError" || error.name === "OverconstrainedError") {
        setCamera("unavailable");
      } else {
        setCamera("denied");
        setCameraNotice(error.message);
      }
    }
  }, [analyzeFrame]);

  // Start once, automatically, right after sign-in. One permission prompt
  // at the beginning — after that Rudy just stays with you.
  useEffect(() => {
    if (session === "in" && !cameraStartedRef.current) {
      cameraStartedRef.current = true;
      startCamera();
    }
  }, [session, startCamera]);

  useEffect(() => {
    if (session === "in") loadMemories();
  }, [session, loadMemories]);

  // If the <video> mounts after the stream arrived, attach it then.
  useEffect(() => {
    if (camera === "live" && videoRef.current && streamRef.current &&
        videoRef.current.srcObject !== streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [camera]);

  useEffect(() => () => stopStream(), [stopStream]);

  function pauseCamera() {
    stopStream();
    setCamera("paused");
  }

  async function signOut() {
    stopStream();
    cameraStartedRef.current = false;
    setCamera("idle");
    setDisplay(null);
    smoothRef.current = { expression: null, confidence: 0, candidate: null, candidateCount: 0 };
    try { await api("/api/logout", { method: "POST" }); } catch { /* already out */ }
    setMessages([]);
    setMood([]);
    setSaved({ memories: [], skills: [] });
    setReplyNotes(new Map());
    setSession("out");
  }

  // ---- mood strip -----------------------------------------------------------
  useEffect(() => {
    if (session !== "in") return undefined;
    const id = setInterval(loadMood, MOOD_REFRESH_MS);
    return () => clearInterval(id);
  }, [session, loadMood]);

  const moodSummary = useMemo(() => {
    const counts = {};
    for (const event of mood) {
      const key = (event.expression || "unknown").toLowerCase();
      counts[key] = (counts[key] || 0) + 1;
    }
    return Object.entries(counts).sort((a, b) => b[1] - a[1]);
  }, [mood]);

  // ---- chat -----------------------------------------------------------------
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, sending]);

  async function sendChat(event) {
    event.preventDefault();
    const content = draft.trim();
    if (!content || sending) return;
    setSending(true);
    setChatError("");
    setDraft("");
    setMessages((prev) => [...prev, { role: "user", content, pending: true }]);
    try {
      // Only attach a frame while the camera is live; Rudy decides whether to look.
      const canvas = streamRef.current ? captureFrame(videoRef.current) : null;
      const frame = canvas ? canvas.toDataURL("image/jpeg", 0.8).split(",")[1] : null;
      const result = await api("/api/chat", json({ content, frame }));
      if (result.actions.length) {
        setReplyNotes((prev) => new Map(prev).set(result.response, result.actions));
        loadMemories();
      }
      await loadMessages();
    } catch (error) {
      setChatError(`That didn't go through (${error.message}). Your message is back in the box.`);
      setDraft(content);
      await loadMessages().catch(() => {});
    } finally {
      setSending(false);
      composerRef.current?.focus();
    }
  }

  async function saveContext(event) {
    event.preventDefault();
    setContextStatus("");
    try {
      await api(`/api/context/${contextKind}`, json({ content: contextText.trim() }));
      setContextText("");
      loadMemories();
      setContextStatus(
        contextKind === "memories"
          ? "Saved. Rudy will remember that."
          : "Saved. Rudy will keep that skill in mind.",
      );
    } catch (error) {
      setContextStatus(error.message);
    }
  }

  async function forget(kind, id) {
    try {
      await api(`/api/context/${kind}/${id}`, { method: "DELETE" });
      await loadMemories();
    } catch (error) {
      setContextStatus(error.message);
    }
  }

  // ---- screens --------------------------------------------------------------
  if (session === "checking") {
    return (
      <div className="session-loading" role="status">
        <RudyFace size="large" />
        <div className="spinner" aria-hidden="true" />
        <p>Waking Rudy up…</p>
      </div>
    );
  }

  if (session === "out") {
    return (
      <div className="auth-wrap">
        <main className="auth-card">
          <RudyFace size="large" />
          <h1>Rudy</h1>
          <p className="tagline">
            A small companion who sits with you, notices how your face is
            doing, and checks in when something sticks around.
          </p>
          <div className="auth-tabs" role="tablist" aria-label="Sign in or create account">
            <button type="button" role="tab" aria-selected={authMode === "login"}
              className={authMode === "login" ? "active" : ""}
              onClick={() => { setAuthMode("login"); setAuthError(""); }}>
              Sign in
            </button>
            <button type="button" role="tab" aria-selected={authMode === "register"}
              className={authMode === "register" ? "active" : ""}
              onClick={() => { setAuthMode("register"); setAuthError(""); }}>
              Create account
            </button>
          </div>
          {authError && <div className="notice error" role="alert">{authError}</div>}
          <form className="auth-form" onSubmit={auth}>
            <div className="field">
              <label htmlFor="username">Username</label>
              <input id="username" value={username} required minLength={3} maxLength={32}
                pattern="[A-Za-z0-9_]+" autoComplete="username" autoFocus
                placeholder="goblinita"
                onChange={(e) => setUsername(e.target.value)} />
            </div>
            <div className="field">
              <label htmlFor="password">Password</label>
              <input id="password" type="password" value={password} required
                minLength={12} maxLength={128}
                autoComplete={authMode === "register" ? "new-password" : "current-password"}
                placeholder="At least 12 characters"
                onChange={(e) => setPassword(e.target.value)} />
              {authMode === "register" && (
                <span className="hint">12+ characters. This account lives only on this machine.</span>
              )}
            </div>
            <button className="btn btn-primary" disabled={authBusy}>
              {authBusy ? "One moment…" : authMode === "login" ? "Come sit with Rudy" : "Meet Rudy"}
            </button>
          </form>
          <p className="auth-foot">
            Right after you sign in, Rudy will ask for camera access once.
            Frames are analyzed on this machine and never saved — only
            expression numbers are kept.
          </p>
        </main>
      </div>
    );
  }

  const cameraPill = {
    live: ["live", "Rudy is with you"],
    starting: ["", "Opening the camera…"],
    paused: ["paused", "Camera paused"],
    denied: ["denied", "Camera blocked"],
    unavailable: ["denied", "No camera found"],
    idle: ["", "Camera off"],
  }[camera];

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <RudyFace />
          <div>
            <h1>Rudy</h1>
            <p>Here, noticing, not diagnosing.</p>
          </div>
        </div>
        <div className="spacer" />
        <span className={`pill ${cameraPill[0]}`} role="status">
          <span className="dot" aria-hidden="true" />
          {cameraPill[1]}
        </span>
        <button className="btn btn-ghost btn-small" onClick={signOut}>Sign out</button>
      </header>

      <div className="layout">
        <div className="column">
          <section className="card" aria-label="Camera and live expression">
            <h2>Just being here</h2>
            <p className="sub">
              Rudy glances about once a second. If an expression holds for a
              few seconds, he'll gently check in — then give you space.
            </p>

            {cameraNotice && <div className="notice warn" role="status">{cameraNotice}</div>}
            {lastCheckIn && (
              <div className="notice good" role="status">
                Rudy noticed <strong>&nbsp;{lastCheckIn.expression}&nbsp;</strong> sticking
                around and checked in — it's in the chat.
              </div>
            )}

            <div className="camera-frame">
              <video ref={videoRef} autoPlay playsInline muted
                aria-label="Your camera preview" />
              <div className="vignette" aria-hidden="true" />

              {camera === "starting" && (
                <div className="camera-placeholder">
                  <div className="spinner" aria-hidden="true" />
                  <p className="title">Opening your camera…</p>
                  <p>Your browser may ask once. After that, Rudy just stays.</p>
                </div>
              )}
              {camera === "denied" && (
                <div className="camera-placeholder">
                  <RudyFace size="large" />
                  <p className="title">Rudy can't see you yet</p>
                  <p>
                    Camera access was blocked. Allow it in your browser's site
                    settings, then try again — or just chat; that works fine
                    without a camera.
                  </p>
                  <button className="btn btn-primary" onClick={startCamera}>
                    Try the camera again
                  </button>
                </div>
              )}
              {camera === "unavailable" && (
                <div className="camera-placeholder">
                  <RudyFace size="large" />
                  <p className="title">No camera found</p>
                  <p>
                    Rudy couldn't find a camera on this device. Chat still
                    works — plug one in and try again whenever.
                  </p>
                  <button className="btn btn-primary" onClick={startCamera}>
                    Look again
                  </button>
                </div>
              )}
              {camera === "paused" && (
                <div className="camera-placeholder">
                  <RudyFace size="large" />
                  <p className="title">Paused</p>
                  <p>The camera is off and Rudy isn't watching. Resume whenever you're ready.</p>
                  <button className="btn btn-primary" onClick={startCamera}>
                    Resume
                  </button>
                </div>
              )}

              {/* Mote lives in the corner of the camera view and mirrors
                  your mood programatically — detector numbers only. */}
              <div className="pet-corner">
                <Pet
                  expression={display?.expression}
                  confidence={display?.confidence}
                  active={camera === "live" && Boolean(display)}
                />
              </div>

              {camera === "live" && (
                <div className="expression-overlay">
                  <div className="expression-chip">
                    {display ? (
                      <>
                        <div className="label-row">
                          <span className="swatch"
                            style={{ background: metaFor(display.expression).color }} />
                          <span className="label">{display.expression}</span>
                        </div>
                        <div className="hint">
                          {metaFor(display.expression).note || "Rudy's best guess, not a diagnosis"}
                        </div>
                      </>
                    ) : (
                      <>
                        <div className="label-row">
                          <span className="label">Looking…</span>
                        </div>
                        <div className="hint">First read takes a second or two.</div>
                      </>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="camera-controls">
              {camera === "live" && (
                <>
                  <button className="btn btn-ghost btn-small" onClick={pauseCamera}>
                    Pause camera
                  </button>
                  <button className="btn btn-ghost btn-small" onClick={() => analyzeFrame(true)}>
                    Check my expression now
                  </button>
                </>
              )}
              <div className="spacer" />
              <span className="pill" title="Images are analyzed locally and discarded">
                🔒 frames never saved
              </span>
            </div>

            <p className="privacy-note">
              A small frame is analyzed about once a second on this machine,
              and Rudy may glance at one while you chat. Images are never saved
              or sent to OpenAI — only expression labels and numbers.
              Predictions can be wrong; Rudy knows that.
            </p>
          </section>

          <details className="card settings">
            <summary>Lately, in expressions</summary>
            <div className="settings-body">
              <p className="sub">
                Your most recent reads, oldest to newest. Taller means Rudy was
                surer; outlined bars are check-in moments.
              </p>
              <div className="mood-strip">
                {mood.length === 0 ? (
                  <p className="mood-empty">
                    Nothing yet — once the camera has watched a little, your
                    expression trail will grow here.
                  </p>
                ) : (
                  mood.slice(-56).map((event, i) => (
                    <div key={i}
                      className={`mood-bar${event.triggered ? " triggered" : ""}`}
                      title={`${event.expression} · ${Math.round((event.confidence || 0) * 100)}%${event.triggered ? " · check-in moment" : ""}`}
                      style={{
                        height: `${Math.max(12, Math.round((event.confidence || 0) * 100))}%`,
                        background: metaFor(event.expression).color,
                      }} />
                  ))
                )}
              </div>
              {moodSummary.length > 0 && (
                <div className="mood-legend">
                  {moodSummary.map(([expression, count]) => (
                    <span className="item" key={expression}>
                      <span className="swatch" style={{ background: metaFor(expression).color }} />
                      {expression} · {count}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </details>

          <details className="card settings">
            <summary>What Rudy remembers</summary>
            <div className="settings-body">
              <p className="sub">
                Rudy saves things you tell him, and you can add your own. Delete
                anything you would rather he forgot.
              </p>
              {contextStatus && (
                <div className={`notice ${contextStatus.startsWith("Saved") ? "good" : "error"}`}
                  role="status">{contextStatus}</div>
              )}
              <form className="context-form" onSubmit={saveContext}>
                <div className="field">
                  <label htmlFor="context-text">Memory or skill</label>
                  <textarea id="context-text" rows={3} required maxLength={2000}
                    value={contextText}
                    placeholder="e.g. Work has been mostly coordination lately; I miss real engineering."
                    onChange={(e) => setContextText(e.target.value)} />
                </div>
                <div className="row">
                  <div className="field" style={{ flex: "0 1 200px" }}>
                    <label htmlFor="context-kind">Kind</label>
                    <select id="context-kind" value={contextKind}
                      onChange={(e) => setContextKind(e.target.value)}>
                      <option value="memories">Memory</option>
                      <option value="skills">Skill</option>
                    </select>
                  </div>
                  <button className="btn btn-plum" style={{ alignSelf: "flex-end" }}>
                    Save for Rudy
                  </button>
                </div>
              </form>
              <ul className="memory-list">
                {["memories", "skills"].flatMap((kind) =>
                  saved[kind].map((entry) => (
                    <li key={`${kind}-${entry.id}`}>
                      <span>{kind === "skills" ? "Skill: " : ""}{entry.content}</span>
                      <button type="button" className="btn btn-ghost btn-small"
                        onClick={() => forget(kind, entry.id)}>
                        Forget
                      </button>
                    </li>
                  )),
                )}
              </ul>
            </div>
          </details>
        </div>

        <section className="card chat-card" aria-label="Chat with Rudy">
          <div className="chat-head">
            <RudyFace size="small" />
            <div>
              <h2>Talk with Rudy</h2>
              <p className="sub">He remembers your chats, moods, and what you save for him.</p>
            </div>
          </div>

          <div className="messages" aria-live="polite">
            {messages.length === 0 && !sending ? (
              <div className="chat-empty">
                <RudyFace />
                <p>
                  No conversation yet.<br />
                  Say hi, or just let your face do the talking —
                  if something sticks around, Rudy will ask about it.
                </p>
              </div>
            ) : (
              messages.map((m, i) => {
                const mine = m.role !== "assistant";
                const isCheckIn = !mine && checkIns.has(m.content);
                return (
                  <div key={i}
                    className={`msg-row ${mine ? "mine" : "theirs"}${isCheckIn ? " checkin" : ""}`}>
                    {!mine && (
                      <div className="avatar-slot"><RudyFace size="small" /></div>
                    )}
                    <div className={`bubble${m.pending ? " pending" : ""}`}>
                      {isCheckIn && (
                        <div className="checkin-tag">✦ Rudy noticed something</div>
                      )}
                      {m.content}
                      {!mine && replyNotes.has(m.content) && (
                        <div className="bubble-note">{replyNotes.get(m.content).join(" · ")}</div>
                      )}
                    </div>
                  </div>
                );
              })
            )}
            {sending && (
              <div className="msg-row theirs" aria-label="Rudy is thinking">
                <div className="avatar-slot"><RudyFace size="small" /></div>
                <div className="bubble typing" aria-hidden="true">
                  <span /><span /><span />
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {chatError && (
            <div className="notice error" role="alert" style={{ margin: "0 18px" }}>
              {chatError}
            </div>
          )}

          <form className="composer" onSubmit={sendChat}>
            <textarea ref={composerRef} rows={1} required maxLength={2000}
              value={draft} aria-label="Message Rudy"
              placeholder="Tell Rudy what's going on…"
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  e.currentTarget.form?.requestSubmit();
                }
              }} />
            <button className="btn btn-primary" disabled={sending || !draft.trim()}>
              {sending ? "Sending…" : "Send"}
            </button>
          </form>
        </section>
      </div>
    </div>
  );
}
