import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Pet from "./Pet.jsx";

// Rudy — a warm little companion who watches your expressions (locally)
// and checks in when one sticks around.
//
// Camera behaviour: it starts ONCE, automatically, right after sign-in —
// one permission prompt at the beginning, then it just stays on. The only
// control is a small pause/resume. Frames are analyzed every ~400ms
// (busy-guarded) by the local backend; images are never saved or sent
// to OpenAI, only expression numbers are stored. Display smoothing is
// an EMA over the full probability vector — the label follows the
// smoothed argmax immediately, no hysteresis delay. Server trigger is
// probability-mass scoring (~1.2s strong), one check-in per episode,
// agent runs in background so the camera never pauses.

const FRAME_INTERVAL_MS = 400;
const FRAME_WIDTH = 512; // enough pixels for a real face crop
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

  const [replyNotes, setReplyNotes] = useState(() => new Map());

  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const busyRef = useRef(false);
  const cameraStartedRef = useRef(false);
  const cameraStartingRef = useRef(false);
  const errorStreakRef = useRef(0);
  const smoothRef = useRef({ probs: null });
  const [moment, setMoment] = useState(null);
  const checkinPollRef = useRef(null);
  const messagesEndRef = useRef(null);
  const messagesRef = useRef([]);
  useEffect(() => { messagesRef.current = messages; }, [messages]);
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
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.72));
      if (!blob) return;
      const result = await api(`/api/expression${manual ? "?manual=true" : ""}`, {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: blob,
      });
      errorStreakRef.current = 0;
      setCameraNotice("");
      if (result.face_found === false) {
        smoothRef.current = { probs: null };
        setDisplay({ expression: "no face", confidence: 0, top3: [], faceFound: false });
        return;
      }
      // Instant display: EMA over the FULL probability vector (alpha
      // 0.55/read at ~400ms), label = smoothed argmax right now.
      const raw = result.probabilities || {};
      const prev = smoothRef.current.probs;
      const probs = {};
      for (const [name, value] of Object.entries(raw)) {
        probs[name] = prev ? prev[name] * 0.45 + value * 0.55 : value;
      }
      smoothRef.current = { probs };
      const ranked = Object.entries(probs).sort((a, b) => b[1] - a[1]);
      const [expression, confidence] = ranked[0] || [result.expression, result.confidence];
      setDisplay({
        expression, confidence, faceFound: true,
        top3: ranked.slice(0, 3).map(([name, value]) => ({ expression: name, confidence: value })),
        streak: result.timeline?.current_streak_seconds,
        inferenceMs: result.inference_ms,
      });
      if (result.triggered && result.moment) {
        // Pause the moment: frozen data chip + thumbnail kept only in
        // browser memory (never uploaded/stored). Camera keeps going.
        setMoment({ ...result.moment, thumb: canvas.toDataURL("image/jpeg", 0.6) });
      }
      if (result.notice) setCameraNotice(result.notice);
      if (result.triggered) {
        setLastCheckIn({ expression: result.expression, at: new Date() });
        if (result.response) {
          setCheckIns((prev) => new Set(prev).add(result.response));
          await loadMessages();
          loadMood();
        } else if (result.checkin_pending) {
          // Rudy is thinking in the background; camera keeps watching.
          // Poll chat until his check-in lands (or he stays quiet).
          const before = messagesRef.current.length;
          let tries = 0;
          clearInterval(checkinPollRef.current);
          checkinPollRef.current = setInterval(async () => {
            tries += 1;
            try {
              const fresh = await api("/api/messages");
              if (fresh.length > before) {
                const last = [...fresh].reverse().find((m) => m.role === "assistant");
                if (last) setCheckIns((prev) => new Set(prev).add(last.content));
                setMessages(fresh);
                loadMood();
                clearInterval(checkinPollRef.current);
              } else if (tries >= 15) clearInterval(checkinPollRef.current);
            } catch { if (tries >= 15) clearInterval(checkinPollRef.current); }
          }, 2000);
        }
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
    if (cameraStartingRef.current || streamRef.current) return;
    cameraStartingRef.current = true;
    try {
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamera("unavailable");
      return;
    }
    setCamera("starting");
    setCameraNotice("");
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
    } finally {
      cameraStartingRef.current = false;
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

  // If the <video> mounts after the stream arrived, attach it then.
  useEffect(() => {
    if (camera === "live" && videoRef.current && streamRef.current &&
        videoRef.current.srcObject !== streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [camera]);

  useEffect(() => () => stopStream(), [stopStream]);

  // If reads stop arriving (backend hiccup), Mote should drift back to
  // idle instead of holding a stale mood forever.
  useEffect(() => {
    if (!display) return undefined;
    const id = setTimeout(() => setDisplay(null), 6000);
    return () => clearTimeout(id);
  }, [display]);

  function pauseCamera() {
    stopStream();
    setDisplay(null);
    setCamera("paused");
  }

  async function signOut() {
    stopStream();
    cameraStartedRef.current = false;
    setCamera("idle");
    setDisplay(null);
    smoothRef.current = { probs: null };
    try { await api("/api/logout", { method: "POST" }); } catch { /* already out */ }
    setMessages([]);
    setMood([]);
    setCheckIns(new Set());
    setLastCheckIn(null);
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
        // Small in-chat notices: "Remembered: …", "Learned a skill: …".
        setReplyNotes((prev) => new Map(prev).set(result.response, result.actions));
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
                minLength={3} maxLength={128}
                autoComplete={authMode === "register" ? "new-password" : "current-password"}
                placeholder="At least 3 characters"
                onChange={(e) => setPassword(e.target.value)} />
              {authMode === "register" && (
                <span className="hint">3+ characters for now (local POC). This account lives only on this machine.</span>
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
              Rudy glances a few times a second. If an expression really
              sticks (~a second or two), he may check in — then give you space.
            </p>

            {cameraNotice && <div className="notice warn" role="status">{cameraNotice}</div>}
            {lastCheckIn && (
              <div className="notice good" role="status">
                Rudy noticed <strong>&nbsp;{lastCheckIn.expression}&nbsp;</strong> sticking
                around and checked in — it's in the chat.
              </div>
            )}

            {moment && (
              <div className="notice good" role="status">
                {moment.thumb && <img src={moment.thumb} alt="" width="44" style={{ borderRadius: 8, verticalAlign: "middle", marginRight: 8 }} />}
                <span>⏸ Moment paused: <strong>{moment.expression}</strong>
                {moment.metrics ? ` · streak ${moment.metrics.current_streak_seconds}s` : ""}
                {" "}· {Object.entries(moment.probabilities || {}).sort((a,b)=>b[1]-a[1]).slice(0,3).map(([n,v])=>`${n} ${Math.round(v*100)}%`).join(" · ")}
                {" "}— camera kept watching while Rudy thought.</span>
                <button className="btn btn-ghost btn-small" onClick={() => setMoment(null)}>Dismiss</button>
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
                          {display.faceFound === false
                            ? "Rudy can't see a face — center yours in frame, good light helps"
                            : metaFor(display.expression).note || "Rudy's best guess, not a diagnosis"}
                        </div>
                        {display.faceFound && display.streak != null && (
                          <div className="top3">{display.expression} for {display.streak.toFixed(1)}s{display.inferenceMs ? ` · read ${Math.round(display.inferenceMs)}ms` : ""}</div>
                        )}
                        {display.top3?.length > 0 && (
                          <div className="top3" title="Top-3 ensemble probabilities (debug)">
                            {display.top3.map((item) =>
                              `${item.expression} ${Math.round(item.confidence * 100)}%`).join(" · ")}
                          </div>
                        )}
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
              A small frame is analyzed a few times a second on this machine,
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

        </div>

        <section className="card chat-card" aria-label="Chat with Rudy">
          <div className="chat-head">
            <RudyFace size="small" />
            <div>
              <h2>Talk with Rudy</h2>
              <p className="sub">He keeps his own memory and skills — just talk; he files things himself.</p>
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
