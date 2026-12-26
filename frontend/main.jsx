import React, {
  useState as state,
  useRef as ref,
  useEffect as effect,
} from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowRight,
  Volume2,
  VolumeX,
  ShieldCheck,
  Mic,
  Send,
  Video,
  VideoOff,
  RotateCcw,
  Activity,
  Puzzle,
  BookOpen,
  Timer,
  Moon,
  Phone,
  X,
  Headphones,
  Music2,
  Play,
  Pause,
  HeartHandshake,
  Popcorn,
  CupSoda,
  Pencil,
  Shirt,
  Check,
} from "lucide-react";
import { post, frame, mode, validate, canIntervene } from "./api.js";
import "@fontsource/dm-sans/latin-400.css";
import "@fontsource/dm-sans/latin-600.css";
import "@fontsource/lora/latin-500.css";
import "./style.css";
const pct = (x) => (x == null ? "—" : Math.round(x * 100) + "%");
const options = [
  [Puzzle, "Logic riddle"],
  [BookOpen, "Quranic reflection"],
  [Timer, "2-minute task"],
  [Moon, "Quiet rest"],
];
const tasks = [
  [Pencil, "Draw a little flower or a few circles."],
  [Shirt, "Fold one piece of clothing."],
  [CupSoda, "Pour yourself a glass of water."],
];
function Lotus() {
  return (
    <svg
      className="lotus"
      viewBox="0 0 100 76"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.6"
      strokeLinejoin="round"
    >
      <path d="M50 63Q22 41 50 8Q78 41 50 63Z" fill="#fff4f080" />
      {[1, -1].map((k) => (
        <g key={k} transform={k === 1 ? "" : "translate(100 0) scale(-1 1)"}>
          <path d="M36 32Q30 25 16 22Q17 55 50 63M20 41L4 39Q16 71 50 63M23 68Q36 76 50 63" />
        </g>
      ))}
      <path d="M50 0v4M25 14l4 4M75 14l-4 4" />
    </svg>
  );
}
function Help() {
  return (
    <article className="urgent">
      <h2>Get immediate support</h2>If you’re in immediate danger, call local
      emergency services or go to the nearest emergency department.
      <a href="tel:1122">
        <Phone />
        Punjab, Pakistan · Rescue 1122
      </a>
      <a href="https://www.rescue.gov.pk/" target="_blank" rel="noreferrer">
        Emergency services website ↗
      </a>
    </article>
  );
}
const puzzles = [
  ["3, 6, 12, 24, …", [30, 36, 48], 48, "Each number doubles."],
  ["2, 5, 8, 11, …", [14, 15, 18], 14, "Add three each time."],
  [
    "1, 4, 9, 16, …",
    [20, 25, 32],
    25,
    "These are squares of consecutive numbers.",
  ],
];
function App() {
  const [round, setRound] = state(0),
    [question, choices, solution, hint] = puzzles[round];
  const [requesting, request] = state(false),
    [visual, setVisual] = state(null),
    [tracking, setTracking] = state(""),
    [pending, setPending] = state(false);
  const session = ref(null),
    cameraSession = ref(null);
  if (!session.current) session.current = crypto.randomUUID();
  function mediaError(err, type) {
    const messages = {
      NotAllowedError:
        "Access blocked. Open site permissions beside the address bar, choose Allow, then retry.",
      NotFoundError: "No device detected. Check your device connection.",
      NotReadableError: "Close other apps using the device and retry.",
      SecurityError: "Open this page directly in your browser.",
    };
    E(
      type +
        " • " +
        (messages[err.name] ||
          "Open in Chrome, Edge or Safari over HTTPS or localhost and allow access."),
    );
  }
  const [open, O] = state(false),
    [sound, S] = state(true),
    [chat, C] = state([]),
    [input, I] = state(""),
    [busy, B] = state(false),
    [panel, P] = state(""),
    [side, D] = state(false),
    [task, T] = state(0),
    [answer, A] = state(""),
    [seconds, N] = state(0),
    [playing, F] = state(""),
    [notice, E] = state(""),
    [camera, V] = state(false),
    [recording, R] = state(false);
  const music = ref(),
    verse = ref(),
    video = ref(),
    mic = ref(),
    turn = ref(),
    log = ref(),
    modal = ref(),
    generation = ref(0),
    utter = ref();
  const scores = chat.filter((m) => m.data).map((m) => m.data),
    d = scores.at(-1),
    status = mode(d),
    urgent = status === "Guardian";
  const first = scores[0]?.Score,
    last = d?.Score,
    delta = Math.round((first - last) * 100);
  function stop() {
    utter.current = null;
    window.speechSynthesis?.cancel();
    verse.current.pause();
    F("");
  }
  function sync() {
    const a = music.current;
    a.volume = 0.24;
    if (
      open &&
      sound &&
      !playing &&
      !recording &&
      !pending &&
      !urgent &&
      panel !== "Quranic reflection" &&
      panel !== "Quiet rest" &&
      panel !== "Help"
    )
      a.play().catch(() => S(false));
    else a.pause();
  }
  effect(sync, [open, sound, playing, recording, pending, urgent, panel]);
  effect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [chat, busy]);
  effect(() => {
    if (panel) modal.current.showModal();
    else modal.current.close();
  }, [panel]);
  effect(() => {
    if (seconds > 0) {
      let t = setTimeout(() => N(seconds - 1), 1000);
      return () => clearTimeout(t);
    }
  }, [seconds]);
  function show(p) {
    if (
      options.some(([, label]) => label === p) &&
      (!canIntervene(d) || busy || recording || pending)
    )
      return;
    stop();
    E("");
    P(p);
    if (p === "Logic riddle") setRound(0);
    if (p === "Quranic reflection") {
      verse.current.currentTime = 0;
      playVerse();
    }
    A("");
    N(p === "Quiet rest" ? 30 : p === "2-minute task" ? 120 : 0);
    D(false);
  }
  function speak(text) {
    const was = playing;
    stop();
    if (was === text) return;
    if (!window.speechSynthesis)
      return E("Read aloud is unavailable on this device.");
    let u = new SpeechSynthesisUtterance(text);
    u.lang = /[\u0600-\u06ff]/.test(text) ? "ur-PK" : "en-US";
    u.rate = 0.88;
    u.onend = u.onerror = () => {
      if (utter.current === u) F("");
    };
    utter.current = u;
    F(text);
    speechSynthesis.speak(u);
  }
  function playVerse() {
    E("");
    music.current.pause();
    F("verse");
    verse.current.play().catch((err) => {
      if (err.name !== "AbortError") {
        F("");
        E("Tap Play Tilawat to start the recitation.");
      }
    });
  }
  function recite() {
    if (playing === "verse") stop();
    else playVerse();
  }

  async function transmit(audio = null) {
    const text = input.trim(),
      id = session.current;
    if ((!audio && !text) || turn.current) return;
    stop();
    E("");
    B(true);
    const ctrl = (turn.current = new AbortController());
    const timeout = setTimeout(() => ctrl.abort(), 180000);
    try {
      const camId = cameraSession.current;
      const photo = await Promise.resolve()
        .then(() => frame(video.current))
        .catch(() => null);
      const fields = {
        text,
        audio,
        frame: camId && camId === cameraSession.current ? photo : null,
        camera_id: camId === cameraSession.current ? camId : null,
      };
      const result = validate(await post("chat", id, fields, ctrl.signal));
      if (session.current !== id) return;
      I("");
      const user =
        [text, result.Transcript].filter(Boolean).join(" · ") ||
        "Voice message";
      C((c) => [
        ...c,
        { user: true, text: user },
        { text: result.AI_Response, data: result },
      ]);
      if (mode(result) === "Guardian") {
        closeDevices();
        show("");
      }
    } catch (err) {
      if (session.current === id)
        E(
          err.name === "AbortError"
            ? "The server timed out. Please retry."
            : err.message,
        );
    } finally {
      clearTimeout(timeout);
      if (turn.current === ctrl) {
        B(false);
        turn.current = null;
      }
    }
  }
  function send(e) {
    e.preventDefault();
    if (!recording && !pending) transmit();
  }
  function cameraOff() {
    cameraSession.current = null;
    release(video.current?.srcObject);
    if (video.current) video.current.srcObject = null;
    V(false);
    setVisual(null);
    setTracking("");
  }
  effect(() => {
    if (!camera) return;
    const token = cameraSession.current,
      id = session.current;
    let timer,
      controller,
      closed = false;
    async function tick() {
      controller = new AbortController();
      const expiry = setTimeout(() => controller.abort(), 10000);
      try {
        const image = await frame(video.current);
        if (!image || closed || cameraSession.current !== token) return;
        const result = await post(
          "visual",
          id,
          { frame: image, camera_id: token },
          controller.signal,
        );
        if (!closed && cameraSession.current === token) {
          setVisual(result.P_visual);
          setTracking(result.status);
        }
      } catch {
        if (!closed) {
          setVisual(null);
          setTracking("Visual tracking unavailable. Chat can continue.");
        }
      } finally {
        clearTimeout(expiry);
        if (!closed) timer = setTimeout(tick, 800);
      }
    }
    tick();
    return () => {
      closed = true;
      clearTimeout(timer);
      controller?.abort();
    };
  }, [camera]);
  effect(() => {
    function leave() {
      closeDevices();
      stop();
      turn.current?.abort();
    }
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, []);
  function release(stream) {
    stream?.getTracks().forEach((t) => t.stop());
  }

  function closeDevices() {
    generation.current++;
    request(false);
    setPending(false);
    cameraOff();
    const r = mic.current;
    mic.current = null;
    if (r?.state === "recording") r.stop();
    release(r?.stream);
    R(false);
  }
  function shutdown() {
    closeDevices();
    turn.current?.abort();
    turn.current = null;
    post("reset", session.current).catch(() => {});
    session.current = crypto.randomUUID();
  }
  function finish() {
    closeDevices();
    show("Session summary");
  }
  function reset() {
    shutdown();
    show("");
    O(false);
    S(true);
    B(false);
    I("");
    C([]);
    T(0);
    music.current.currentTime = verse.current.currentTime = 0;
  }
  async function cam() {
    if (camera) return cameraOff();
    const id = generation.current;
    E("");
    request(true);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (id !== generation.current || video.current.srcObject)
        return release(stream);
      cameraSession.current = crypto.randomUUID();
      video.current.srcObject = stream;
      V(true);
      stream.getVideoTracks()[0].onended = () => {
        if (video.current?.srcObject === stream) {
          cameraOff();
          E("Camera disconnected. Tap the camera to retry.");
        }
      };
      await video.current.play();
    } catch (err) {
      if (id === generation.current) {
        release(video.current.srcObject);
        cameraOff();
        mediaError(err, "Camera");
      }
    } finally {
      if (id === generation.current) request(false);
    }
  }

  async function record() {
    if (mic.current?.state === "recording") {
      setPending(true);
      const active = mic.current; active.sendRequested = true;
      active.stop();
      release(active.stream);
      return;
    }
    if (pending || busy) return;
    const id = generation.current;
    let stream;
    stop();
    music.current.pause();
    E("");
    setPending(true);
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      if (id !== generation.current) return release(stream);
      const type = [
        "audio/webm;codecs=opus",
        "audio/mp4",
        "audio/ogg;codecs=opus",
      ].find((t) => MediaRecorder.isTypeSupported?.(t));
      const r = (mic.current = new MediaRecorder(
        stream,
        type ? { mimeType: type } : {},
      ));
      const parts = [];
      let failed = false;
      r.ondataavailable = (e) => {
        if (e.data.size) parts.push(e.data);
      };
      r.onerror = () => {
        failed = true;
        release(stream);
        if (r.state === "recording") r.stop();
      };
      r.onstop = () => {
        release(stream);
        if (id !== generation.current) return;
        mic.current = null;
        R(false);
        setPending(false);
        if (failed || !parts.length || !r.sendRequested)
          return E("Recording interrupted. Tap the microphone to try again.");
        transmit(new Blob(parts, { type: r.mimeType || parts[0].type }));
      };
      r.start(1000);
      R(true);
      setPending(false);
    } catch (err) {
      release(stream);
      if (id !== generation.current) return;
      mic.current = null;
      R(false);
      setPending(false);
      mediaError(err, "Microphone");
    }
  }
  const Icon = tasks[task][0];
  const summary = [
    "First model score   " + pct(first),
    "Latest model score   " + pct(last),
    "Change toward lower distress   " +
      (first == null || last == null ? "—" : (delta > 0 ? "+" : "") + delta + " pp"),
  ];
  function download() {
    let canvas = document.createElement("canvas");
    canvas.width = 950;
    canvas.height = 490;
    let c = canvas.getContext("2d");
    c.fillStyle = "#fff2f6";
    c.fillRect(0, 0, 950, 490);
    c.fillStyle = "#662544";
    c.font = "40px Georgia";
    c.fillText("NeuroShift • Session summary", 60, 85);
    c.font = "28px sans-serif";
    [...summary, "Model estimates only. No clinical assessment."].forEach(
      (s, i) => c.fillText(s, 60, 180 + i * 72),
    );
    let a = document.createElement("a");
    a.download = "NeuroShift.png";
    a.href = canvas.toDataURL();
    a.click();
  }
  return (
    <div className={(open ? "app " : "welcome ") + status}>
      <audio ref={music} loop src="/calm.mp3" />
      <audio
        ref={verse}
        preload="auto"
        src="/ayah.mp3"
        onEnded={() => F("")}
        onError={() => {
          if (playing === "verse") {
            F("");
            E("Unable to play this recitation.");
          }
        }}
      />
      <header>
        {open ? (
          <>
            <button
              className="mobile"
              aria-label="Diagnostics"
              onClick={() => D(!side)}
            >
              <Activity />
            </button>
            <strong>
              <Lotus />
              NeuroShift
            </strong>
          </>
        ) : (
          <span />
        )}
        <nav>
          <button
            aria-label="Toggle ambient sound"
            aria-pressed={sound}
            onClick={() => S(!sound)}
          >
            {sound ? <Volume2 /> : <VolumeX />}
            <span>Sound {sound ? "on" : "off"}</span>
          </button>
          <button onClick={() => show("Help")}>
            <HeartHandshake />
            Get help
          </button>
          {open && (
            <button disabled={busy || pending || recording} onClick={finish}>
              End session
            </button>
          )}
        </nav>
      </header>
      {!open ? (
        <main className="intro">
          <Lotus />
          <h1>NeuroShift</h1>
          <p>A quiet space to pause, reflect, and feel heard.</p>
          <button className="primary enter" onClick={() => O(true)}>
            Enter NeuroShift <ArrowRight />
          </button>
          <small>
            <Headphones />
            {sound
              ? "Soft music will play as you enter"
              : "Start your session in silence"}
          </small>
        </main>
      ) : (
        <main className="layout">
          <aside className={side ? "visible" : ""}>
            <h3>
              <Activity /> Clinical diagnostics{" "}
              <button className="mobile" onClick={() => D(false)}>
                <X />
              </button>
            </h3>
            <b className="badge">{status.toUpperCase()}</b>
            <h3>
              Distress score <span>{pct(last)}</span>
            </h3>
            <progress value={last || 0} max="1" />
            <p>Model estimates are not a diagnosis.</p>
            {["Text", "Audio", "Visual"].map((k) => (
              <div className="row" key={k}>
                {k}
                <b>
                  {pct(
                    k === "Visual"
                      ? camera
                        ? visual
                        : null
                      : d?.["P_" + k.toLowerCase()],
                  )}
                </b>
              </div>
            ))}
            <p>{d?.Reason || "Waiting for your first message"}</p>
            {d?.language && <p>Input: {d.language}</p>}
            {d?.P_visual != null && (
              <p>Visual at last turn: {pct(d.P_visual)}</p>
            )}
            <button onClick={reset}>
              <RotateCcw />
              Reset session
            </button>
          </aside>
          <section>
            <div className="chat" ref={log} aria-live="polite">
              <div className="hello">
                <Lotus />
                <h2>How are you feeling today?</h2>
                <p>You can write in English or Roman Urdu.</p>
              </div>
              {chat.map((m, i) => (
                <article key={i} className={m.user ? "me" : ""}>
                  {m.text}
                  {m.data && (
                    <button onClick={() => speak(m.text)}>
                      <Volume2 />
                      {playing === m.text ? "Stop" : "Read aloud"}
                    </button>
                  )}
                </article>
              ))}
              {busy && <p className="pulse">NeuroShift is listening…</p>}
              {urgent ? (
                <Help />
              ) : (
                canIntervene(d) &&
                !busy &&
                !pending &&
                !recording && (
                  <div className="choices">
                    {options.map(([Symbol, label]) => (
                      <button key={label} onClick={() => show(label)}>
                        <Symbol />
                        {label}
                      </button>
                    ))}
                  </div>
                )
              )}
            </div>
            <div className="compose">
              <video hidden={!camera} ref={video} autoPlay muted playsInline />
              {camera && (
                <small role="status">
                  {tracking || "Connecting camera…"} · {pct(visual)}
                </small>
              )}
              {recording && (
                <button className="primary" disabled={pending} onClick={record}>
                  Stop &amp; send
                </button>
              )}
              {pending && (
                <small>
                  {recording
                    ? "Finishing recording…"
                    : "Waiting for microphone permission…"}
                </small>
              )}
              {requesting && <small>Waiting for camera permission…</small>}
              {notice && <small role="alert">{notice}</small>}
              <form onSubmit={send}>
                <button
                  type="button"
                  aria-label="Enable camera feed"
                  title="Enable camera feed"
                  aria-pressed={camera}
                  disabled={requesting}
                  onClick={cam}
                >
                  {camera ? <Video /> : <VideoOff />}
                </button>
                <button
                  type="button"
                  aria-label={recording ? "Stop and send" : "Start microphone"}
                  title={recording ? "Stop and send" : "Start microphone"}
                  disabled={busy || pending}
                  onClick={record}
                >
                  <Mic />
                </button>
                <input
                  aria-label="Message"
                  value={input}
                  disabled={busy || pending || recording}
                  placeholder="Share what’s on your mind…"
                  onChange={(e) => I(e.target.value)}
                />
                <button
                  className="primary"
                  aria-label="Send"
                  disabled={busy || pending || recording || !input.trim()}
                >
                  <Send />
                </button>
              </form>
              <small>
                <ShieldCheck />
                Camera sends live frames while on. Stop sends audio. Groq
                processes speech and chat.
              </small>
            </div>
          </section>
        </main>
      )}
      <footer>
        NeuroShift is an AI decision-support companion and not a substitute for
        formal medical diagnosis or professional psychiatric care.
      </footer>
      <dialog ref={modal} onCancel={() => show("")}>
        <button className="close" aria-label="Close" onClick={() => show("")}>
          <X />
        </button>
        {panel === "Help" ? <Help /> : <h2>{panel}</h2>}
        {canIntervene(d) && panel === "Quranic reflection" && (
          <>
            <BookOpen />
            <p>Surah Ash-Sharh · 94:5</p>
            <p dir="rtl" lang="ar">
              فَإِنَّ مَعَ الْعُسْرِ يُسْرًا
            </p>
            <p>Indeed, with hardship comes ease.</p>
            <p>Beshak har mushkil ke saath aasaani hai.</p>
            <button onClick={recite}>
              {playing === "verse" ? <Pause /> : <Play />}{" "}
              {playing === "verse" ? "Pause" : "Play"} Tilawat · Alafasy
            </button>
            <p>{notice}</p>
          </>
        )}
        {canIntervene(d) && panel === "Logic riddle" && (
          <>
            {!answer ? (
              <>
                <p>Would you like to try a number puzzle?</p>
                <button onClick={() => A("start")}>Yes, let’s try</button>
                <button onClick={() => show("")}>Maybe later</button>
              </>
            ) : (
              <>
                <small>
                  Puzzle {round + 1} of {puzzles.length}
                </small>
                {answer === "won" ? (
                  <div aria-live="polite">
                    <h3>Correct! {solution}</h3>
                    <p>{hint}</p>
                    {round + 1 < puzzles.length ? (
                      <button
                        className="primary"
                        onClick={() => {
                          setRound(round + 1);
                          A("start");
                        }}
                      >
                        Next puzzle <ArrowRight />
                      </button>
                    ) : (
                      <p>All three solved. Nicely done!</p>
                    )}
                    <button
                      onClick={() => {
                        C((c) => [
                          ...c,
                          {
                            text:
                              "You solved " +
                              (round + 1) +
                              " of 3 puzzles. How are you feeling now?",
                          },
                        ]);
                        show("");
                      }}
                    >
                      Back to chat
                    </button>
                  </div>
                ) : (
                  <>
                    <p>What comes next? {question}</p>
                    {choices.map((n) => (
                      <button
                        key={n}
                        onClick={() => A(n === solution ? "won" : "hint")}
                      >
                        {n}
                      </button>
                    ))}
                    {answer === "hint" && (
                      <p role="status">Try again. {hint}</p>
                    )}
                  </>
                )}
              </>
            )}
          </>
        )}
        {canIntervene(d) && panel === "2-minute task" && (
          <>
            <Icon />
            <p>{tasks[task][1]}</p>
            <p>{seconds} seconds left</p>
            <button
              onClick={() => {
                C((c) => [...c, { user: true, text: "✓ Task complete" }]);
                show("");
              }}
            >
              <Check />
              Done
            </button>
            <button
              onClick={() => {
                T((task + 1) % tasks.length);
                N(120);
              }}
            >
              Try something else
            </button>
          </>
        )}
        {canIntervene(d) && panel === "Quiet rest" && (
          <>
            <div className="orb">{seconds || "✓"}</div>
            <p>
              {seconds
                ? "Let your breathing find its own pace."
                : "Take another moment if you like."}
            </p>
            <button onClick={() => show("")}>Return to chat</button>
          </>
        )}
        {panel === "Session summary" && (
          <>
            {summary.map((s) => (
              <p key={s}>{s}</p>
            ))}
            <p>
              Change is in percentage points. These model scores cannot measure
              recovery.
            </p>
            <button onClick={download}>Download image</button>
            <button onClick={reset}>Finish & clear</button>
          </>
        )}
      </dialog>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
