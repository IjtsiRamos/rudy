// Mote — Rudy's tiny pet.
//
// Purely programmatic: Mote is driven ONLY by the detector's live
// expression label + confidence. No LLM, no network, no assets —
// just SVG shapes and CSS animation reacting to mood:
//   happy    -> dances, arms up, music notes
//   sad      -> droops, ears down, slow sway, offers a tiny heart
//   angry    -> grumbles, stomps, steam puffs
//   fear     -> shrinks, trembles, ears flat
//   disgust  -> wobbles, tongue out, green around the gills
//   surprise -> startles, jumps, eyes wide
//   neutral / no face -> idle bob, blinking, occasional sleepy "z"
//
// Confidence sets --energy (0..1), which scales how big/fast the
// reaction is. Mood changes cross-fade via CSS transitions on the
// body colour and transforms, so Mote morphs rather than snaps.

const MOODS = {
  happy: "happy",
  happiness: "happy",
  sad: "sad",
  sadness: "sad",
  angry: "angry",
  anger: "angry",
  fear: "fear",
  disgust: "disgust",
  surprise: "surprise",
  neutral: "neutral",
};

const CAPTIONS = {
  happy: "dancing with you ♪",
  sad: "sitting with you",
  angry: "grumbling in solidarity",
  fear: "hiding a little",
  disgust: "ew. agreed.",
  surprise: "!!",
  neutral: "just vibing",
  idle: "waiting for you",
};

export default function Pet({ expression, confidence = 0, active = true }) {
  const mood = active ? MOODS[(expression || "").toLowerCase()] || "idle" : "idle";
  const energy = Math.max(0.15, Math.min(1, confidence || 0));

  return (
    <figure
      className={`pet pet-${mood}`}
      style={{ "--energy": energy }}
      aria-label={`Mote, Rudy's tiny pet, is ${CAPTIONS[mood]}`}
      title={`Mote is ${CAPTIONS[mood]}`}
    >
      <div className="pet-stage" aria-hidden="true">
        {/* floating bits, shown per-mood by CSS */}
        <span className="pet-bit note n1">♪</span>
        <span className="pet-bit note n2">♫</span>
        <span className="pet-bit note n3">♪</span>
        <span className="pet-bit heart">♥</span>
        <span className="pet-bit steam s1" />
        <span className="pet-bit steam s2" />
        <span className="pet-bit zzz">z</span>
        <span className="pet-bit bang">!</span>

        <svg className="pet-svg" viewBox="0 0 120 120" role="img" aria-hidden="true">
          {/* tail */}
          <path className="pet-tail" d="M88 92 q22 2 20 -16 q-1 -9 -9 -10" />
          {/* feet */}
          <ellipse className="pet-foot foot-l" cx="44" cy="108" rx="11" ry="5" />
          <ellipse className="pet-foot foot-r" cx="76" cy="108" rx="11" ry="5" />
          {/* arms (behind body) */}
          <path className="pet-arm arm-l" d="M30 74 q-16 4 -18 18" />
          <path className="pet-arm arm-r" d="M90 74 q16 4 18 18" />
          {/* ears / horns */}
          <path className="pet-ear ear-l" d="M34 34 q-14 -18 -4 -30 q12 8 14 24 z" />
          <path className="pet-ear ear-r" d="M86 34 q14 -18 4 -30 q-12 8 -14 24 z" />
          {/* body */}
          <ellipse className="pet-body" cx="60" cy="72" rx="34" ry="38" />
          <ellipse className="pet-belly" cx="60" cy="84" rx="20" ry="24" />
          {/* cheeks */}
          <circle className="pet-cheek cheek-l" cx="38" cy="72" r="6" />
          <circle className="pet-cheek cheek-r" cx="82" cy="72" r="6" />
          {/* brows */}
          <path className="pet-brow brow-l" d="M42 52 q7 -4 13 -1" />
          <path className="pet-brow brow-r" d="M65 51 q6 -3 13 1" />
          {/* eyes */}
          <g className="pet-eyes">
            <circle className="pet-eye eye-l" cx="48" cy="62" r="4.6" />
            <circle className="pet-eye eye-r" cx="72" cy="62" r="4.6" />
            <circle className="pet-glint glint-l" cx="49.6" cy="60.4" r="1.5" />
            <circle className="pet-glint glint-r" cx="73.6" cy="60.4" r="1.5" />
          </g>
          {/* mouths — one per mood, CSS shows the right one */}
          <path className="pet-mouth mouth-happy" d="M48 74 q12 12 24 0 q-3 10 -12 10 q-9 0 -12 -10 z" />
          <path className="pet-mouth mouth-sad" d="M50 84 q10 -8 20 0" />
          <path className="pet-mouth mouth-angry" d="M50 82 l5 -4 l5 4 l5 -4 l5 4" />
          <ellipse className="pet-mouth mouth-surprise" cx="60" cy="80" rx="5" ry="7" />
          <ellipse className="pet-mouth mouth-fear" cx="60" cy="81" rx="7" ry="3.4" />
          <path className="pet-mouth mouth-disgust" d="M50 78 q5 4 10 0 q5 -4 10 0" />
          <path className="pet-mouth mouth-neutral" d="M52 79 q8 5 16 0" />
          {/* tongue, disgust only */}
          <path className="pet-tongue" d="M56 80 q4 12 8 0 q-4 3 -8 0 z" />
          {/* star sprout */}
          <g className="pet-sprout">
            <path d="M60 36 q0 -10 6 -14" />
            <path className="pet-star" d="M70 14 l2.2 4.6 5 .7 -3.6 3.5 .9 5 -4.5 -2.4 -4.5 2.4 .9 -5 -3.6 -3.5 5 -.7 z" />
          </g>
        </svg>
        <div className="pet-shadow" />
      </div>
      <figcaption className="pet-caption">
        <strong>Mote</strong> · {CAPTIONS[mood]}
      </figcaption>
    </figure>
  );
}
