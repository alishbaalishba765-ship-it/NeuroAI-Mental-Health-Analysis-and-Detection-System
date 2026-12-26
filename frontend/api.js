const base = (import.meta.env?.VITE_API_URL || "").replace(/\/$/, "");
export const canIntervene = (d) =>
  d?.Mode === "THERAPEUTICS_MODE" &&
  d.Score >= 0.4 &&
  d.Score < 0.75 &&
  !d.Rule0;
export function mode(d) {
  if (!d) return "Waiting";
  if (d.Rule0 || d.Mode === "GUARDIAN_MODE" || d.Score >= 0.75)
    return "Guardian";
  if (canIntervene(d)) return "Therapeutics";
  if (d.Mode === "COMPANION_MODE" && d.Score < 0.4) return "Companion";
  throw Error("The API returned an inconsistent mode.");
}
export function validate(d) {
  for (const k of ["Score", "P_text", "P_audio", "P_visual"]) {
    const v = d[k];
    if (
      v === null &&
      (k !== "Score" || (d.Rule0 && d.Mode === "GUARDIAN_MODE"))
    )
      continue;
    if (!Number.isFinite(v) || v < 0 || v > 1)
      throw Error("Invalid API field: " + k);
  }
  if (
    !d.AI_Response?.trim() ||
    typeof d.Reason !== "string" ||
    !["THERAPEUTICS_MODE", "GUARDIAN_MODE", "COMPANION_MODE"].includes(d.Mode)
  )
    throw Error("Incomplete backend response.");
  mode(d);
  return d;
}
export async function post(path, id, fields = {}, signal) {
  const body = new FormData();
  body.append("session_id", id);
  for (const [key, v] of Object.entries(fields)) {
    if (v == null) continue;
    if (v instanceof Blob)
      body.append(
        key,
        v,
        key === "frame"
          ? "frame.jpg"
          : v.type.includes("mp4")
            ? "voice.mp4"
            : v.type.includes("ogg")
              ? "voice.ogg"
              : "voice.webm",
      );
    else body.append(key, v);
  }
  const r = await fetch(base + "/api/" + path, {
    method: "POST",
    body,
    signal,
    cache: "no-store",
    credentials: "omit",
  });
  const obj = await r.json().catch(() => null);
  if (!r.ok || !obj)
    throw Error(
      typeof obj?.detail === "string"
        ? obj.detail
        : "API unavailable. Check your NeuroShift server.",
    );
  return obj;
}
export function frame(video) {
  if (!video?.srcObject?.active || video.readyState < 2 || !video.videoWidth)
    return null;
  const c = document.createElement("canvas");
  c.width = 320;
  c.height = Math.min(
    480,
    Math.round((video.videoHeight * 320) / video.videoWidth),
  );
  c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
  return new Promise((resolve) => c.toBlob(resolve, "image/jpeg", 0.78));
}
