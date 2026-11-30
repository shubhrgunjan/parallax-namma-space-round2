// A growing match graph has no fixed denominator. Show fresh counters, never an invented percentage.
export function formatColmapActivity(activity, stageStarted, now = Date.now() / 1000) {
  if (!activity || activity.kind !== "colmap-activity" || activity.active !== true
      || activity.stage !== "poses" || typeof stageStarted !== "number"
      || activity.stageStarted !== stageStarted || typeof activity.updatedAt !== "number"
      || now - activity.updatedAt > 45 || activity.updatedAt - now > 5
      || typeof activity.phase !== "string" || !activity.phase.length || activity.phase.length > 120) return null;
  if (activity.phase === "Reconstructing cameras") return "Image matching complete · reconstructing camera poses";
  if (activity.phase === "Camera reconstruction") return "Camera reconstruction in progress";
  if (activity.phase === "Extracting camera features") {
    if (!Number.isSafeInteger(activity.featureImages) || !Number.isSafeInteger(activity.images)
        || activity.featureImages < 0 || activity.images < activity.featureImages) return null;
    return `${activity.phase} · ${activity.featureImages.toLocaleString("en-US")} / ${activity.images.toLocaleString("en-US")} images`;
  }
  if (!Number.isSafeInteger(activity.pairs) || activity.pairs < 0) return null;
  return `${activity.phase} · ${activity.pairs.toLocaleString("en-US")} image pairs checked`;
}
