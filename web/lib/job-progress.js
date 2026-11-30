// Stage-weighted work completion, not an elapsed-time estimate. COLMAP's graph
// grows during matching, so only completed stages count while poses are running.
export function weightedProgress(job, keys, weights) {
  if (job.state === "done") return 1;
  let completed = 0, total = 0;
  for (const key of keys) {
    if (key === "review") continue;
    const stage = job.stages[key];
    const weight = weights[key] ?? 0.02;
    total += weight;
    const fraction = stage?.state === "done" || stage?.state === "skipped" ? 1
      : key === "poses" && stage?.state === "running" ? 0
      : ["running", "failed"].includes(stage?.state) && Number.isFinite(stage?.progress)
        ? Math.max(0, Math.min(1, stage.progress)) : 0;
    completed += weight * fraction;
  }
  return total ? Math.min(0.99, completed / total) : 0;
}

export function progressLabel(progress, unknown) {
  return `${unknown ? "≥ " : ""}${Math.floor(progress * 100)}% overall`;
}
