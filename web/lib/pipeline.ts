// How the dashboard reads a job: which stages it shows, overall progress, and what the live view shows per stage.
import type { Job, Space, Stage } from "./api";
import { weightedProgress, progressLabel } from "./job-progress.js";

// Pipeline stages as the user sees them (splat stages only for old spaces made with the splat presets)
export const STAGES = [
  ["frames", "Frames", "Extract frames from the video"],
  ["sharpness", "Sharp frames", "Keep the sharpest frames"],
  ["poses", "Cameras & depth", "Metric camera poses and depth"],
  ["train", "Photo splat", "Gaussian splat trained on the video: the view you walk through"],
  ["export", "Splat export", "Export the splat"],
  ["understand", "Layout engineer", "Find every object, measure it, plan the room"],
  ["review", "Your review", "Check and edit the plan"],
  ["objects", "Build to plan", "Generate each object, place it, verify against the video"],
  ["physics", "Physics", "Collision shapes and settling"],
  ["space", "Publish", "Make the space viewable"],
] as const;
export type StageKey = (typeof STAGES)[number][0];

const WEIGHTS: Record<string, number> = {
  frames: 0.02, sharpness: 0.02, poses: 0.08, understand: 0.15, objects: 0.68, physics: 0.03, space: 0.02, train: 0.5, export: 0.03,
};

// what the live view shows for each stage (written into <work>/preview/ by the pipeline)
export const LIVE: Partial<Record<StageKey, [string, string]>> = {
  frames: ["frames.jpg", "Frames kept from the video"],
  sharpness: ["frames.jpg", "Sharpest frames"],
  poses: ["frames.jpg", "Estimating cameras and depth from these frames"],
  understand: ["detect.jpg", "Layout engineer: detections, then the plan drawn back onto the video"],
  review: ["detect.jpg", "The plan drawn onto the video. Check it, then edit or approve"],
  objects: ["build.jpg", "Building to plan: reference · generated asset · fit in the video"],
  physics: ["scene.jpg", "Built scene (top view)"],
  space: ["scene.jpg", "Built scene (top view)"],
  train: ["train.jpg", "Training: photo · render · depth"],
  export: ["train.jpg", "Final render"],
};

export const isBusy = (job?: Job | null) => !!job && (job.state === "queued" || job.state === "running");

// Matching expands its graph while running; camera-stage milestones are not a percentage of remaining work.
export const hasUnknownProgress = (job: Job) => job.stages.poses?.state === "running";

/** The stages this job actually runs: hide splat stages for clean jobs (and vice versa), add the review gate. */
export function stagesOf(job: Job) {
  const st = job.stages || {};
  return STAGES.filter(([k]) => {
    if (k === "review") return !!st.understand && !/splat preset/.test(st.understand.detail || "") && st.understand.state !== "skipped";
    const s = st[k];
    return !!s && !(s.state === "skipped" && /preset|no splats|hybrid/.test(s.detail || ""));
  });
}

export function reviewStage(job: Job): Stage {
  if (job.state === "review") return { state: "running", detail: "Waiting for you" };
  const u = job.stages.understand?.state;
  const o = job.stages.objects?.state;
  return { state: u === "done" && o && o !== "pending" ? "done" : "pending" };
}

export function jobProgress(job: Job) {
  return weightedProgress(job, stagesOf(job).map(([key]) => key), WEIGHTS);
}

export const jobProgressLabel = (job: Job) => progressLabel(jobProgress(job), hasUnknownProgress(job));

export function jobLine(job: Job) {
  if (job.state === "queued") return "Waiting in queue";
  if (job.state === "review") return "Layout ready, waiting for your review";
  const r = STAGES.find(([k]) => job.stages[k]?.state === "running");
  if (r) return `${r[1]}${job.stages[r[0]].detail ? " · " + job.stages[r[0]].detail : ""}`;
  return job.state;
}

export type SpaceStatus = "sample" | "running" | "queued" | "review" | "failed" | "cancelled" | "ready" | "draft";
export function spaceStatus(s: Space): SpaceStatus {
  const st = s.job?.state;
  if (s.sample) return "sample";
  if (st === "running" || st === "queued" || st === "review" || st === "failed" || st === "cancelled") return st;
  return s.ready ? "ready" : "draft";
}

export const ago = (t?: number | null) => {
  if (!t) return "";
  const s = Date.now() / 1000 - t;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(t * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short" });
};

export const dur = (s: number) =>
  s < 60 ? `${Math.round(s)}s` : s < 3600 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`;

export const mb = (bytes: number) => (bytes / 1e6).toFixed(bytes > 1e8 ? 0 : 1);
