import { test } from "node:test";
import assert from "node:assert/strict";
import { formatColmapActivity } from "../lib/colmap-activity.js";

const sample = { kind: "colmap-activity", active: true, stage: "poses", stageStarted: 100,
  updatedAt: 200, phase: "Transitive feature matching", pairs: 129224 };

test("shows increasing pair counters without claiming a percentage", () => {
  assert.equal(formatColmapActivity(sample, 100, 205), "Transitive feature matching · 129,224 image pairs checked");
  assert.match(formatColmapActivity({ ...sample, pairs: 130000 }, 100, 205), /130,000 image pairs checked/);
});
test("rejects stale or future activity instead of implying that stalled work is live", () => {
  assert.equal(formatColmapActivity(sample, 100, 246), null);
  assert.equal(formatColmapActivity(sample, 100, 194), null);
});
test("rejects counters from a previous attempt or another preview format", () => {
  assert.equal(formatColmapActivity(sample, 101, 205), null);
  assert.equal(formatColmapActivity({ ...sample, kind: "training" }, 100, 205), null);
  assert.equal(formatColmapActivity({ ...sample, active: false }, 100, 205), null);
});
test("rejects malformed counters", () => {
  assert.equal(formatColmapActivity({ ...sample, pairs: -1 }, 100, 205), null);
  assert.equal(formatColmapActivity({ ...sample, pairs: "1000" }, 100, 205), null);
});
test("features have a known image count but matching has no invented denominator", () => {
  assert.equal(formatColmapActivity({ ...sample, phase: "Extracting camera features", featureImages: 1000, images: 1000 }, 100, 205),
    "Extracting camera features · 1,000 / 1,000 images");
});
test("mapping replaces the completed pair counter with the next phase", () => {
  const text = formatColmapActivity({ ...sample, phase: "Reconstructing cameras", pairs: 199328 }, 100, 205);
  assert.equal(text, "Image matching complete · reconstructing camera poses");
  assert.ok(!text.includes("199,328"));
});
