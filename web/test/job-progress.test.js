import { test } from "node:test";
import assert from "node:assert/strict";
import { weightedProgress, progressLabel } from "../lib/job-progress.js";

const keys = ["frames", "poses", "train", "export"];
const weights = { frames: 1, poses: 1, train: 7, export: 1 };
const stages = { frames: { state: "done" }, poses: { state: "running", progress: .6 }, train: { state: "pending" }, export: { state: "pending" } };
test("unknown camera work keeps a visible lower bound without using fake milestones", () => {
  const progress = weightedProgress({ state: "running", stages }, keys, weights);
  assert.equal(progress, .1);
  assert.equal(progressLabel(progress, true), "≥ 10% overall");
});
test("training contributes real progress and failed stages preserve completed work", () => {
  for (const state of ["running", "failed"]) {
    const progress = weightedProgress({ state, stages: { ...stages, poses: { state: "done" }, train: { state, progress: .5 } } }, keys, weights);
    assert.equal(progress, .55);
    assert.equal(progressLabel(progress, false), "55% overall");
  }
});
test("only a completed job reaches 100 percent; invalid values cannot poison progress", () => {
  assert.equal(weightedProgress({ state: "done", stages: {} }, [], weights), 1);
  assert.equal(weightedProgress({ state: "running", stages: { train: { state: "running", progress: 1.5 } } }, ["train"], weights), .99);
  for (const progress of [NaN, Infinity, undefined, -1]) {
    assert.equal(weightedProgress({ state: "running", stages: { train: { state: "running", progress } } }, ["train"], weights), 0);
  }
});
