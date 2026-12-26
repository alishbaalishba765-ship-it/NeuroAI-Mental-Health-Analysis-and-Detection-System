import { test } from "node:test";
import assert from "node:assert/strict";
import { validate, canIntervene, mode } from "./api.js";
test("strict rendering", () => {
  for (const [Mode, Score, expected] of [
    ["THERAPEUTICS_MODE", 0.4, true],
    ["THERAPEUTICS_MODE", 0.749, true],
    ["THERAPEUTICS_MODE", 0.75, false],
    ["COMPANION_MODE", 0.58, false],
    ["COMPANION_MODE", 0.1, false],
    ["GUARDIAN_MODE", 0.8, false],
  ])
    assert.equal(canIntervene({ Mode, Score }), expected);
  assert.equal(
    mode({ Rule0: true, Mode: "THERAPEUTICS_MODE", Score: 0.5 }),
    "Guardian",
  );
  assert.throws(() => validate({ Mode: "COMPANION_MODE", Score: 0.15 }));
});
