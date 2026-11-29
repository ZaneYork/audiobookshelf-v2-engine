import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import { BoundaryPolicy, COALESCE_EPSILON } from './boundary_policy.mjs'

const vectorsUrl = new URL('./boundary_vectors_v2.json', import.meta.url)
const vectors = JSON.parse(await fs.readFile(vectorsUrl, 'utf8'))

assert.equal(COALESCE_EPSILON, 0.08, 'COALESCE_EPSILON must be 0.08s')

for (const v of vectors) {
  let policy = new BoundaryPolicy(v.manifest, v.assetRevision, v.duration, v.allowCompletion)
  for (const op of v.operations) {
    if ('update' in op) {
      policy = policy.updated(op.update)
      continue
    }
    if (op.fail) {
      policy.failed(policy.lastSkip)
      continue
    }
    if ('manual' in op) {
      policy.manualSeek(op.manual)
      continue
    }
    if (op.undo) {
      const result = policy.undo()
      assert.equal(result, op.expected, `${v.name} (undo)`)
      continue
    }
    const skip = policy.action(op.time, op.playing ?? true, op.blocked ?? false)
    const target = skip?.target ?? null
    assert.equal(target, op.expected, `${v.name} @ t=${op.time}`)
    if (Array.isArray(op.expectedIds)) {
      assert.deepEqual(skip?.ids ?? null, op.expectedIds, `${v.name} ids @ t=${op.time}`)
    }
    if ('complete' in op) {
      assert.equal(skip?.complete ?? false, op.complete, `${v.name} complete @ t=${op.time}`)
    }
  }
}

assert.equal(new BoundaryPolicy({ ...vectors[0].manifest, segments: undefined }, 'synthetic-v1', 30).action(0, true), null)
assert.equal(new BoundaryPolicy({ ...vectors[0].manifest, segments: [null] }, 'synthetic-v1', 30).action(0, true), null)
console.log(`PASS: ${vectors.length} boundary conformance vectors verified (including M4B <=0.08s coalescing)`)
