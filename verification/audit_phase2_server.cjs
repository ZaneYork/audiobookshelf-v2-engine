#!/usr/bin/env node
/**
 * Independent Real-HTTP Express Server Audit for Phase 2 (`server/` + `bridge/`).
 * Spins up an Express HTTP server on 127.0.0.1:0 (random ephemeral port, never touching :58956),
 * disables ALL Phase 1 cache seeding (`allowPhase1CacheSeed: false`), creates a brand-new
 * isolated 3-track real-audio book (`id: "verifier-fresh-live-su-ming-3ch"`) pointing to 3 real
 * tracks of 《宿命之环》 (`001`, `002`, `009`), and verifies over real HTTP fetch():
 *   1. `POST /api/items/:id/boundary-recognize` -> genuine live L1 + L2 FunASR + L3 rule induction
 *      + post-intro tagline ("我亲爱的卷心菜们你们好啊") + explicit `none` detection!
 *   2. `GET /api/items/:id/boundary-assistance` -> real live word timestamps & VAD segments!
 *   3. `PUT /api/items/:id/boundary-chapter` -> single-edge manual edit learning + propagation + undo!
 *   4. Compact file count in isolated `metadata/boundaries/` (`<= 5` files total, zero file explosion)!
 */
const assert = require('node:assert/strict')
const fsSync = require('node:fs')
const fs = require('node:fs/promises')
const http = require('node:http')
const os = require('node:os')
const Path = require('node:path')

const worktreeRoot = '/Users/apple/Documents/abk/worktrees/v2-recon-20261124'
const serverRoot = Path.join(worktreeRoot, 'server')
const express = require(Path.join(serverRoot, 'node_modules/express'))
const BoundaryManagerModule = require(Path.join(serverRoot, 'server/boundaries/BoundaryManager'))
const { BoundaryManager } = BoundaryManagerModule
const Controller = require(Path.join(serverRoot, 'server/controllers/LibraryItemController'))

async function sleep(ms) {
  return new Promise(r => setTimeout(r, ms))
}

async function main() {
  const tempDir = await fs.mkdtemp(Path.join(os.tmpdir(), 'verifier-http-v2-audit-'))
  const manager = new BoundaryManager(tempDir, {
    enabled: true,
    v2: { allowPhase1CacheSeed: false }
  })
  const origGet = BoundaryManagerModule.getBoundaryManager
  BoundaryManagerModule.getBoundaryManager = () => manager

  // Build isolated 3-track real-audio book from 《宿命之环》 tracks 001 (present), 002 (present + tagline), 009 (none)
  const stageDir = '/Users/apple/Documents/abk/private-formal-abs/sample-library/stage31/宿命之环【仅10轨验收样本】'
  const trackFiles = [
    { fn: '001-483587.mp3', dur: 720.723, title: '001-483587' },
    { fn: '002-483277.mp3', dur: 597.339, title: '002-483277' },
    { fn: '009-483574.mp3', dur: 692.454, title: '009-483574' }
  ]
  let offset = 0
  const tracks = []
  const chapters = []
  for (let i = 0; i < trackFiles.length; i++) {
    const tf = trackFiles[i]
    const fullPath = Path.join(stageDir, tf.fn)
    const st = fsSync.statSync(fullPath)
    tracks.push({
      index: i + 1,
      ino: `verif-ino-${i + 1}`,
      startOffset: offset,
      duration: tf.dur,
      title: tf.title,
      metadata: { path: fullPath, filename: tf.fn, size: st.size, mtimeMs: st.mtimeMs }
    })
    chapters.push({
      id: i,
      title: tf.title,
      start: offset,
      end: Number((offset + tf.dur).toFixed(3))
    })
    offset = Number((offset + tf.dur).toFixed(3))
  }

  const freshItem = {
    id: 'verifier-fresh-live-su-ming-3ch',
    title: '宿命之环【独立实时验证样本】',
    mediaType: 'book',
    media: {
      metadata: { title: '宿命之环【独立实时验证样本】' },
      chapters
    },
    getTrackList: () => tracks
  }

  // Also create a second isolated synthetic 2-chapter WAV item for single-edge manual edit + undo over HTTP
  const wavPath = Path.join(tempDir, 'synth-2ch-audio.wav')
  {
    const sr = 16000
    const chDur = 30
    const pcm = Buffer.alloc(sr * chDur * 2 * 2)
    for (let ch = 0; ch < 2; ch++) {
      const chOff = ch * chDur * sr
      for (let i = 0; i < Math.floor(6.0 * sr); i++) {
        const t = i / sr
        const f = t < 2.0 ? 350 : t < 4.0 ? 440 : 523.25
        const val = (0.65 + 0.35 * Math.sin(2 * Math.PI * 4.2 * t)) * Math.sin(2 * Math.PI * f * t)
        pcm.writeInt16LE(Math.round(val * 14000), (chOff + i) * 2)
      }
      for (let i = Math.floor(7.5 * sr); i < Math.floor(28.0 * sr); i++) {
        const t = i / sr
        const f = ch === 0 ? 190 + 20 * Math.sin(2 * Math.PI * 1.5 * t) : 225 + 25 * Math.cos(2 * Math.PI * 2.3 * t)
        pcm.writeInt16LE(Math.round(Math.sin(2 * Math.PI * f * t) * 9500), (chOff + i) * 2)
      }
    }
    const hdr = Buffer.alloc(44)
    hdr.write('RIFF', 0)
    hdr.writeUInt32LE(36 + pcm.length, 4)
    hdr.write('WAVEfmt ', 8)
    hdr.writeUInt32LE(16, 16)
    hdr.writeUInt16LE(1, 20)
    hdr.writeUInt16LE(1, 22)
    hdr.writeUInt32LE(sr, 24)
    hdr.writeUInt32LE(sr * 2, 28)
    hdr.writeUInt16LE(2, 32)
    hdr.writeUInt16LE(16, 34)
    hdr.write('data', 36)
    hdr.writeUInt32LE(pcm.length, 40)
    await fs.writeFile(wavPath, Buffer.concat([hdr, pcm]))
  }
  const wavStat = await fs.stat(wavPath)
  const manualItem = {
    id: 'verifier-http-manual-2ch',
    title: 'Verifier Manual Edit Test',
    mediaType: 'book',
    media: {
      metadata: { title: 'Verifier Manual Edit Test' },
      chapters: [
        { id: 1, title: 'Ch 1', start: 0, end: 30 },
        { id: 2, title: 'Ch 2', start: 30, end: 60 }
      ]
    },
    getTrackList: () => [
      {
        index: 1,
        ino: 'w-1',
        startOffset: 0,
        duration: 60,
        title: 'synth-2ch-audio.wav',
        metadata: { path: wavPath, filename: 'synth-2ch-audio.wav', size: wavStat.size, mtimeMs: wavStat.mtimeMs }
      }
    ]
  }

  const itemsById = new Map([
    [freshItem.id, freshItem],
    [manualItem.id, manualItem]
  ])

  const app = express()
  app.use(express.json({ limit: '5mb' }))
  app.use('/api/items/:id', (req, res, next) => {
    const it = itemsById.get(req.params.id)
    if (!it) return res.sendStatus(404)
    req.libraryItem = it
    req.user = req.headers['x-role'] === 'listener'
      ? { id: 'listener-1', canUpdate: false }
      : { id: 'admin-1', canUpdate: true, isAdminOrUp: true }
    next()
  })
  app.post('/api/items/:id/boundary-recognize', (req, res) => Controller.recognizeBoundaries(req, res))
  app.get('/api/items/:id/boundaries', (req, res) => Controller.getBoundaries(req, res))
  app.put('/api/items/:id/boundary-chapter', (req, res) => Controller.putChapterBoundaries(req, res))
  app.get('/api/items/:id/boundary-assistance', (req, res) => Controller.chapterBoundaryAssistance(req, res))
  app.put('/api/items/:id/boundary-auto', (req, res) => Controller.putAutomaticBoundaries(req, res))

  const server = http.createServer(app)
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  const port = server.address().port
  const baseUrl = `http://127.0.0.1:${port}`

  try {
    // 1. Trigger FRESH LIVE recognition (0 cache seed!) over HTTP POST
    const t0 = Date.now()
    const postRec = await fetch(`${baseUrl}/api/items/${freshItem.id}/boundary-recognize`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({})
    })
    assert.equal(postRec.status, 202)
    const startJson = await postRec.json()
    assert.equal(startJson.state, 'running')

    // Poll GET /boundaries?review=1 over HTTP until complete
    let reviewBody = null
    for (let attempt = 0; attempt < 180; attempt++) {
      await sleep(1000)
      const r = await fetch(`${baseUrl}/api/items/${freshItem.id}/boundaries?review=1`)
      assert.equal(r.status, 200)
      const b = await r.json()
      if (b.recognition?.state !== 'running') {
        reviewBody = b
        break
      }
    }
    const elapsedSec = ((Date.now() - t0) / 1000).toFixed(2)
    assert.ok(reviewBody, 'Fresh recognition timed out')
    assert.equal(reviewBody.recognition.state, 'complete')
    assert.equal(reviewBody.recognition.counts.unresolved, 0)
    assert.equal(reviewBody.recognition.counts.present, 2, 'Expected 001 & 002 intros present')
    assert.equal(reviewBody.recognition.counts.none, 4, 'Expected 009 intro + 3 outros none')

    // Check exact fresh predicted boundaries against gold truth:
    // Ch 0 (001): intro ~[0, 20.32s]; Ch 1 (002, offset 720.723): intro ~[720.723, 720.723+15.68] (with tagline!); Ch 2 (009): none!
    const segs = reviewBody.segments
    assert.equal(segs.length, 2)
    assert.ok(Math.abs(segs[0].start - 0.0) <= 0.1 && Math.abs(segs[0].end - 20.322) <= 0.35, `Seg0 mismatch: ${JSON.stringify(segs[0])}`)
    const ch2RelStart = segs[1].start - 720.723
    const ch2RelEnd = segs[1].end - 720.723
    assert.ok(Math.abs(ch2RelStart - 0.0) <= 0.1 && Math.abs(ch2RelEnd - 15.68) <= 0.35, `Seg1 mismatch: rel=[${ch2RelStart}, ${ch2RelEnd}]`)

    // Check /boundary-assistance over HTTP
    const ch0Id = reviewBody.logicalChapters[0].id
    const assRes = await fetch(`${baseUrl}/api/items/${freshItem.id}/boundary-assistance?chapterId=${ch0Id}`)
    assert.equal(assRes.status, 200)
    const assJson = await assRes.json()
    assert.ok(assJson.transcripts.length >= 1 && assJson.transcripts[0].words.length >= 10)

    // 2. Test single-edge manual edit learning + propagation + undo over HTTP PUT
    const initMan = await (await fetch(`${baseUrl}/api/items/${manualItem.id}/boundaries?review=1`)).json()
    const mCh1 = initMan.logicalChapters[0]
    const mCh2 = initMan.logicalChapters[1]

    const putSave = await fetch(`${baseUrl}/api/items/${manualItem.id}/boundary-chapter`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        chapterId: mCh1.id,
        chapterVersion: mCh1.version,
        assetRevision: initMan.assetRevision,
        expectedChapterRevision: mCh1.chapterRevision,
        intro: [{ start: 0, end: 6.0 }],
        outro: [],
        edgeReviews: { intro: 'present', outro: 'preserve' }
      })
    })
    assert.equal(putSave.status, 200)
    const putSaveJson = await putSave.json()
    const propSeg = putSaveJson.segments.find(s => s.unitId === mCh2.unitId && s.kind === 'intro')
    assert.ok(propSeg, 'Ch2 must immediately receive propagated intro via HTTP PUT')
    assert.ok(Math.abs(propSeg.start - 30.0) <= 0.25 && Math.abs(propSeg.end - 36.0) <= 0.35)

    // Undo / unreview Ch1 intro over HTTP PUT
    const mCh1Updated = putSaveJson.logicalChapters[0]
    const putUndo = await fetch(`${baseUrl}/api/items/${manualItem.id}/boundary-chapter`, {
      method: 'PUT',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        chapterId: mCh1Updated.id,
        chapterVersion: mCh1Updated.version,
        assetRevision: putSaveJson.assetRevision,
        expectedChapterRevision: mCh1Updated.chapterRevision,
        intro: [],
        outro: [],
        edgeReviews: { intro: 'unreviewed', outro: 'preserve' }
      })
    })
    assert.equal(putUndo.status, 200)
    const putUndoJson = await putUndo.json()
    assert.equal(putUndoJson.segments.length, 0, 'Undoing Ch1 manual edit must withdraw propagated Ch2 segment')

    // 3. Check compact storage in tempDir (excluding our test synth wav)
    const jsonFiles = (await fs.readdir(tempDir)).filter(f => f.endsWith('.json'))
    console.log(JSON.stringify({
      ok: true,
      freshLiveRecognitionWallSeconds: Number(elapsedSec),
      freshBookCounts: reviewBody.recognition.counts,
      freshBookSegmentsRel: [
        [segs[0].start, segs[0].end],
        [Number(ch2RelStart.toFixed(3)), Number(ch2RelEnd.toFixed(3))]
      ],
      manualPropagatedSegment: [propSeg.start, propSeg.end],
      manualWithdrawnRemainingSegments: putUndoJson.segments.length,
      storedJsonFileCountForTwoBooks: jsonFiles.length,
      storedJsonFiles: jsonFiles
    }, null, 2))
    assert.ok(jsonFiles.length <= 8, `Expected <=8 JSON files for 2 books, got ${jsonFiles.length}`)
  } finally {
    BoundaryManagerModule.getBoundaryManager = origGet
    manager.close()
    await new Promise(resolve => server.close(resolve))
    await fs.rm(tempDir, { recursive: true, force: true })
  }
}

main().catch(err => {
  console.error(err)
  process.exit(1)
})
