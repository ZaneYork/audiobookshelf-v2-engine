// Source-time seconds, half-open intervals. Chapters never imply skip permission.
// v2 upgrade: Seamless cross-chapter coalescing (`it.start <= target + 0.08`)
// chains M4B/multi-track `outro_k -> intro_{k+1}` transitions across <=80ms frame/rounding jitter.

export const COALESCE_EPSILON = 0.08

export class BoundaryPolicy {
  constructor(manifest, assetRevision, duration, allowCompletion = false) {
    this.segments = []
    this.handled = new Set()
    this.visitedRanges = []
    this.manualPoints = new Set()
    this.lastSkip = null
    this.assetRevision = assetRevision
    this.duration = duration
    this.allowCompletion = allowCompletion
    this.revision = manifest?.manifestRevision
    if (
      !manifest ||
      !Array.isArray(manifest.segments) ||
      !Number.isFinite(manifest.duration) ||
      !Number.isFinite(duration) ||
      duration <= 0 ||
      manifest.version !== 1 ||
      manifest.enabled !== true ||
      manifest.state !== 'ready' ||
      manifest.assetRevision !== assetRevision ||
      !assetRevision ||
      Math.abs(manifest.duration - duration) > 0.05
    )
      return
    if (manifest.segments.some((s) => !s || typeof s !== 'object')) return
    const segments = manifest.segments
      .filter((s) => s.reviewStatus === 'approved')
      .slice()
      .sort((a, b) => a.start - b.start)
    const ids = new Set()
    let end = 0,
      skipped = 0
    for (const s of segments) {
      if (
        typeof s.id !== 'string' ||
        !s.id ||
        ids.has(s.id) ||
        !['intro', 'outro'].includes(s.kind) ||
        !Number.isFinite(s.start) ||
        !Number.isFinite(s.end) ||
        s.start < end - 1e-6 ||
        s.start < 0 ||
        s.end <= s.start ||
        s.end > duration
      )
        return
      ids.add(s.id)
      end = Math.max(end, s.end)
      skipped += s.end - s.start
    }
    if (skipped >= duration) return
    this.segments = segments
    this.duration = duration
  }

  manualSeek(time) {
    if (Number.isFinite(time) && time >= 0 && time <= this.duration) this.manualPoints.add(time)
    // Session-long bypass: intentional revisits remain listenable even after pausing.
    for (const s of this.segments) if (s.start <= time && time < s.end) this.handled.add(s.id)
    this.lastSkip = null
  }

  updated(manifest) {
    const next = new BoundaryPolicy(manifest, this.assetRevision, this.duration, this.allowCompletion)
    const visited = [...this.visitedRanges, ...this.segments.filter((s) => this.handled.has(s.id))]
      .sort((a, b) => a.start - b.start)
      .reduce((ranges, s) => {
        const last = ranges[ranges.length - 1]
        if (last && s.start <= last.end + COALESCE_EPSILON) last.end = Math.max(last.end, s.end)
        else ranges.push({ start: s.start, end: s.end })
        return ranges
      }, [])
    next.visitedRanges = visited
    next.manualPoints = new Set(this.manualPoints)
    for (const s of next.segments) {
      if (
        visited.some((v) => s.start < v.end && v.start < s.end) ||
        [...next.manualPoints].some((t) => s.start <= t && t < s.end)
      ) {
        next.handled.add(s.id)
      }
    }
    next.lastSkip = this.lastSkip
    return next
  }

  failed(action) {
    if (this.lastSkip !== action) return
    action.ids.forEach((id) => this.handled.delete(id))
    this.lastSkip = null
  }

  action(time, playing, blocked = false) {
    if (!playing || blocked || !Number.isFinite(time)) return null
    const s = this.segments.find((it) => it.start <= time && time < it.end && !this.handled.has(it.id))
    if (!s) return null
    let target = s.end
    const ids = [s.id]
    for (const it of this.segments) {
      if (ids.includes(it.id) || this.handled.has(it.id)) continue
      if (it.start >= target - 1e-6 && it.start <= target + COALESCE_EPSILON) {
        target = it.end
        ids.push(it.id)
      }
    }
    if (target >= this.duration && (!this.allowCompletion || s.kind !== 'outro')) return null
    // Commit before issuing async seek, so buffered/repeated callbacks cannot loop.
    ids.forEach((id) => this.handled.add(id))
    this.lastSkip = {
      from: time,
      target,
      ids,
      manifestRevision: this.revision,
      complete: target === this.duration,
    }
    return this.lastSkip
  }

  undo() {
    const skip = this.lastSkip
    this.lastSkip = null
    return skip?.from ?? null
  }
}
