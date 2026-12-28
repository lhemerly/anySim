// Extract the exact replay subset already embedded in the offline reports.
// Summary files are verified against those reports before any data is written.
import fs from 'node:fs'
import path from 'node:path'
import assert from 'node:assert/strict'

const out = 'build/pages'
const repo = 'https://github.com/lhemerly/anySim/blob/main/'
const read = (f) => fs.readFileSync(f, 'utf8')
const save = (name, obj) => fs.writeFileSync(out + '/data/' + name + '.json', JSON.stringify(obj) + '\n')
const scenes = ['gait', 'stabilize', 'walker', 'stack', 'drop', 'cart', 'arm']
const batches = [1, 128, 1024, 4096]
const summary = {}
for (const [machine, sub, gpu] of [
  ['t4', 'colab', 'mjwarp'],
  ['radeon', '', 'mjx'],
]) {
  const base = path.join('benchmarks', sub)
  const dest = path.join(out, 'study', sub)
  const html = read(base + '/dashboard.html')
  const report = JSON.parse(read(base + '/results/summary.json'))
  const replays = JSON.parse(html.match(/^const replays=(.*);$/m)[1])
  assert.deepEqual(
    JSON.parse(html.match(/<script id="data" type="application\/json">(.*?)<\/script>/)[1]),
    report,
  )
  assert(report.complete && !report.missing.length)
  assert.equal(report.throughput.length, machine === 't4' ? 65 : 464)
  const engines = ['anysim', 'mujoco', gpu, 'genesis', 'genesis-perf']
  const items = {}
  for (const scene of scenes) {
    const replay = replays[scene]
    const rates = {},
      quality = {},
      runs = {}
    for (const engine of engines) {
      const sizes = {}
      for (const batch of batches) {
        const rows = report.throughput.filter(
          (x) => x.engine === engine && x.scene === scene && x.worlds === batch,
        )
        if (batch !== 4096 && machine === 't4' && engine !== 'anysim') {
          assert.equal(rows.length, 0)
          continue
        }
        assert.equal(rows.length, 1)
        const r = rows[0]
        assert(
          r.substeps === 4 &&
            r.iterations === 8 &&
            r.measured_samples === 9 &&
            r.intervals + 1 === replay.frames,
        )
        assert(
          r.median_steps_s > 0 && r.p10_steps_s <= r.median_steps_s && r.p90_steps_s >= r.median_steps_s,
        )
        sizes[batch] = {
          rate: r.median_steps_s,
          low: r.p10_steps_s,
          high: r.p90_steps_s,
          ms: r.median_rollout_ms,
        }
      }
      rates[engine] = sizes
      const q = report.accuracy.find((x) => x.engine === engine && x.scene === scene)
      assert.equal(q.probe_worlds, 101)
      assert(q.position_rms_mm >= 0 && q.position_max_mm >= q.position_rms_mm)
      quality[engine] = {
        rms: q.position_rms_mm,
        peak: q.position_max_mm,
        angle: q.angle_rms_deg,
        root: q.mean_end_x_m,
      }
      if (engine === 'anysim') assert.deepEqual(replay.peak, [q.peak_world, q.peak_interval])
      runs[engine] = replay.runs[engine]
      const bytes = Buffer.from(runs[engine], 'base64')
      assert.equal(bytes.length, replay.bodies.length * replay.probes.length * replay.frames * 28)
      for (let i = 0; i < bytes.length; i += 4) assert(Number.isFinite(bytes.readFloatLE(i)))
    }
    const rms = report.curves[scene].anysim.rms_mm
    assert.equal(rms.length, replay.frames - 1)
    assert(Math.abs(Math.sqrt(rms.reduce((s, x) => s + x * x, 0) / rms.length) - quality.anysim.rms) < 1e-6)
    items[scene] = { rates, quality, frames: replay.frames, bodies: replay.bodies.length, rms }
    save(machine + '-' + scene, { ...replay, runs })
  }
  summary[machine] = { engines, scenes: items }
  fs.mkdirSync(dest + '/results', { recursive: true })
  for (const f of ['throughput.csv', 'accuracy.csv', 'platform.json', 'samples.json']) {
    fs.copyFileSync(base + '/results/' + f, dest + '/results/' + f)
  }
  // Keep the downloadable dashboards self-contained. Use rendered Markdown
  // on GitHub for the hosted copies and link back to the Wasm explorer.
  const prefix = sub ? '../../' : '../'
  const hosted = html
    .replace(
      /href="([^"]+\.md)"/g,
      (_, file) => 'href="' + repo + path.posix.normalize(base + '/' + file) + '"',
    )
    .replace('</head>', '<link rel="icon" href="' + prefix + 'logo.svg" type="image/svg+xml"></head>')
    .replace('<nav>', '<nav><a href="' + prefix + '?gpu=' + machine + '">Explorer</a>')
  fs.writeFileSync(dest + '/dashboard.html', hosted)
}
save('index', summary)
console.log('14 scene replays and 70 matched configurations checked against the offline reports.')
