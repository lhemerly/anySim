// Exercise the compiled Blood controller directly, without a browser or GPU.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { openControls, scenes } from '../build/pages/controls.mjs'

const bytes = fs.readFileSync('build/pages/host/surface.wasm')
const study = JSON.parse(fs.readFileSync('build/pages/data/index.json'))
for (const reduced of [false, true]) {
  const app = await openControls(bytes, reduced)
  try {
    assert.equal(app.state.playing, !reduced)
    assert.equal(app.state.ghost, false)
    assert.equal(app.state.batch, 4096)
    for (const machine of [1, 0]) {
      const view = app.press('device', machine)
      assert.equal(view.gpu, machine ? 'radeon' : 't4')
      const data = study[view.gpu]
      for (const [i, scene] of scenes.entries()) {
        const set = data.scenes[scene]
        assert.equal(app.press('scene', i).scene, scene)
        const sizes = app.state.groups.batch.options
        assert.equal(sizes.length, machine ? 4 : 1)
        for (let b = 0; b < sizes.length; b++) {
          const { batch } = app.press('batch', b)
          for (const engine of data.engines) assert(set.rates[engine][batch].rate > 0)
        }
        app.press('batch', 0)
        const rms = app.press('chart', 1)
        assert(rms.accuracy && rms.batch === 4096 && rms.groups.batch.options.length === 1)
        app.press('chart', 0)
        for (let p = 0; p < 4; p++) assert.equal(app.press('peer', p).peer, p)
        assert.equal(app.press('ghost').ghost, false)
        const peak = app.press('probe', 3)
        assert(peak.ghost && !peak.playing && peak.peer === 0 && peak.probe === 3)
        assert(app.press('play').playing)
        assert.equal(app.press('rate', 2).rate, 1)
      }
    }
  } finally {
    app.close()
  }
}
console.log('Blood/Wasm controls passed for both motion preferences, GPUs, scenes and batch sizes.')
