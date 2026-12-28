// Optional end-to-end check. Supply a local or deployed URL and a Chromium binary.
const { chromium } = require('playwright-core')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const url = process.argv[2] || 'http://127.0.0.1:8231/'
const list = ['gait', 'stabilize', 'walker', 'stack', 'drop', 'cart', 'arm']
const format = (n) => Math.round(n).toLocaleString('en-US')
const data = JSON.parse(fs.readFileSync('build/pages/data/index.json'))
;(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
    headless: true,
    args: [
      '--disable-background-networking',
      '--disable-component-update',
      '--disable-extensions',
      '--disable-dev-shm-usage',
    ],
  })
  try {
    const pg = await browser.newPage({ viewport: { width: 1370, height: 950 }, reducedMotion: 'reduce' })
    pg.setDefaultTimeout(30000)
    const errors = []
    let movieRequests = 0
    pg.on('request', (req) => {
      if (req.url().includes('/media/anysim.mp4')) movieRequests++
    })
    pg.on('pageerror', (e) => errors.push(e.message))
    pg.on('console', (e) => {
      if (e.type() === 'error') errors.push(e.text().slice(0, 170))
    })
    pg.on('response', (r) => {
      if (r.status() >= 400) errors.push(r.url() + ' ' + r.status())
    })
    const ready = async (key) => pg.locator('[data-ready="' + key + '"]').waitFor()
    const click = async (k, i) =>
      pg
        .locator('#' + k + ' button')
        .nth(i)
        .click()
    await pg.goto(url)
    await ready('t4-gait')
    await pg.evaluate(() => document.fonts.ready)
    assert.equal(await pg.locator('#play').getAttribute('aria-label'), 'Play replay')
    assert.equal(await pg.locator('#rows tr').count(), 7)
    assert(await pg.locator('#gap').isHidden())
    assert(await pg.locator('#peer').isHidden())
    assert(await pg.locator('#differences').isHidden())
    assert.equal(movieRequests, 0, 'The video should wait for a viewer')
    for (const [i, gpu] of ['t4', 'radeon'].entries()) {
      await click('device', i)
      const entry = data[gpu]
      const ratios = await pg.locator('#multiples strong').allTextContents()
      assert.deepEqual(
        ratios,
        list.map((scene) => {
          const rates = entry.engines.map((engine) => entry.scenes[scene].rates[engine][4096].rate)
          return (
            (rates[0] / Math.max(...rates.slice(1))).toLocaleString('en-US', { maximumFractionDigits: 2 }) +
            '×'
          )
        }),
      )
      for (const [j, scene] of list.entries()) {
        await click('scene', j)
        await ready(gpu + '-' + scene)
        const match = entry.scenes[scene]
        const sizes = await pg.locator('#batch option').allTextContents()
        assert.equal(sizes.length, gpu === 't4' ? 1 : 4)
        for (const [b, label] of sizes.entries()) {
          if (sizes.length > 1) await pg.selectOption('#batch', { index: b })
          const batch = Number(label.replace(',', ''))
          const shown = await pg
            .locator('.measure')
            .evaluateAll((nodes) =>
              Object.fromEntries(nodes.map((n) => [n.dataset.engine, n.querySelector('output').textContent])),
            )
          for (const backend of entry.engines)
            assert.equal(shown[backend], format(match.rates[backend][batch].rate))
        }
        await click('chart', 1)
        assert(await pg.locator('#differences').isVisible())
        assert(await pg.locator('#ratios').isHidden())
        assert(await pg.locator('#batch').isDisabled())
        assert.equal(await pg.locator('.measure[data-engine="mujoco"] output').textContent(), 'Reference')
        await click('chart', 0)
        await pg.selectOption('#probe', '3')
        const gap = Number((await pg.locator('#gap').textContent()).split(' ')[1])
        assert(Math.abs(gap - match.quality.anysim.peak) < 0.006, [
          gpu,
          scene,
          gap,
          match.quality.anysim.peak,
        ])
        const check = await pg.evaluate(() => {
          const c = document.querySelector('#canvas')
          const px = c.getContext('2d').getImageData(0, 0, c.width, c.height).data
          return {
            shown: px.filter((v, i) => i % 4 === 3 && v > 190).length,
            frame: +document.querySelector('#timeline').value,
          }
        })
        const saved = JSON.parse(fs.readFileSync('build/pages/data/' + gpu + '-' + scene + '.json'))
        assert.equal(check.frame, saved.peak[1])
        assert(check.shown > 500)
        for (let n = 1; n < 4; n++) await pg.selectOption('#peer', String(n))
        await pg.selectOption('#probe', '1')
        if (process.env.SCREEN_DIR && i === 0)
          await pg.locator('#player').screenshot({ path: process.env.SCREEN_DIR + '/' + scene + '.png' })
      }
      console.log(
        gpu,
        '· 7 scenes, primary rates, reference overlays, all peak frames and distances verified.',
      )
    }
    await pg.locator('#ghost').click()
    assert(await pg.locator('#gap').isHidden())
    await pg.locator('#ghost').click()
    await pg.selectOption('#rate', '2')
    await pg.locator('#timeline').evaluate((el) => {
      el.value = 0
      el.dispatchEvent(new Event('input'))
    })
    await pg.locator('#play').click()
    await pg.waitForFunction(() => +document.querySelector('#timeline').value > 1)
    await pg.locator('#play').click()
    await pg.locator('#canvas').press('ArrowRight')
    await pg.locator('#reset').click()
    await pg.selectOption('#batch', { index: 0 })
    assert((await pg.locator('#ratio').textContent()).startsWith('MuJoCo CPU'))
    await click('device', 0)
    await ready('t4-arm')
    assert.equal(await pg.locator('#batch option:checked').textContent(), '4,096')
    for (const width of [1440, 1024, 961, 768, 390, 360, 320]) {
      await pg.setViewportSize({ width, height: 870 })
      await click('scene', 0)
      await ready('t4-gait')
      assert(
        await pg.evaluate(() => innerWidth === document.documentElement.scrollWidth),
        width + 'px overflow',
      )
      await pg.locator('#rows tr').last().locator('button').click()
      await ready('t4-arm')
      assert.equal(await pg.locator('#sceneName').textContent(), 'Two-link arm')
    }
    await pg.goto(url + '?gpu=radeon&scene=cart&worlds=1')
    await ready('radeon-cart')
    assert.equal(await pg.locator('#batch option:checked').textContent(), '1')
    await pg.locator('#full').click()
    await pg.locator('#tableBody tr').first().waitFor()
    assert.equal(await pg.locator('#worlds').inputValue(), '1')
    await pg.locator('#otherGPU').click()
    await pg.waitForFunction(() => document.querySelector('h1')?.textContent.includes('Tesla'))
    await pg.locator('#tableBody tr').first().waitFor()
    assert.equal(await pg.locator('#worlds').inputValue(), '4096')
    await pg.getByRole('link', { name: 'Explorer' }).click()
    await ready('t4-gait')
    await click('multiples', 1)
    await ready('t4-stabilize')
    assert.equal(await pg.locator('#multiples button.active strong').textContent(), '6.46×')
    await pg.locator('a.watch').click()
    assert.equal(new URL(pg.url()).hash, '#film')
    const video = pg.locator('#tour')
    const playing = async (time) =>
      pg.waitForFunction((start) => {
        const el = document.querySelector('#tour')
        return (
          el.readyState >= 2 &&
          !el.paused &&
          !el.seeking &&
          el.currentTime > start + 0.02 &&
          el.currentTime < start + 5
        )
      }, time)
    await pg.locator('#speedups').click()
    await playing(81)
    await video.evaluate((el) => {
      el.pause()
      el.textTracks[0].mode = 'showing'
    })
    const media = await video.evaluate((el) => [el.videoWidth, el.videoHeight, el.duration])
    assert.deepEqual(media, [1920, 1080, 102])
    await pg.waitForFunction(() => document.querySelector('#tour track').readyState === 2)
    const captions = await video.evaluate((el) =>
      [...el.querySelector('track').track.cues].map((c) => c.text),
    )
    assert(captions.some((c) => c.includes('MuJoCo Warp')))
    assert(captions.some((c) => c.includes('Genesis')))
    for (const chapter of await pg.locator('.chapters button').all()) {
      const at = Number(await chapter.getAttribute('data-at'))
      await chapter.click()
      await playing(at)
      await video.evaluate((el) => el.pause())
    }
    assert(movieRequests > 0)
    await pg.goto(url + '#speedups')
    await ready('t4-gait')
    await pg.waitForFunction(() => {
      const r = document.querySelector('#tour').getBoundingClientRect()
      return r.bottom > 0 && r.top < innerHeight
    })
    await video.focus()
    await pg.keyboard.press('Space')
    await playing(81)
    await video.evaluate((el) => {
      el.currentTime = 101.5
    })
    await pg.waitForFunction(() => document.querySelector('#tour').ended)
    console.log(
      'Film verified at 1080p with captions, lazy loading, six chapter buttons, direct speedups link and end playback.',
    )
    assert.deepEqual(errors, [])
    console.log('Passed playback, browser controls, 7 viewports, deep links and both standalone reports.')
  } finally {
    await browser.close()
  }
})().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
