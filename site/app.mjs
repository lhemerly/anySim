import { openControls, devices, scenes } from './controls.mjs'
import { makePlayer, decode } from './player.mjs'

const $ = (id) => document.getElementById(id)
const fmt = (n, dp = 0) => n.toLocaleString('en-US', { maximumFractionDigits: dp })
const short = (n) => (n >= 1e6 ? fmt(n / 1e6, 2) + 'M' : n >= 1e3 ? fmt(n / 1e3, 2) + 'k' : fmt(n, 1))
const diff = (n) =>
  n === 0 ? '0' : n < 0.001 ? n.toExponential(2) : n < 0.1 ? fmt(n, 4) : n < 10 ? fmt(n, 3) : fmt(n, 2)
const title = {
  anysim: 'anySim',
  mujoco: 'MuJoCo CPU',
  mjwarp: 'MuJoCo Warp',
  mjx: 'MJX / JAX',
  genesis: 'Genesis',
  'genesis-perf': 'Genesis perf.',
}
const icons = {
  t4: '<rect x="3" y="4" width="18" height="14" rx="2"/><circle cx="10" cy="11" r="4"/><path d="M17 9v4M7 18v2h8v-2"/>',
  radeon: '<rect x="2" y="4" width="20" height="14" rx="2"/><path d="M12 18v3m-5 0h10M6 8h5"/>',
  gait: '<path d="M3 7h13l4 3-1 3H6l-3-3zm0 0L2 4m4 9-2 4 3 3m12-7 2 4-2 3M9 13l2 3-1 4m5-7-1 4 2 3M16 7l1-3h4l1 4h-3"/>',
  stabilize:
    '<path d="M2 20h20M4 13h16v4H4zm8 0V4M8 6 6 8 4 6m12 0 2 2 2-2"/><circle cx="12" cy="4" r="1.5"/>',
  walker: '<path d="M4 6h16v6H4zm-1 3H1m3 3-1 3 2 5m4-8 1 4-1 4m6-8-1 4 2 4m4-8 2 4-1 4M7 9h1m8 0h1"/>',
  stack: '<path d="m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
  drop: '<circle cx="12" cy="12" r="5"/><path d="M3 21h18M9 2v2m6-2v2m-3-3v3"/>',
  cart: '<path d="M3 13h17v5H3zm9 0 5-9"/><circle cx="17" cy="4" r="1.5"/><circle cx="7" cy="20" r="1.5"/><circle cx="16" cy="20" r="1.5"/>',
  arm: '<path d="M3 21h11M7 18l5-10m3-1 4 4"/><circle cx="7" cy="18" r="2"/><circle cx="13" cy="6" r="2.5"/><circle cx="20" cy="12" r="2"/>',
}
const icon = (name) =>
  icons[name]
    ? '<svg width="19" height="19" viewBox="0 0 24 24" aria-hidden="true">' + icons[name] + '</svg>'
    : ''
const descriptions = {
  gait: 'Eight motors move the hips and knees in response to the robot’s state.',
  cart: 'A cart carries a 0.1 kg upright pole under a recorded sinusoidal force.',
  arm: 'Two hinged capsules swing under a changing torque on the second joint.',
  drop: 'A 1 kg sphere falls from about 0.70 m and hits the ground.',
  stack: 'Five 1 kg boxes settle with all ten box pairs and ground contacts enabled.',
  walker: 'Eight leg joints receive prerecorded torques as the feet contact the ground.',
  stabilize: 'A feedback controller balances the pole and scores motion, effort and survival.',
}
const player = makePlayer($('canvas'))
let app,
  study,
  state,
  sceneData,
  active,
  record = null,
  loading = '',
  frame = 0,
  stamp = 0,
  phase = 0,
  animation = 0
let visible = true
const ready = async (url, kind = 'json') => {
  const r = await fetch(url)
  if (!r.ok) throw Error(url + ' returned ' + r.status)
  return r[kind]()
}
const worldLabel = (n) => fmt(n) + (n === 1 ? ' world' : ' worlds')
const selected = () => active.engines[state.peer + 1]
const route = () => (state.gpu === 't4' ? 'study/colab/' : 'study/')
function drawControls() {
  const groups = state.groups
  for (const key of ['device', 'scene', 'chart']) {
    const host = $(key),
      group = groups[key]
    if (!host.children.length)
      group.options.forEach((c, i) => {
        const b = document.createElement('button')
        b.type = 'button'
        b.innerHTML = icon(key === 'scene' ? scenes[i] : key === 'device' ? devices[i] : '')
        b.append(c.name)
        b.addEventListener('click', () => press(key, i))
        host.append(b)
      })
    Array.from(host.children).forEach((b, i) => b.setAttribute('aria-pressed', i === group.index))
  }
  const current = $('scene').children[groups.scene.index]
  const row = $('scene')
  if (row.scrollWidth > row.clientWidth)
    row.scrollLeft = current.offsetLeft - row.offsetLeft - (row.clientWidth - current.offsetWidth) / 2
  for (const key of ['batch', 'peer', 'rate', 'probe']) {
    const host = $(key),
      group = groups[key]
    const labels = group.options.map((x) => x.name)
    if (host.dataset.labels !== labels.join('|')) {
      host.replaceChildren(...labels.map((s, i) => new Option(s, key === 'batch' ? s.replace(',', '') : i)))
      host.dataset.labels = labels.join('|')
    }
    host.selectedIndex = group.index
    host.disabled = labels.length === 1
    host.title = group.label
  }
  $('batch').nextElementSibling.textContent = state.batch === 1 ? 'world' : 'worlds'
  $('sceneName').textContent = groups.scene.label
  const name = state.playing ? 'Pause replay' : 'Play replay'
  $('play').setAttribute('aria-label', name)
  $('play').title = name
  $('play').innerHTML =
    '<svg width="17" height="17" viewBox="0 0 20 20" aria-hidden="true"><path d="' +
    (state.playing ? 'M4 3h4v14H4zm8 0h4v14h-4z' : 'M5 2v16l13-8z') +
    '"/></svg>'
  $('ghost').setAttribute('aria-pressed', state.ghost)
  $('peer').hidden = !state.ghost
  $('gap').hidden = !state.ghost
}

function compare() {
  const { rates, quality, frames, bodies } = sceneData
  const { batch, scene, accuracy, gpu } = state
  const ref = quality.anysim
  const engines = active.engines
  const rate = (e) => rates[e][batch].rate
  const val = (e) => (accuracy ? quality[e].rms : rate(e))
  const peers = engines.slice(1).sort((a, b) => (accuracy ? val(a) - val(b) : val(b) - val(a)))
  const fastest = peers[0]
  const multiple = rate('anysim') / rate(fastest)
  $('value').textContent = accuracy ? diff(ref.rms) : short(rate('anysim'))
  $('unit').textContent = accuracy ? 'mm vs MuJoCo CPU' : 'world-steps/s'
  $('ratio').innerHTML = accuracy
    ? 'anySim · <b>' + diff(ref.peak) + ' mm</b> peak displacement difference'
    : multiple >= 1
      ? 'anySim · <b>' + fmt(multiple, 2) + '×</b> the throughput of ' + title[fastest]
      : '<b>' + title[fastest] + '</b> leads anySim by ' + fmt(1 / multiple, 2) + '×'
  const high = Math.max(...engines.map(val))
  const flagged = (gpu === 't4' ? ['stack', 'gait', 'walker'] : ['gait', 'walker']).includes(scene)
  $('bars').replaceChildren()
  for (const e of ['anysim', ...peers]) {
    const x = val(e),
      r = rates[e][batch],
      q = quality[e]
    const div = document.createElement('div')
    div.className = 'measure'
    div.setAttribute('role', 'listitem')
    div.dataset.engine = e
    const name = title[e] + (flagged && ['mjx', 'mjwarp'].includes(e) ? '*' : '')
    div.title = accuracy
      ? diff(q.peak) + ' mm peak · ' + diff(q.angle) + '° rotation RMS'
      : 'p10–p90 · ' + fmt(r.low) + '–' + fmt(r.high) + ' steps/s · ' + fmt(r.ms, 3) + ' ms per rollout'
    div.innerHTML =
      '<span>' +
      name +
      '</span><div class="trace"><i class="' +
      (x ? '' : 'zero') +
      '" style="width:' +
      (x / high) * 100 +
      '%"></i></div><output>' +
      (accuracy ? (e === 'mujoco' ? 'Reference' : diff(x)) : fmt(x)) +
      '</output>'
    $('bars').append(div)
  }
  $('scaleNote').textContent = accuracy
    ? 'Lower is closer to native MuJoCo. Values in mm.'
    : 'Median of 9 runs · ' + worldLabel(batch)
  $('full').href = route() + 'dashboard.html#scene=' + scene + '&worlds=' + batch
  $('explain').textContent =
    worldLabel(batch) +
    ' · ' +
    bodies +
    (bodies === 1 ? ' body' : ' bodies') +
    ' · ' +
    (frames - 1) +
    ' steps'
  $('caption').textContent =
    accuracy && scene === 'gait'
      ? 'The torso traveled ' +
        fmt(Math.abs(ref.root) * 100, 2) +
        ' cm in anySim and ' +
        fmt(Math.abs(quality.mujoco.root) * 100, 2) +
        ' cm in native MuJoCo.'
      : descriptions[scene]
  const run = rates.anysim[batch]
  const metrics = accuracy
    ? [
        ['Position RMS', diff(ref.rms) + ' mm'],
        ['Peak difference', diff(ref.peak) + ' mm'],
        ['Rotation RMS', diff(ref.angle) + '°'],
      ]
    : [
        ['World-steps', fmt(batch * (frames - 1))],
        ['Rollout time', fmt(run.ms, run.ms < 1 ? 3 : 2) + ' ms'],
        ['Timed runs', '9'],
      ]
  metrics.forEach(([label, value], i) => {
    $('metric' + (i + 1)).textContent = label
    $('stat' + (i + 1)).textContent = value
  })
  $('batchNote').textContent =
    gpu === 't4'
      ? 'The T4 has peer measurements only at 4,096 worlds.'
      : 'On this desktop, native MuJoCo led all seven scenes at one world.'
}

function table() {
  const name = state.groups.device.label
  const engines = active.engines
  $('tableLabel').textContent = name + ' · 4,096 worlds · median world-steps/s'
  $('columns').innerHTML =
    '<tr><th>Environment</th>' +
    engines.map((e) => '<th>' + title[e] + '</th>').join('') +
    '<th>Ratio</th>' +
    (state.accuracy ? '<th>RMS (mm)</th>' : '') +
    '</tr>'
  $('rows').replaceChildren()
  $('ratios').hidden = state.accuracy
  $('differences').hidden = !state.accuracy
  $('multiples').replaceChildren()
  const ratios = scenes.map((s) => {
    const rates = engines.map((e) => active.scenes[s].rates[e][4096].rate)
    const best = Math.max(...rates.slice(1))
    return { rates, ratio: rates[0] / best, peer: engines[rates.indexOf(best, 1)] }
  })
  const maximum = Math.max(...ratios.map((r) => r.ratio))
  scenes.forEach((s, i) => {
    const entry = active.scenes[s]
    const { rates, ratio, peer } = ratios[i]
    const sceneTitle = state.groups.scene.options[i].name
    const row = document.createElement('tr')
    row.classList.toggle('active', s === state.scene)
    row.innerHTML =
      '<td><button type="button">' +
      sceneTitle +
      '</button></td>' +
      rates.map((n) => '<td>' + fmt(n) + '</td>').join('') +
      '<td>' +
      fmt(ratio, 2) +
      '×</td>' +
      (state.accuracy ? '<td>' + diff(entry.quality.anysim.rms) + '</td>' : '')
    const selectScene = () => {
      if (state.accuracy) press('chart', 0)
      if (state.batch !== 4096) press('batch', 3)
      press('scene', i)
      $('scene').children[i].focus({ preventScroll: true })
      $('explorer').scrollIntoView({ block: 'start' })
    }
    row.querySelector('button').onclick = selectScene
    $('rows').append(row)
    const jump = document.createElement('button')
    jump.type = 'button'
    jump.title = sceneTitle + ' vs ' + title[peer] + ' at 4,096 worlds'
    jump.setAttribute('aria-label', jump.title + ' · ' + fmt(ratio, 2) + '×')
    jump.classList.toggle('active', s === state.scene && state.batch === 4096)
    jump.innerHTML =
      '<span>' +
      sceneTitle +
      '</span><i><b style="width:' +
      (100 * ratio) / maximum +
      '%"></b></i><span>' +
      title[peer] +
      '</span><strong>' +
      fmt(ratio, 2) +
      '×</strong>'
    jump.onclick = selectScene
    $('multiples').append(jump)
  })
  $('tableNote').textContent =
    'Ratio compares anySim with the fastest other entry. ' +
    (state.accuracy ? 'RMS measures anySim position differences from native MuJoCo. ' : '') +
    '* ' +
    (state.gpu === 't4'
      ? 'Warp uses deterministic reductions on the stack and both quadruped tasks.'
      : 'The two quadruped tasks use fixed-order reductions in MJX.')
  $('timings').href = route() + 'results/throughput.csv'
  $('motion').href = route() + 'results/accuracy.csv'
  $('timings').download = state.gpu + '-throughput.csv'
  $('motion').download = state.gpu + '-accuracy.csv'
}

const L = 64,
  R = 483,
  Y = 136
function plot(host, values, axis, playhead) {
  const high = Math.max(...values) * 1.1
  const x = (i) => L + ((R - L) * i) / (values.length - 1),
    y = (v) => Y - ((Y - 13) * v) / high
  const path = values.map((v, i) => x(i) + ',' + y(v)).join(' ')
  const text = (a, b, s, align = 'middle') =>
    '<text x="' + a + '" y="' + b + '" text-anchor="' + align + '">' + s + '</text>'
  let svg =
    '<svg viewBox="0 0 508 172" aria-hidden="true"><defs><linearGradient id="' +
    host +
    '-fade" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#f66526" stop-opacity=".17"/><stop offset="1" stop-color="#f66526" stop-opacity=".01"/></linearGradient></defs>'
  for (let i = 0; i <= 3; i++) {
    const v = (high * i) / 3
    svg +=
      '<path d="M' +
      L +
      ' ' +
      y(v) +
      'H' +
      R +
      '" stroke="#e5e8ec"/>' +
      text(
        L - 10,
        y(v) + 4,
        !playhead ? short(v) : v === 0 ? '0' : v < 0.01 ? v.toExponential(1) : fmt(v, v >= 1 ? 1 : 3),
        'end',
      )
  }
  svg +=
    '<polygon points="' +
    L +
    ',' +
    Y +
    ' ' +
    path +
    ' ' +
    R +
    ',' +
    Y +
    '" fill="url(#' +
    host +
    '-fade)"/>' +
    '<polyline points="' +
    path +
    '" stroke="#eb5019" fill="none" stroke-width="2.3" stroke-linejoin="round"/>'
  axis.forEach(([i, s]) => {
    svg += text(x(i), 160, s)
  })
  if (playhead) {
    svg +=
      '<g id="needle"><path d="M0 7V136" stroke="#464d59" stroke-dasharray="4 3"/><circle r="4.3" fill="#ef521a" stroke="white" stroke-width="2"/></g>'
  } else
    for (let i = 0; i < values.length; i++) {
      svg +=
        '<circle cx="' +
        x(i) +
        '" cy="' +
        y(values[i]) +
        '" r="4" fill="#ef521a" stroke="white" stroke-width="1.5"><title>' +
        fmt(values[i]) +
        ' steps/s</title></circle>'
      svg += text(x(i), y(values[i]) - 8, short(values[i]))
    }
  $(host).innerHTML = svg + '</svg>'
  $(host).setAttribute(
    'aria-label',
    playhead
      ? 'Position RMS in millimeters by simulation time. Use the replay slider to seek.'
      : axis.map(([i, s]) => s + ' worlds, ' + fmt(values[i]) + ' steps per second').join('. '),
  )
}
function trends() {
  const sizes = [1, 128, 1024, 4096]
  plot(
    'scaling',
    sizes.map((n) => sceneData.rates.anysim[n].rate),
    sizes.map((n, i) => [i, fmt(n)]),
    false,
  )
  const n = sceneData.frames - 1
  plot(
    'trajectory',
    [0, ...sceneData.rms],
    [0, n / 4, n / 2, (3 * n) / 4, n].map((i) => [i, fmt(i / 60, 2) + 's']),
    true,
  )
}

function show(t, draw = true) {
  frame = t
  $('timeline').value = t
  const n = sceneData.frames - 1
  $('timeline').style.setProperty('--progress', (t / n) * 100 + '%')
  $('time').textContent = (t / 60).toFixed(2) + ' / ' + (n / 60).toFixed(2) + ' s'
  if (state.accuracy) {
    const v = t ? sceneData.rms[t - 1] : 0
    const needle = $('needle')
    needle.setAttribute('transform', 'translate(' + (L + ((R - L) * t) / n) + ' 0)')
    needle.querySelector('circle').setAttribute('cy', Y - ((Y - 13) * v) / (1.1 * Math.max(...sceneData.rms)))
    $('trajectory').title = 'Frame ' + t + ' · ' + diff(v) + ' mm RMS'
  }
  if (record) {
    if (draw) player.frame(t)
    if (state.ghost) $('gap').textContent = 'Δ ' + diff(player.gap()) + ' mm'
  }
}
function animate(now) {
  if (stamp) phase += Math.min(now - stamp, 100) * 0.06 * state.rate
  stamp = now
  const next = Math.min(sceneData.frames - 1, Math.floor(phase) % (sceneData.frames + 12))
  if (next !== frame) show(next)
  animation = requestAnimationFrame(animate)
}
function clock() {
  cancelAnimationFrame(animation)
  stamp = 0
  phase = frame
  if (record && state.playing && visible && !document.hidden && $('tour').paused)
    animation = requestAnimationFrame(animate)
}
function repaint() {
  if (record) {
    player.set(record, state, selected(), frame)
    const peak = record.peak[0]
    const opt = $('probe').options[3]
    opt.text = state.probe === 3 ? 'Peak · ' + peak : 'Peak difference'
    $('probe').title =
      state.probe === 3 ? 'World ' + peak + ' · peak difference vs native MuJoCo' : state.groups.probe.label
  }
  show(frame, false)
  clock()
}
async function load() {
  const key = state.gpu + '-' + state.scene
  loading = key
  record = null
  $('canvas').style.visibility = 'hidden'
  $('load').hidden = false
  $('load').textContent = 'Loading recorded poses…'
  $('timeline').max = sceneData.frames - 1
  frame = state.probe === 3 ? sceneData.frames - 1 : 0
  show(frame, false)
  clock()
  try {
    const data = await ready('data/' + key + '.json')
    if (key !== loading) return
    record = decode(data)
    if (state.probe === 3) frame = record.peak[1]
    $('canvas').style.visibility = 'visible'
    $('load').hidden = true
    repaint()
    $('player').dataset.ready = key
  } catch (e) {
    if (key !== loading) return
    console.error(e)
    $('load').textContent = 'Replay unavailable. Open the full report below.'
  }
}
function refresh() {
  active = study[state.gpu]
  sceneData = active.scenes[state.scene]
  drawControls()
  compare()
  table()
  trends()
  const link = new URL(location.href)
  link.searchParams.set('gpu', state.gpu)
  link.searchParams.set('scene', state.scene)
  link.searchParams.set('worlds', state.batch)
  if (state.accuracy) link.searchParams.set('metric', 'rms')
  else link.searchParams.delete('metric')
  history.replaceState(null, '', link)
}
function press(group, i = 0) {
  if (group === 'play' && !state.playing) $('tour').pause()
  const previous = state
  state = app.press(group, i)
  if (['device', 'scene', 'batch', 'chart'].includes(group)) refresh()
  else drawControls()
  if (state.gpu !== previous.gpu || state.scene !== previous.scene) {
    delete $('player').dataset.ready
    load()
  } else {
    if (group === 'probe' && state.probe === 3 && record) frame = record.peak[1]
    repaint()
  }
}
function seek(t) {
  if (state.playing) press('play')
  show(Math.min(sceneData.frames - 1, Math.max(0, t)))
}

async function start() {
  const [data, bytes] = await Promise.all([
    ready('data/index.json'),
    ready('host/surface.wasm', 'arrayBuffer'),
  ])
  study = data
  app = await openControls(bytes, matchMedia('(prefers-reduced-motion: reduce)').matches)
  const q = new URLSearchParams(location.search)
  if (q.get('gpu') === 'radeon') app.press('device', 1)
  if (scenes.includes(q.get('scene'))) app.press('scene', scenes.indexOf(q.get('scene')))
  if (q.get('metric') === 'rms') app.press('chart', 1)
  const b = app.state.groups.batch.options.findIndex(
    (x) => Number(x.name.replace(',', '')) === Number(q.get('worlds')),
  )
  if (b >= 0) app.press('batch', b)
  state = app.state
  for (const k of ['batch', 'peer', 'rate', 'probe']) $(k).onchange = (e) => press(k, e.target.selectedIndex)
  for (const k of ['play', 'ghost']) $(k).onclick = () => press(k)
  $('timeline').oninput = (e) => seek(Number(e.target.value))
  $('trajectory').onclick = (e) => {
    const rect = $('trajectory').querySelector('svg').getBoundingClientRect()
    seek(Math.round(((((e.clientX - rect.left) / rect.width) * 508 - L) / (R - L)) * (sceneData.frames - 1)))
  }
  $('reset').onclick = player.reset
  $('tour').addEventListener('play', clock)
  $('tour').addEventListener('pause', clock)
  document.addEventListener('visibilitychange', clock)
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    clock()
  }).observe($('player'))
  $('status').hidden = true
  $('explorer').hidden = false
  $('reports').hidden = false
  refresh()
  if (['#film', '#speedups'].includes(location.hash)) $('film').scrollIntoView({ block: 'center' })
  await load()
}
start().catch((e) => {
  console.error(e)
  $('status').hidden = false
  $('explorer').hidden = true
  $('reports').hidden = true
  $('statusText').textContent =
    'The interactive view could not load. The measurements are also available below.'
})
