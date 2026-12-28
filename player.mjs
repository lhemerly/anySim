// Orthographic replay. Each shape uses the measured center and wxyz quaternion
// at a saved tick. Only the view and the surface finish are synthesized.
const TAU = 2 * Math.PI
const clamp = (x, a, b) => Math.max(a, Math.min(b, x))
const mix = (a, b, t) => a + (b - a) * t
const color = (a, v) => 'rgb(' + a.map((k) => clamp(Math.round(k * v), 0, 255)).join(',') + ')'
const copper = [239, 81, 24],
  steel = [141, 159, 178],
  charcoal = [67, 82, 101]

export function decode(raw) {
  const runs = {}
  for (const [name, s] of Object.entries(raw.runs)) {
    const bytes = Uint8Array.from(atob(s), (c) => c.charCodeAt(0))
    const view = new DataView(bytes.buffer)
    runs[name] = Float32Array.from({ length: bytes.length / 4 }, (_, i) => view.getFloat32(4 * i, true))
  }
  return { ...raw, runs }
}

function bodyAt(source, run, probe, t, i) {
  const off = 7 * ((probe * source.frames + t) * source.bodies.length + i)
  return source.runs[run].subarray(off, off + 7)
}
export function frameGap(source, peer, probe, t) {
  return (
    1000 *
    Math.max(
      ...source.bodies.map((_, i) => {
        const a = bodyAt(source, 'anysim', probe, t, i),
          b = bodyAt(source, peer, probe, t, i)
        return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
      }),
    )
  )
}

function geometry(shape, pose, project) {
  const [x, y, z, w, i, j, k] = pose
  const point = (a, b, c) =>
    project(
      x + (1 - 2 * (j * j + k * k)) * a + 2 * (i * j - k * w) * b + 2 * (i * k + j * w) * c,
      y + 2 * (i * j + k * w) * a + (1 - 2 * (i * i + k * k)) * b + 2 * (j * k - i * w) * c,
      z + 2 * (i * k - j * w) * a + 2 * (j * k + i * w) * b + (1 - 2 * (i * i + j * j)) * c,
    )
  const [type, a, b, c] = shape
  const points =
    type === 'box'
      ? Array.from({ length: 8 }, (_, n) => point(n & 1 ? a : -a, n & 2 ? b : -b, n & 4 ? c : -c))
      : [point(0, 0, -b), point(0, 0, b)]
  return { type, points, r: type === 'box' ? 0 : a, center: project(x, y, z), pose }
}

export function makePlayer(canvas) {
  const ctx = canvas.getContext('2d')
  let scene,
    source,
    probe,
    peer,
    tick = 0,
    ghost = true,
    yaw = 0.62,
    pitch = 0.36
  let width, height, cx, cy, scale, project, view, anchor
  function line(p, q, stroke, w = 1) {
    ctx.beginPath()
    ctx.moveTo(...p.slice(0, 2))
    ctx.lineTo(...q.slice(0, 2))
    ctx.strokeStyle = stroke
    ctx.lineWidth = w
    ctx.stroke()
  }
  function circle(p, r, fill) {
    ctx.fillStyle = fill
    ctx.beginPath()
    ctx.arc(p[0], p[1], r, 0, TAU)
    ctx.fill()
  }
  function polygon(pts, fill, edge, w = 1) {
    ctx.beginPath()
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)))
    ctx.closePath()
    if (fill) {
      ctx.fillStyle = fill
      ctx.fill()
    }
    if (edge) {
      ctx.lineWidth = w
      ctx.strokeStyle = edge
      ctx.stroke()
    }
  }
  function fit() {
    if (!source) return
    width = canvas.clientWidth
    height = canvas.clientHeight
    if (!width || !height) return
    const dpr = Math.min(2.5, devicePixelRatio || 1)
    canvas.width = Math.round(dpr * width)
    canvas.height = Math.round(dpr * height)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    const ca = Math.cos(yaw),
      sa = Math.sin(yaw),
      ct = Math.cos(pitch),
      st = Math.sin(pitch)
    view = (x, y, z) => [ca * x + sa * y, (sa * x - ca * y) * st - ct * z, (sa * x - ca * y) * ct + st * z]
    let x0 = Infinity,
      x1 = -Infinity,
      y0 = Infinity,
      y1 = -Infinity
    // Stable camera over the full rollout. Never move it to follow a single body.
    for (const name of ['anysim', peer]) {
      for (let t = 0; t < source.frames; t++)
        source.bodies.forEach((shape, i) => {
          const g = geometry(shape, bodyAt(source, name, probe, t, i), view)
          for (const [x, y] of g.points) {
            x0 = Math.min(x0, x - g.r)
            x1 = Math.max(x1, x + g.r)
            y0 = Math.min(y0, y - g.r)
            y1 = Math.max(y1, y + g.r)
          }
        })
    }
    const top = width < 440 ? 64 : 65
    const room = height - top - 36
    scale = Math.min((width * 0.79) / (x1 - x0), room / (y1 - y0))
    cx = width * 0.5 - (x1 + x0) * 0.5 * scale
    cy = top + room * 0.5 - (y1 + y0) * 0.5 * scale
    project = (...xyz) => {
      const [x, y, d] = view(...xyz)
      return [cx + x * scale, cy + y * scale, d]
    }
  }
  function grid() {
    ctx.save()
    const step = [0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5].find((x) => x * scale >= 32) || 10
    const floor = source.ground ? 0 : scene === 'arm' ? -0.92 : -0.083
    const p = project(0, 0, floor)
    const lines = Math.min(
      65,
      Math.ceil((width + height) / (scale * step * Math.max(0.15, Math.sin(pitch)))),
    )
    const reach = lines * step
    const tint = ctx.createRadialGradient(
      width * 0.5,
      p[1],
      0,
      width * 0.5,
      p[1],
      Math.max(height * 0.86, width * 0.68),
    )
    tint.addColorStop(0, '#92aec950')
    tint.addColorStop(0.58, '#92aec921')
    tint.addColorStop(1, '#92aec900')
    ctx.strokeStyle = tint
    ctx.lineWidth = 0.8
    ctx.beginPath()
    for (let i = -lines; i <= lines; i++) {
      const a = i * step
      for (const [u, v] of [
        [project(a, -reach, floor), project(a, reach, floor)],
        [project(-reach, a, floor), project(reach, a, floor)],
      ]) {
        ctx.moveTo(u[0], u[1])
        ctx.lineTo(v[0], v[1])
      }
    }
    ctx.stroke()
    if (scene === 'cart' || scene === 'stabilize') {
      for (const y of [-0.065, 0.065]) {
        line(project(-2, y, floor), project(2, y, floor), '#10151c', 5)
        line(project(-2, y, floor), project(2, y, floor), '#728195', 2)
      }
    }
    // Soft contact shadows on the display floor, computed from body centers.
    source.bodies.forEach((shape, i) => {
      const [x, y, z] = bodyAt(source, 'anysim', probe, tick, i)
      const q = project(x, y, floor)
      const r = scale * (shape[1] * 1.8 + (z - floor) * 0.28)
      ctx.save()
      ctx.translate(q[0], q[1])
      ctx.scale(1, Math.sin(pitch))
      const shade = ctx.createRadialGradient(0, 0, 0, 0, 0, r)
      shade.addColorStop(0, 'rgba(2,5,9,' + clamp(0.75 - (z - floor) * 0.75, 0.05, 0.65) + ')')
      shade.addColorStop(1, '#02050900')
      circle([0, 0], r, shade)
      ctx.restore()
    })
    ctx.restore()
  }
  function axes() {
    const base = [width < 430 ? 32 : 43, height - 47]
    ctx.save()
    ctx.font = '500 10px Plex,monospace'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    for (const [x, y, z, c, label] of [
      [1, 0, 0, '#ff9163', 'X'],
      [0, 1, 0, '#8ce3ba', 'Y'],
      [0, 0, 1, '#83bbff', 'Z'],
    ]) {
      const [a, b] = view(x, y, z)
      const q = [base[0] + a * 21, base[1] + b * 21]
      line(base, q, c, 1.6)
      circle(q, 2.2, c)
      ctx.fillStyle = c
      ctx.fillText(label, q[0] + a * 10, q[1] + b * 11)
    }
    circle(base, 2.6, '#e9eef5')
    ctx.restore()
  }
  function box(g, index, wire) {
    const pts = g.points
    const faces = [
      [0, 2, 3, 1],
      [4, 5, 7, 6],
      [0, 1, 5, 4],
      [2, 6, 7, 3],
      [0, 4, 6, 2],
      [1, 3, 7, 5],
    ]
    for (const ids of faces) {
      const [a, b, c, d] = ids.map((i) => pts[i])
      const ux = b[0] - a[0],
        uy = b[1] - a[1],
        vx = d[0] - a[0],
        vy = d[1] - a[1]
      const area = ux * vy - uy * vx
      if (area >= 0) continue
      const points = [a, b, c, d]
      if (wire) {
        polygon(points, '#6ce5ef08', '#91f6ffbf', 1.2)
        continue
      }
      const center = a.map((x, i) => (x + c[i]) / 2)
      const dx = center[0] - g.center[0],
        dy = center[1] - g.center[1],
        dz = (center[2] - g.center[2]) * scale
      const intensity = 0.78 + (-0.35 * dx - 0.46 * dy + 0.12 * dz) / (Math.hypot(dx, dy, dz) || 1)
      const shade = scene === 'stack' && index % 2 === 0 ? steel : index === 1 ? steel : copper
      const grad = ctx.createLinearGradient(a[0], a[1], c[0], c[1])
      grad.addColorStop(0, color(shade, intensity * 1.1))
      grad.addColorStop(1, color(shade, intensity * 0.87))
      polygon(points, grad, '#0e131988', 1)
      const p = (u, v) => [a[0] + ux * u + vx * v, a[1] + uy * u + vy * v]
      if (Math.abs(area) > 350) {
        polygon(
          [p(0.018, 0.035), p(0.982, 0.035), p(0.982, 0.965), p(0.018, 0.965)],
          null,
          '#ffffff40',
          0.9,
        )
        line(a, b, '#ffffff88', 1)
      }
      if (Math.abs(area) > 900 && index === 0 && (scene === 'gait' || scene === 'walker')) {
        const U = Math.hypot(ux, uy),
          V = Math.hypot(vx, vy)
        const r = clamp(Math.min(U, V) * 0.049, 1.2, 3)
        for (const m of [0.07, 0.93])
          for (const n of [0.145, 0.855]) {
            const q = p(m, n)
            circle(q, r, '#722907')
            circle([q[0], q[1] - 0.4], r * 0.63, '#343841')
          }
        if (U > V * 1.3) {
          for (let j = 0; j < 6; j++)
            line(p(0.68 + j * 0.028, 0.33), p(0.67 + j * 0.028, 0.68), '#541e0c99', clamp(U * 0.012, 1, 3))
          line(p(0.16, 0.42), p(0.3, 0.42), '#fff1e4df', 2.7)
          line(p(0.16, 0.55), p(0.25, 0.55), '#fff1e4df', 2.7)
        }
      }
    }
  }
  function joint(p, r, base) {
    const grad = ctx.createRadialGradient(p[0] - r * 0.32, p[1] - r * 0.48, 0, p[0], p[1], r)
    grad.addColorStop(0, color(base, 1.55))
    grad.addColorStop(0.38, color(base, 1.1))
    grad.addColorStop(0.85, color(base, 0.55))
    grad.addColorStop(1, color(base, 0.35))
    circle(p, r, grad)
  }
  function round(g, index, wire) {
    let [p, q] = g.points
    if (q[2] < p[2]) [p, q] = [q, p]
    const r = g.r * scale,
      ux = q[0] - p[0],
      uy = q[1] - p[1],
      l = Math.hypot(ux, uy)
    if (wire) {
      ctx.beginPath()
      const theta = Math.atan2(uy, ux)
      ctx.arc(q[0], q[1], r, theta - Math.PI / 2, theta + Math.PI / 2)
      ctx.arc(p[0], p[1], r, theta + Math.PI / 2, theta + 1.5 * Math.PI)
      ctx.closePath()
      ctx.fillStyle = '#82e5eb12'
      ctx.fill()
      ctx.strokeStyle = '#91f6ffda'
      ctx.lineWidth = 1.3
      ctx.stroke()
      return
    }
    if (l < 0.01) {
      joint(p, r, copper)
      return
    }
    const nx = (uy / l) * r,
      ny = (-ux / l) * r
    const at = (t) => [mix(p[0], q[0], t), mix(p[1], q[1], t)]
    const material = (base) => {
      const v = ctx.createLinearGradient(p[0] - nx, p[1] - ny, p[0] + nx, p[1] + ny)
      for (const [t, f] of [
        [0, 0.45],
        [0.12, 0.78],
        [0.35, 1.38],
        [0.62, 1.02],
        [0.88, 0.65],
        [1, 0.4],
      ])
        v.addColorStop(nx < 0 ? 1 - t : t, color(base, f))
      return v
    }
    const alloy = scene === 'arm' && index === 0 ? copper : index % 2 ? steel : charcoal
    joint(p, r, charcoal)
    ctx.lineCap = 'butt'
    line(p, q, material(alloy), r * 2)
    for (const [a, b] of [
      [0, 0.1],
      [0.89, 1],
    ])
      line(at(a), at(b), material(charcoal), r * 2)
    line(at(0.12), at(0.18), material(copper), r * 2)
    line(at(0.82), at(0.875), material(copper), r * 2)
    joint(q, r, charcoal)
    circle(q, r * 0.6, '#16222e')
    joint(q, r * 0.47, copper)
  }
  function draw() {
    if (!source || !width || !height) return
    ctx.clearRect(0, 0, width, height)
    grid()
    for (const name of ghost ? ['anysim', peer] : ['anysim']) {
      const wire = name !== 'anysim'
      const objects = source.bodies.map((shape, i) => ({
        i,
        g: geometry(shape, bodyAt(source, name, probe, tick, i), project),
      }))
      objects.sort((a, b) => a.g.center[2] - b.g.center[2])
      ctx.save()
      ctx.lineJoin = 'round'
      if (wire) ctx.setLineDash([4, 4])
      for (const { i, g } of objects) (g.type === 'box' ? box : round)(g, i, wire)
      ctx.restore()
    }
    axes()
  }
  function reset() {
    const planar = ['cart', 'arm', 'stabilize'].includes(scene)
    yaw = planar ? 0.28 : 0.62
    pitch = planar ? 0.22 : 0.38
    fit()
    draw()
  }
  canvas.addEventListener('pointerdown', (e) => {
    if (!e.isPrimary) return
    canvas.setPointerCapture(e.pointerId)
    anchor = { x: e.clientX, y: e.clientY, yaw, pitch }
  })
  canvas.addEventListener('pointermove', (e) => {
    if (!anchor || !canvas.hasPointerCapture(e.pointerId)) return
    yaw = anchor.yaw + (e.clientX - anchor.x) * 0.011
    pitch = clamp(anchor.pitch + (e.clientY - anchor.y) * 0.008, 0.1, 1.25)
    fit()
    draw()
  })
  canvas.addEventListener('lostpointercapture', () => {
    anchor = null
  })
  canvas.addEventListener('keydown', (e) => {
    if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home'].includes(e.key)) return
    e.preventDefault()
    if (e.key === 'Home') {
      reset()
      return
    }
    yaw += (e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0) * 0.13
    pitch = clamp(pitch + (e.key === 'ArrowUp' ? 1 : e.key === 'ArrowDown' ? -1 : 0) * 0.1, 0.1, 1.25)
    fit()
    draw()
  })
  new ResizeObserver(() => {
    fit()
    draw()
  }).observe(canvas)
  return {
    set(data, state, other, frame) {
      const changed = source !== data
      const target = state.probe === 3 ? data.probes.indexOf(data.peak[0]) : state.probe
      const adjust = changed || peer !== other || probe !== target
      source = data
      scene = state.scene
      probe = target
      peer = other
      ghost = state.ghost
      tick = frame
      if (changed) reset()
      else {
        if (adjust) fit()
        draw()
      }
    },
    frame(t) {
      tick = t
      draw()
    },
    gap() {
      return frameGap(source, peer, probe, tick)
    },
    reset,
  }
}
