// Offline replay of three sampled worlds. Each vertex is projected from the
// actual COM transform at a recorded control tick. No interpolation or solver.
const setupPlayback = (() => {
  const colors = ['#007a5e', '#3557a7'];
  const leftNames = {
    anysim: 'anySim · 4 × 8',
    'anysim-4-16': 'anySim · 4 × 16',
    'anysim-8-32': 'anySim · 8 × 32',
    'anysim-16-8': 'anySim · 16 × 8',
  };
  const rightNames = {
    mujoco: 'MuJoCo CPU',
    mjx: 'MJX / JAX',
    mjwarp: 'MuJoCo Warp',
    genesis: 'Genesis',
    'genesis-perf': 'Genesis perf.',
    'mujoco-64': 'MuJoCo · 64 substeps',
  };
  const names = {
    cart: ['Cart', 'Pole'],
    arm: ['Upper link', 'Lower link'],
    drop: ['Sphere'],
    stack: ['Bottom', 'Box 2', 'Box 3', 'Box 4', 'Top'],
    walker: [
      'Torso',
      'Leg 1 upper',
      'Leg 1 lower',
      'Leg 2 upper',
      'Leg 2 lower',
      'Leg 3 upper',
      'Leg 3 lower',
      'Leg 4 upper',
      'Leg 4 lower',
    ],
  };
  const canvas = $('viewBody'),
    ctx = canvas.getContext('2d'),
    tick = $('frame');
  let scene,
    source,
    traces,
    bounds,
    peak,
    animation = 0;
  const labels = () => names[scene === 'stabilize' ? 'cart' : scene === 'gait' ? 'walker' : scene];
  const read = (encoded) => {
    const raw = atob(encoded),
      bytes = Uint8Array.from(raw, (x) => x.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({ length: raw.length / 4 }, (_, i) => view.getFloat32(4 * i, true));
  };
  const position = (run, t, i) => {
    const offset = ((Number($('probe').value) * source.frames + t) * source.bodies.length + i) * 7;
    return traces[run].subarray(offset, offset + 7);
  };
  const gaps = (t) =>
    source.bodies.map((_, i) => {
      const a = position(0, t, i),
        b = position(1, t, i);
      return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 1000;
    });

  // Project the support points of each primitive into a side view.
  function geometry(run, t, i) {
    const [px, , pz, w, x, y, z] = position(run, t, i);
    const point = (a, b, c) => [
      px + (1 - 2 * (y * y + z * z)) * a + 2 * (x * y - z * w) * b + 2 * (x * z + y * w) * c,
      pz + 2 * (x * z - y * w) * a + 2 * (y * z + x * w) * b + (1 - 2 * (x * x + y * y)) * c,
    ];
    const [kind, a, b, c] = source.bodies[i];
    if (kind !== 'box') return { points: [point(0, 0, -b), point(0, 0, b)], radius: a };
    const corners = [];
    for (const u of [-a, a]) for (const v of [-b, b]) for (const h of [-c, c]) corners.push(point(u, v, h));
    corners.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    function hull(points) {
      const curve = [];
      for (const p of points) {
        while (curve.length >= 2) {
          const [a, b] = curve.slice(-2);
          if ((b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0])) break;
          curve.pop();
        }
        curve.push(p);
      }
      return curve.slice(0, -1);
    }
    return { points: hull(corners).concat(hull(corners.reverse())), radius: 0 };
  }

  function frameBounds() {
    let x0 = Infinity,
      x1 = -Infinity,
      z0 = source.ground ? 0 : Infinity,
      z1 = -Infinity;
    peak = 0;
    for (let t = 0; t < source.frames; t++) {
      peak = Math.max(peak, ...gaps(t));
      for (let run = 0; run < 2; run++)
        source.bodies.forEach((_, i) => {
          const { points, radius } = geometry(run, t, i);
          for (const [x, z] of points) {
            x0 = Math.min(x0, x - radius);
            x1 = Math.max(x1, x + radius);
            z0 = Math.min(z0, z - radius);
            z1 = Math.max(z1, z + radius);
          }
        });
    }
    bounds = { cx: (x0 + x1) / 2, cz: (z0 + z1) / 2, w: x1 - x0, h: z1 - z0 };
  }

  function draw() {
    if (!source || !traces || $('player').hidden) return;
    const t = Number(tick.value),
      ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth,
      height = canvas.clientHeight;
    if (!width || !height) return;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const scale = Math.min((width - 58) / bounds.w, (height - 48) / bounds.h);
    const X = (x) => width / 2 + (x - bounds.cx) * scale,
      Z = (z) => height / 2 - (z - bounds.cz) * scale;
    const grid = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1].find((v) => v * scale > 26) || 1;
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#dfe9e8';
    ctx.setLineDash([]);
    ctx.beginPath();
    for (let x = X(0) % (grid * scale); x < width; x += grid * scale) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    for (let y = Z(0) % (grid * scale); y < height; y += grid * scale) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.stroke();
    if (source.ground) {
      ctx.fillStyle = '#dbe8e6';
      ctx.fillRect(0, Z(0), width, height - Z(0));
      ctx.fillStyle = '#759c94';
      ctx.fillRect(0, Z(0), width, 1.5);
    }
    ctx.font = '12px system-ui';
    ctx.fillStyle = '#4b696b';
    ctx.fillText('Grid ' + fmt(grid * 100) + ' cm', 10, 18);
    for (let run = 0; run < 2; run++) {
      // Track the center of the first moving body from the initial frame.
      ctx.setLineDash(run ? [4, 3] : []);
      ctx.strokeStyle = colors[run];
      ctx.lineWidth = 1.3;
      ctx.globalAlpha = 0.45;
      ctx.beginPath();
      for (let k = 0; k <= t; k++) {
        const p = position(run, k, 0);
        ctx.lineTo(X(p[0]), Z(p[2]));
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
      source.bodies.forEach((_, i) => {
        const { points, radius } = geometry(run, t, i);
        ctx.beginPath();
        if (radius) {
          const [[a, b], [c, d]] = points.map(([x, z]) => [X(x), Z(z)]);
          const angle = Math.atan2(d - b, c - a),
            r = radius * scale,
            h = Math.PI / 2;
          ctx.arc(a, b, r, angle + h, angle + 3 * h);
          ctx.arc(c, d, r, angle - h, angle + h);
        } else {
          points.forEach(([a, b]) => ctx.lineTo(X(a), Z(b)));
        }
        ctx.closePath();
        ctx.fillStyle = colors[run] + (run ? '0a' : '24');
        ctx.fill();
        ctx.strokeStyle = colors[run];
        ctx.lineWidth = run ? 1.8 : 2.2;
        ctx.stroke();
        const p = position(run, t, i);
        ctx.beginPath();
        ctx.arc(X(p[0]), Z(p[2]), run ? 2 : 3, 0, Math.PI * 2);
        ctx.fillStyle = colors[run];
        ctx.fill();
      });
    }
    const delta = gaps(t),
      rms = Math.sqrt(delta.reduce((sum, x) => sum + x * x, 0) / delta.length);
    $('poseRMS').textContent = dist(rms) + ' mm';
    $('poseMax').textContent = dist(Math.max(...delta)) + ' mm';
    $('stepTime').textContent = t + ' / ' + tick.max + ' · ' + (t / 60).toFixed(3) + ' s';
    delta.forEach((gap, i) => {
      const el = $('bodyBars').children[i];
      el.querySelector('i').style.width = (peak ? (100 * gap) / peak : 0) + '%';
      el.lastElementChild.textContent = dist(gap);
    });
  }

  function stop() {
    cancelAnimationFrame(animation);
    animation = 0;
    $('play').textContent = 'Play';
  }
  function loadFrameData() {
    stop();
    traces = [$('leftRun').value, $('rightRun').value].map((k) => read(source.runs[k]));
    frameBounds();
    draw();
  }
  $('play').onclick = () => {
    if (animation) return stop();
    if (tick.value === tick.max) tick.value = 0;
    const base = Number(tick.value),
      start = performance.now();
    $('play').textContent = 'Pause';
    draw();
    const next = (now) => {
      const t = Math.min(Number(tick.max), base + Math.floor(Math.max(0, now - start) * 0.015));
      if (t !== Number(tick.value)) {
        tick.value = t;
        draw();
      }
      if (t >= Number(tick.max)) stop();
      else animation = requestAnimationFrame(next);
    };
    animation = requestAnimationFrame(next);
  };
  tick.oninput = () => {
    stop();
    draw();
  };
  $('jump').onclick = () => {
    $('leftRun').value = 'anysim';
    $('rightRun').value = 'mujoco';
    $('probe').value = source.probes.indexOf(source.peak[0]);
    tick.value = source.peak[1];
    loadFrameData();
  };
  for (const id of ['leftRun', 'rightRun', 'probe']) $(id).onchange = loadFrameData;
  new ResizeObserver(draw).observe(canvas);
  return (current) => {
    if (current === scene) return;
    stop();
    scene = current;
    source = replays[scene];
    $('player').hidden = !source || !source.runs.anysim || !source.runs.mujoco;
    if ($('player').hidden) return;
    $('jump').hidden = !source.peak;
    const options = (choices) =>
      Object.entries(choices)
        .filter(([k]) => source.runs[k])
        .map(
          ([k, title]) =>
            '<option value="' +
            k +
            '">' +
            title +
            (k === 'mjx' && ['walker', 'gait'].includes(scene) ? '†' : '') +
            '</option>',
        )
        .join('');
    $('leftRun').innerHTML = options(leftNames);
    $('rightRun').innerHTML = options(rightNames);
    $('probe').innerHTML = source.probes
      .map((w, i) => '<option value="' + i + '">World ' + w + '</option>')
      .join('');
    $('bodyBars').innerHTML = labels()
      .map((label) => '<div><span>' + label + '</span><span class="track"><i></i></span><span></span></div>')
      .join('');
    tick.max = source.frames - 1;
    tick.value = tick.max;
    loadFrameData();
  };
})();
