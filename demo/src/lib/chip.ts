import { batch } from './chip-batch';
// Public parser output: material flag, parent name and opposite corners.
export type Box = [number, string, number, number, number, number, number, number];
type Pt = [number, number];
const layers = ['POLY1', 'MET1', 'MET2', 'MET3'];
const dyes = ['#bbacdf', '#74d9c5', '#ffda85', '#ff9f64'];
const level = (b: Box) => layers.findIndex((l) => b[1].includes(l));
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const round = (n: number) => +n.toFixed(6);
const plan = Math.PI / 2;

function overlaps(boxes: Box[]) {
  const wires = boxes.filter((b) => level(b) >= 0);
  return wires
    .flatMap((low) =>
      wires.flatMap((high) => {
        const x = Math.max(low[2], high[2]),
          y = Math.max(low[3], high[3]);
        const X = Math.min(low[5], high[5]),
          Y = Math.min(low[6], high[6]);
        if (high[4] <= low[7] || x >= X || y >= Y) return [];
        return [{ low, high, x, y, X, Y, gap: round(high[4] - low[7]), area: round((X - x) * (Y - y)) }];
      }),
    )
    .sort((a, b) => a.gap - b.gap || b.area - a.area);
}

export function mountChip(root: HTMLElement) {
  const get = <E extends HTMLElement = HTMLElement>(q: string) => root.querySelector<E>(q)!;
  const canvas = get<HTMLCanvasElement>('canvas'),
    ctx = canvas.getContext('2d')!;
  const cut = get<HTMLInputElement>('#cut'),
    glass = get<HTMLInputElement>('#glass');
  const layer = get<HTMLSelectElement>('#isolate'),
    wire = get<HTMLSelectElement>('#wire');
  const status = get('#status'),
    hint = get('#hint'),
    tally = get('#tally'),
    count = get('#count');
  const cache = new Map<string, Box[]>(),
    targets: { path: Path2D; name: string }[] = [];
  let mode = 'stack',
    boxes: Box[] = [],
    pairs: ReturnType<typeof overlaps> = [],
    which = 0,
    request = 0;
  let angle = 0.66,
    tilt = 0.51,
    frame = 0,
    motion = 0;
  let gpu: ReturnType<typeof batch>,
    attempted = false;
  let detail: Box | undefined;
  let pick: ((u: number, v: number) => Box | undefined) | undefined;
  function queue() {
    if (!frame) frame = requestAnimationFrame(render);
  }
  function turn(a: number, t: number) {
    cancelAnimationFrame(motion);
    const initial = angle,
      elevation = tilt,
      start = performance.now();
    const delta = Math.atan2(Math.sin(a - angle), Math.cos(a - angle));
    function step(now: number) {
      const p = clamp((now - start) / 850, 0, 1),
        v = p * p * (3 - 2 * p);
      angle = initial + delta * v + (mode === 'crossings' ? 0.42 * Math.sin(Math.PI * v) : 0);
      tilt = elevation + (t - elevation) * v;
      queue();
      if (p < 1) motion = requestAnimationFrame(step);
    }
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
      angle = a;
      tilt = t;
      queue();
    } else motion = requestAnimationFrame(step);
  }
  function render() {
    frame = 0;
    if (!boxes.length) return;
    const big = mode === 'benchmark',
      pair = mode === 'crossings' ? pairs[which] : undefined;
    const narrow = canvas.clientWidth < 530;
    const w = 1440,
      h = narrow ? 1190 : 790;
    if (canvas.height !== h) canvas.height = h;
    const floor = big ? 0 : -0.1,
      limit = floor + ((big ? 15.94 : 7.50955) * cut.valueAsNumber) / 100;
    const center = big ? (detail ? 3 : 23.4) : 2.5;
    const originX = detail ? (detail[2] + detail[5]) / 2 : center;
    const originY = detail ? (detail[3] + detail[6]) / 2 : center;
    const originZ = detail ? (detail[4] + Math.min(limit, detail[7])) / 2 : 0;
    const co = Math.cos(angle),
      si = Math.sin(angle),
      up = Math.sin(tilt),
      fwd = Math.cos(tilt);
    const along = (Math.abs(si) + Math.abs(co)) * center * 2;
    const topDown = tilt > 1.48;
    const focus = detail ? originZ : pair ? (pair.low[4] + pair.high[7]) / 2 : (limit + floor) / 2;
    const height = detail ? 4.4 : pair ? pair.high[7] - pair.low[4] : limit - floor;
    const sc = Math.min(
      (pair ? w * 0.7 : big ? w * 0.89 : w * 0.73) / along,
      (h - (narrow ? 252 : 144)) / Math.max(0.1, along * up + height * fwd),
    );
    const midY = h * 0.54;
    function pt(x: number, y: number, z: number): Pt {
      x -= originX;
      y -= originY;
      return [w / 2 + sc * (x * co - y * si), midY + sc * ((x * si + y * co) * up - (z - focus) * fwd)];
    }
    function line(pts: Pt[], color: string, width: number) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      pts.forEach((p) => ctx.lineTo(...p));
      ctx.stroke();
    }
    const bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 0, w * 0.5, h * 0.47, w * 0.65);
    bg.addColorStop(0, '#294b47');
    bg.addColorStop(0.62, '#142b2a');
    bg.addColorStop(1, '#091918');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);
    if (tilt > 0.09) {
      for (let j = -24; j <= 24; j++) {
        const v = (j * center) / 5,
          tint = j % 5 ? '#bdeddd12' : '#bdeddd20';
        line(
          [
            pt(originX + v, originY - 6 * center, detail ? originZ - 2.2 : floor),
            pt(originX + v, originY + 6 * center, detail ? originZ - 2.2 : floor),
          ],
          tint,
          1.25,
        );
        line(
          [
            pt(originX - 6 * center, originY + v, detail ? originZ - 2.2 : floor),
            pt(originX + 6 * center, originY + v, detail ? originZ - 2.2 : floor),
          ],
          tint,
          1.25,
        );
      }
    }
    targets.length = 0;
    const visible = pair
      ? [pair.low, pair.high]
      : boxes.filter(
          (b) =>
            b[4] < limit &&
            (!detail ||
              (Math.abs((b[2] + b[5]) / 2 - originX) <= 2.5 &&
                Math.abs((b[3] + b[6]) / 2 - originY) <= 2.5 &&
                Math.abs((b[4] + b[7]) / 2 - originZ) <= 1.85)) &&
            (b[0] ? !layer.value || b[1].includes(layer.value) : glass.checked),
        );
    const wires = big ? [] : visible.filter((b) => level(b) >= 0);
    const n = visible.reduce((a, b) => a + b[0], 0);
    const fmt = (v: number) => v.toLocaleString('en-US');
    function text(q: HTMLElement, str: string) {
      if (q.textContent !== str) q.textContent = str;
    }
    text(get('#height'), cut.value + '%');
    text(get('#plan'), topDown ? '3D view' : 'Top view');
    text(
      count,
      big
        ? fmt(visible.length) + ' blocks'
        : pair
          ? layers[level(pair.high)] + ' over ' + layers[level(pair.low)]
          : wires.length + (wires.length === 1 ? ' wire' : ' wires') + ' visible',
    );
    text(
      tally,
      fmt(n) +
        (n === 1 ? ' conductor' : ' conductors') +
        (!big && !pair && !layer.value ? ' incl. substrate' : '') +
        ' · ' +
        fmt(visible.length - n) +
        ' insulation blocks',
    );
    if (big) {
      // Intersect a ray perpendicular to the display with every visible box.
      // The largest depth on the ray is the face closest to the camera.
      pick = (u, v) => {
        const dx = (u - w / 2) / sc,
          dy = (v - midY) / sc;
        const base = [
          originX + co * dx + si * up * dy,
          originY - si * dx + co * up * dy,
          focus - fwd * dy,
        ];
        const vec = [si * fwd, co * fwd, up];
        let best = -Infinity,
          hit: Box | undefined;
        for (const b of visible) {
          let a = -Infinity,
            z = Infinity;
          for (let k = 0; k < 3; k++) {
            const lo = (b[2 + k] as number) - base[k],
              hi = (k === 2 ? Math.min(limit, b[7]) : (b[5 + k] as number)) - base[k];
            if (Math.abs(vec[k]) < 1e-9) {
              if (lo > 0 || hi < 0) {
                a = Infinity;
                break;
              }
              continue;
            }
            a = Math.max(a, Math.min(lo / vec[k], hi / vec[k]));
            z = Math.min(z, Math.max(lo / vec[k], hi / vec[k]));
          }
          if (z >= a && z > best) {
            best = z;
            hit = b;
          }
        }
        return hit;
      };
      if (detail) {
        const [metal, , x, y, z, X, Y, Z] = detail;
        text(
          hint,
          (metal ? 'Conductor' : 'Insulation') +
            ' · ' +
            [X - x, Y - y, Z - z].map(round).join(' × ') +
            ' file units. Showing nearby blocks only. Tap another block to recenter.',
        );
        text(count, fmt(visible.length) + ' local blocks');
      } else {
        text(
          hint,
          'Copper marks conductors. Blue marks insulation. Tap any block to inspect its neighborhood, or lower the slice to see inside.',
        );
        if (gpu?.(ctx, angle, tilt, sc, focus, limit, glass.checked, midY)) return;
      }
    } else if (pair) {
      text(get('#pair-name'), which + 1 + ' of ' + pairs.length);
      text(get('#reveal'), tilt > 0.6 ? 'Show the gap' : 'Look from above');
      text(
        hint,
        tilt > 0.6
          ? 'These two wires overlap in the top view. Do they touch?'
          : 'The gap is ' +
              pair.gap +
              ' in the file’s length units. ' +
              pair.high[1] +
              ' passes above ' +
              pair.low[1] +
              ' without touching it.',
      );
    } else {
      const names = wires.map((b) => b[1]),
        selected = wires.find((b) => b[1] === wire.value);
      if (wire.dataset.items !== names.join(',')) {
        wire.dataset.items = names.join(',');
        wire.replaceChildren(
          new Option('Tap a wire or choose here', ''),
          ...names.map((s) => new Option(s, s)),
        );
        wire.disabled = !names.length;
        wire.value = selected?.[1] || '';
      }
      const canFollow = !selected || pairs.some((p) => p.low === selected || p.high === selected);
      get<HTMLButtonElement>('#find').disabled = !canFollow;
      text(get('#find'), canFollow ? 'Show a crossing' : 'No crossings');
      if (selected) {
        const [, , x, y, z, X, Y, Z] = selected;
        const links = pairs.filter((p) => p.low === selected || p.high === selected).length;
        text(
          hint,
          'Size ' +
            [X - x, Y - y, Z - z].map(round).join(' × ') +
            ' at (' +
            [x, y, z].join(', ') +
            ') in file units. ' +
            links +
            (links === 1 ? ' crossing.' : ' crossings.'),
        );
      } else
        text(
          hint,
          wires.length
            ? 'Drag to rotate. Tap a wire to see its size, or lower the slice to uncover the wiring underneath.'
            : 'Raise the slice to reveal the wires.',
        );
    }
    const depth = (b: Box) => ((b[2] + b[5]) * si + (b[3] + b[6]) * co) * fwd + (b[4] + b[7]) * up;
    visible.sort((a, b) =>
      big ? depth(a) - depth(b) : a[4] - b[4] || a[0] - b[0] || depth(a) - depth(b),
    );
    function polygon(p: Pt[]) {
      const shape = new Path2D();
      shape.moveTo(...p[0]);
      for (let i = 1; i < p.length; i++) shape.lineTo(...p[i]);
      shape.closePath();
      return shape;
    }
    function top(b: Box, z: number) {
      return [pt(b[2], b[3], z), pt(b[5], b[3], z), pt(b[5], b[6], z), pt(b[2], b[6], z)];
    }
    const copper = ['#ffb579', '#a65130', '#dd7540'],
      blue = ['#6ca4ad', '#335660', '#417681'];
    const colors = [
      ['#bcabe3', '#695795', '#917abd'],
      ['#86e0c6', '#28756f', '#4eaa99'],
      ['#ffe1a0', '#a8733a', '#daa867'],
      copper,
    ];
    const substrate = ['#3e5e5e', '#122322', '#284542'];
    for (const b of visible) {
      const [metal, name, x, y, z, X, Y, Z] = b,
        levelIndex = level(b),
        base = levelIndex < 0 && metal && !big;
      const h1 = pair ? Z : Math.min(Z, limit);
      const cap = top(b, h1),
        bottom = top(b, z);
      const selected = big ? detail === b : !pair && name === wire.value;
      const palette = big ? (metal ? copper : blue) : base ? substrate : colors[levelIndex];
      const target = !big && levelIndex >= 0 ? new Path2D() : null;
      function face(indices: number[], k: number) {
        const p = indices.map((i) => (i < 4 ? cap[i] : bottom[i - 4])),
          shape = polygon(p);
        if (big) {
          ctx.fillStyle = selected ? ['#fff3ae', '#e4923b', '#ffb750'][k] : palette[k];
          ctx.fill(shape);
          if (detail) {
            ctx.strokeStyle = selected ? '#fffde9' : '#12242255';
            ctx.lineWidth = selected ? 3 : 1;
            ctx.stroke(shape);
          }
          return;
        }
        if (!metal) {
          const opacity = Z - z > 0.15;
          ctx.fillStyle = k ? '#80ccce09' : '#a2eeec06';
          ctx.fill(shape);
          if (opacity) {
            ctx.strokeStyle = '#a1dfde42';
            ctx.lineWidth = 1.2;
            ctx.stroke(shape);
          }
          return;
        }
        target?.addPath(shape);
        const grad = ctx.createLinearGradient(...p[0], ...p[2]);
        grad.addColorStop(0, palette[k]);
        grad.addColorStop(0.48, palette[k === 1 ? 2 : 0]);
        grad.addColorStop(1, palette[k]);
        ctx.fillStyle = grad;
        ctx.fill(shape);
        const shine = ctx.createLinearGradient(...p[0], ...p[2]);
        shine.addColorStop(0, '#0000001f');
        shine.addColorStop(0.26, '#ffffff05');
        shine.addColorStop(0.5, k ? '#00000027' : '#fffce698');
        shine.addColorStop(0.73, '#ffffff0c');
        shine.addColorStop(1, '#0000001f');
        ctx.fillStyle = shine;
        ctx.fill(shape);
        if (!k && !base) {
          const alongX = X - x > Y - y;
          for (let j = 1; j < 32; j++) {
            const u = x + ((X - x) * j) / 32,
              v = y + ((Y - y) * j) / 32;
            line(
              alongX ? [pt(x, v, h1), pt(X, v, h1)] : [pt(u, y, h1), pt(u, Y, h1)],
              j % 3 ? '#fffcee1d' : '#16080016',
              0.9,
            );
          }
        }
        ctx.lineWidth = selected ? 4 : k ? 1.2 : 1.8;
        ctx.strokeStyle = selected ? '#fffcdb' : base ? '#86a8a8' : '#fff5dc99';
        ctx.stroke(shape);
        if (selected) {
          ctx.fillStyle = '#fff2b44a';
          ctx.fill(shape);
        }
      }
      if (detail && !selected) ctx.globalAlpha = 0.54;
      if (!big && metal) {
        if (!pair && wire.value && !selected && levelIndex >= 0) ctx.globalAlpha = 0.24;
        if (base) {
          ctx.save();
          ctx.fillStyle = '#030a09';
          ctx.shadowColor = '#000c';
          ctx.shadowBlur = 42;
          ctx.shadowOffsetY = 18;
          ctx.fill(polygon(bottom));
          ctx.restore();
        }
      }
      face(si > 0 ? [1, 2, 6, 5] : [3, 0, 4, 7], 1);
      face(co > 0 ? [2, 3, 7, 6] : [0, 1, 5, 4], 2);
      face([0, 1, 2, 3], 0);
      if (base) {
        ctx.save();
        ctx.clip(polygon(cap));
        for (let j = 0; j <= 20; j++) {
          line([pt(j / 4, 0, 0), pt(j / 4, 5, 0)], '#ddffff23', 1);
          line([pt(0, j / 4, 0), pt(5, j / 4, 0)], '#ddffff23', 1);
        }
        for (const m of wires) {
          ctx.shadowColor = '#000b';
          ctx.shadowBlur = 8 + 6 * m[4];
          ctx.shadowOffsetX = -m[4] * 7;
          ctx.shadowOffsetY = m[4] * 7;
          ctx.fillStyle = '#03161455';
          ctx.fill(polygon(top(m, 0)));
        }
        ctx.restore();
      }
      ctx.globalAlpha = 1;
      if (target) targets.push({ path: target, name });
    }
    if (big) {
      if (detail) {
        const a = pt(originX, originY, originZ);
        ctx.beginPath();
        ctx.arc(...a, sc * 1.23, 0, Math.PI * 2);
        ctx.strokeStyle = '#fff9d9';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      return;
    }
    ctx.textBaseline = 'middle';
    if (pair) {
      const { low, high, x, y, X, Y, gap } = pair;
      if (tilt > 0.6) {
        const patch = polygon([
          pt(x, y, high[7]),
          pt(X, y, high[7]),
          pt(X, Y, high[7]),
          pt(x, Y, high[7]),
        ]);
        ctx.lineWidth = 3;
        ctx.strokeStyle = '#fffedd';
        ctx.setLineDash([8, 5]);
        ctx.fillStyle = '#fffde966';
        ctx.fill(patch);
        ctx.stroke(patch);
        ctx.setLineDash([]);
      } else {
        const a = pt((x + X) / 2, (y + Y) / 2, low[7]),
          b = pt((x + X) / 2, (y + Y) / 2, high[4]);
        const right = Math.max(
          ...top(low, low[7])
            .concat(top(high, high[4]))
            .map((v) => v[0]),
        );
        const u = Math.min(w - (narrow ? 187 : 152), right + 27);
        ctx.setLineDash([7, 7]);
        for (const p of [a, b]) line([p, [u, p[1]]], '#fff8daac', 2);
        ctx.setLineDash([]);
        line(
          [
            [u, a[1]],
            [u, b[1]],
          ],
          '#fff9db',
          3,
        );
        for (const p of [a, b])
          line(
            [
              [u - 10, p[1]],
              [u + 10, p[1]],
            ],
            '#fff9db',
            3,
          );
        ctx.fillStyle = '#fff4d6';
        ctx.font = '600 ' + (narrow ? 44 : 32) + 'px system-ui';
        ctx.fillText(String(gap), u + 22, (a[1] + b[1]) / 2);
      }
    } else if (!topDown && !wire.value) {
      const labels = layers.flatMap((l, i) => {
        const blocks = wires.filter((b) => level(b) === i);
        if (!blocks.length) return [];
        const p = blocks.flatMap((b) => top(b, Math.min(b[7], limit))).sort((a, b) => b[0] - a[0])[0];
        return [{ l, i, p }];
      });
      ctx.font = '500 ' + (narrow ? 44 : 24) + 'px monospace';
      labels.forEach(({ l, i, p }, j) => {
        const x = w - (narrow ? 178 : 136),
          y = midY + ((labels.length - 1) / 2 - j) * (narrow ? 114 : 96);
        const color = dyes[i];
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(...p, 5, 0, Math.PI * 2);
        ctx.fill();
        line([p, [x - 42, y], [x - 12, y]], color, 1.6);
        ctx.fillText(l, x, y);
      });
    }
  }
  function reset() {
    cancelAnimationFrame(motion);
    const big = mode === 'benchmark',
      cross = mode === 'crossings';
    detail = undefined;
    pick = undefined;
    get('#overview').hidden = true;
    get('#focus-block').hidden = !big;
    get('.chip-depth').hidden = false;
    get('.check').hidden = false;
    wire.value = layer.value = '';
    cut.value = big ? '100' : '52';
    glass.checked = true;
    angle = cross ? 0 : 0.66;
    tilt = cross ? plan : 0.51;
    get('#layer-tools').hidden = cross;
    get('#inspect').hidden = cross || big;
    get('#pair-tools').hidden = !cross;
    get('#find').hidden = big;
    get('#plan').hidden = cross;
    canvas.setAttribute(
      'aria-label',
      cross
        ? 'Overlapping projections. Use arrows to rotate or show the gap.'
        : big
          ? 'Synthetic geometry. Use arrows to rotate.'
          : 'Tap a wire to measure it. Use arrows to rotate.',
    );
    queue();
  }
  async function load(next: string, selected = '') {
    const id = ++request,
      key = next === 'benchmark' ? 'benchmark' : 'stack';
    try {
      if (!cache.has(key)) {
        status.hidden = false;
        status.textContent = 'Loading geometry…';
        const res = await fetch(root.dataset.root + key + '.json');
        if (!res.ok) throw Error();
        cache.set(key, await res.json());
      }
      if (id !== request) return;
      boxes = cache.get(key)!;
      mode = next;
      if (key === 'stack') {
        pairs = overlaps(boxes);
        which = selected
          ? Math.max(
              0,
              pairs.findIndex((p) => p.low[1] === selected || p.high[1] === selected),
            )
          : 0;
      } else if (!attempted) {
        attempted = true;
        try {
          gpu = batch(boxes);
        } catch {
          gpu = undefined;
        }
      }
      status.hidden = true;
      for (const name of ['stack', 'crossings', 'benchmark'])
        get('#' + name).setAttribute('aria-pressed', String(mode === name));
      reset();
    } catch {
      if (id === request) {
        status.hidden = false;
        status.textContent = 'Geometry unavailable. Choose the example to retry.';
      }
    }
  }
  for (const name of ['stack', 'crossings', 'benchmark']) get('#' + name).onclick = () => load(name);
  function focusBlock(b: Box | undefined) {
    detail = b;
    pick = undefined;
    get('#overview').hidden = !b;
    get('#focus-block').hidden = !!b;
    get('.chip-depth').hidden = !!b;
    get('.check').hidden = !!b;
    queue();
  }
  get('#overview').onclick = () => focusBlock(undefined);
  get('#focus-block').onclick = () => {
    const b =
      pick?.(canvas.width / 2, canvas.height * 0.54) ??
      boxes.find((b) => b[4] < (15.94 * cut.valueAsNumber) / 100 && (b[0] || glass.checked));
    if (b) focusBlock(b);
  };
  get('#find').onclick = () => load('crossings', wire.value);
  get('#restore').onclick = () => {
    which = 0;
    reset();
  };
  get('#plan').onclick = () => (tilt > 1.48 ? turn(0.66, 0.51) : turn(0, plan));
  get('#reveal').onclick = () => (tilt > 0.6 ? turn(0, 0) : turn(0, plan));
  for (const [id, change] of [
    ['#prevpair', -1],
    ['#nextpair', 1],
  ] as const)
    get(id).onclick = () => {
      which = (which + change + pairs.length) % pairs.length;
      queue();
    };
  cut.oninput = glass.onchange = wire.onchange = queue;
  layer.onchange = () => {
    wire.value = '';
    glass.checked = !layer.value;
    if (layer.value) cut.value = '52';
    queue();
  };
  let x = 0,
    y = 0,
    travel = 0;
  canvas.onpointerdown = (e) => {
    cancelAnimationFrame(motion);
    canvas.setPointerCapture(e.pointerId);
    x = e.clientX;
    y = e.clientY;
    travel = 0;
  };
  function rotate(a: number, t: number) {
    cancelAnimationFrame(motion);
    angle += a;
    tilt = clamp(tilt + t, 0, plan);
    queue();
  }
  canvas.onpointermove = (e) => {
    if (!canvas.hasPointerCapture(e.pointerId)) return;
    const dx = e.clientX - x,
      dy = e.clientY - y;
    travel += Math.hypot(dx, dy);
    rotate(dx * 0.009, dy * 0.008);
    x = e.clientX;
    y = e.clientY;
  };
  canvas.onpointerup = (e) => {
    if (mode === 'crossings' || travel > 5) return;
    const r = canvas.getBoundingClientRect();
    const x = ((e.clientX - r.left) * canvas.width) / r.width,
      y = ((e.clientY - r.top) * canvas.height) / r.height;
    if (mode === 'benchmark') {
      const b = pick?.(x, y);
      if (b) focusBlock(b);
      return;
    }
    const selected =
      targets
        .slice()
        .reverse()
        .find((o) => ctx.isPointInPath(o.path, x, y))?.name || '';
    wire.value = wire.value === selected ? '' : selected;
    queue();
  };
  canvas.onkeydown = (e) => {
    if (!e.key.startsWith('Arrow')) return;
    e.preventDefault();
    rotate(
      e.key === 'ArrowLeft' ? -0.13 : e.key === 'ArrowRight' ? 0.13 : 0,
      e.key === 'ArrowUp' ? 0.12 : e.key === 'ArrowDown' ? -0.12 : 0,
    );
  };
  new ResizeObserver(queue).observe(canvas);
  load('stack');
}
