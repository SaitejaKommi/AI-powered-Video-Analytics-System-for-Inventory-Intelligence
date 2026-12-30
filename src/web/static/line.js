"use strict";
/**
 * Drag the two ends of the counting line over a still picture from the camera.
 * value() gives the current choice as the API wants it.
 */
function lineEditor(box, start, width, height) {
  const ends = [[start.line[0] * width, start.line[1] * height], [start.line[2] * width, start.line[3] * height]];
  const ways = { left: [-1, 0], right: [1, 0], up: [0, -1], down: [0, 1] };
  const normal = () => { const [[ax, ay], [bx, by]] = ends; return [by - ay, ax - bx]; };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  let side = Math.sign(dot(normal(), ways[start.in_direction])) || 1; // which side of the line is inside
  const circle = (i) => `<circle data-end="${i}" r="${20 * width / (box.clientWidth || width)}" tabindex="0" role="button"
    aria-label="${i ? "Second" : "First"} end of the line. Move with the arrow keys."/>`;
  box.innerHTML = `<svg viewBox="0 0 ${width} ${height}"><polygon class="area"/><line class="edge"/><line class="cut"/>
    <text>INSIDE</text><text>OUTSIDE</text>${circle(0)}${circle(1)}</svg>`;
  const svg = box.querySelector("svg");

  function paint() {
    const [a, b] = ends, n = normal().map((v) => v * side), length = Math.hypot(...n) || 1, unit = n.map((v) => v / length);
    // The part of the picture on the inside of the line, found by walking round its corners.
    const corners = [[0, 0], [width, 0], [width, height], [0, height]], area = [];
    const depth = (p) => dot([p[0] - a[0], p[1] - a[1]], unit);
    corners.forEach((p, i) => {
      const q = corners[(i + 1) % 4], dp = depth(p), dq = depth(q);
      if (dp >= 0) area.push(p);
      if (dp * dq < 0) area.push([p[0] + (q[0] - p[0]) * dp / (dp - dq), p[1] + (q[1] - p[1]) * dp / (dp - dq)]);
    });
    svg.querySelector(".area").setAttribute("points", area.map((p) => p.join()).join(" "));
    for (const line of svg.querySelectorAll("line"))
      Object.entries({ x1: a[0], y1: a[1], x2: b[0], y2: b[1] }).forEach(([k, v]) => line.setAttribute(k, v));
    svg.querySelectorAll("circle").forEach((c, i) => { c.setAttribute("cx", ends[i][0]); c.setAttribute("cy", ends[i][1]); });
    svg.querySelectorAll("text").forEach((word, i) => {
      const away = width / 9 * (i ? -1 : 1), x = (a[0] + b[0]) / 2 + unit[0] * away, y = (a[1] + b[1]) / 2 + unit[1] * away;
      word.setAttribute("x", Math.max(width * .1, Math.min(width * .9, x)));
      word.setAttribute("y", Math.max(height * .08, Math.min(height * .95, y)));
      word.setAttribute("font-size", width / 26);
    });
  }

  function move(i, x, y) {
    ends[i] = [Math.max(0, Math.min(width, x)), Math.max(0, Math.min(height, y))];
    paint();
  }
  let held = null;
  svg.addEventListener("pointerdown", (e) => {
    if (e.target.dataset.end === undefined) return;
    held = Number(e.target.dataset.end);
    e.target.setPointerCapture(e.pointerId);
  });
  svg.addEventListener("pointermove", (e) => {
    if (held === null) return;
    const area = svg.getBoundingClientRect();
    move(held, (e.clientX - area.left) * width / area.width, (e.clientY - area.top) * height / area.height);
  });
  for (const end of ["pointerup", "pointercancel"]) svg.addEventListener(end, () => { held = null; });
  svg.addEventListener("keydown", (e) => {
    const way = ways[e.key.replace("Arrow", "").toLowerCase()], i = Number(e.target.dataset.end);
    if (!way) return;
    e.preventDefault();
    move(i, ends[i][0] + way[0] * width / 100, ends[i][1] + way[1] * height / 100);
  });
  paint();
  return {
    swap() { side = -side; paint(); },
    value() {
      const n = normal().map((v) => v * side);
      const way = Object.keys(ways).reduce((best, w) => dot(n, ways[w]) > dot(n, ways[best]) ? w : best);
      return { line: [ends[0][0] / width, ends[0][1] / height, ends[1][0] / width, ends[1][1] / height], in_direction: way };
    },
  };
}
