"use strict";

class VoxelView {
  constructor(canvas) {
    this.canvas = canvas;
    this.azimuth = -0.7;
    this.elevation = 0.55;
    this.zoom = 1;
    this.voxel = 0.15;
    this.cells = [];
    this.markers = [];
    this.pointer = null;
    this.observer = new ResizeObserver(() => this.draw());
    this.observer.observe(canvas);
    canvas.addEventListener("pointerdown", event => {
      this.pointer = [event.clientX, event.clientY];
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      if (!this.pointer) return;
      this.azimuth += (event.clientX - this.pointer[0]) * .013;
      this.elevation = Math.min(1.53, Math.max(.08, this.elevation + (event.clientY - this.pointer[1]) * .01));
      this.pointer = [event.clientX, event.clientY];
      this.draw();
    });
    for (const event of ["pointerup", "lostpointercapture"]) {
      canvas.addEventListener(event, () => { this.pointer = null; });
    }
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      this.zoom = Math.min(5, Math.max(.4, this.zoom * Math.exp(-event.deltaY * .0015)));
      this.draw();
    }, { passive: false });
    canvas.addEventListener("dblclick", () => {
      this.azimuth = -.7;
      this.elevation = .55;
      this.zoom = 1;
      this.draw();
    });
  }

  set(cells, markers, voxel, empty) {
    this.cells = cells;
    this.markers = markers;
    this.voxel = voxel || .15;
    this.empty = empty;
    this.draw();
  }

  draw() {
    const canvas = this.canvas;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = "11px system-ui, sans-serif";
    if (!this.cells.length && !this.markers.length) {
      ctx.fillStyle = "#74654a";
      ctx.fillText(this.empty || "等待地图数据", 12, h - 12);
      return;
    }
    const low = [-.65, -.65, 0], high = [.65, .65, .45];
    for (const p of [...this.cells, ...this.markers.map(marker => marker.position)]) {
      for (let i = 0; i < 3; i++) {
        low[i] = Math.min(low[i], p[i]);
        high[i] = Math.max(high[i], p[i]);
      }
    }
    const center = low.map((v, i) => (v + high[i]) / 2);
    const span = Math.hypot(...high.map((v, i) => v - low[i]));
    const scale = Math.min(w - 34, h - 25) * this.zoom / span;
    const a = Math.cos(this.azimuth), b = Math.sin(this.azimuth);
    const u = Math.sin(this.elevation), v = Math.cos(this.elevation);
    const project = ([x, y, z]) => {
      const dx = x - center[0], dy = y - center[1], dz = z - center[2];
      const forward = b * dx + a * dy;
      return [w / 2 + scale * (a * dx - b * dy), h / 2 + scale * (forward * u - dz * v), forward * v + dz * u];
    };
    const grid = [0.25, .5, 1, 2, 5, 10, 20, 50, 100].find(step => step * scale > 18) || 200;
    ctx.strokeStyle = "#e0d3b8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    const z = low[2];
    for (let x = Math.ceil(low[0] / grid) * grid; x <= high[0]; x += grid) {
      ctx.moveTo(...project([x, low[1], z]).slice(0, 2));
      ctx.lineTo(...project([x, high[1], z]).slice(0, 2));
    }
    for (let y = Math.ceil(low[1] / grid) * grid; y <= high[1]; y += grid) {
      ctx.moveTo(...project([low[0], y, z]).slice(0, 2));
      ctx.lineTo(...project([high[0], y, z]).slice(0, 2));
    }
    ctx.stroke();
    const side = Math.max(2, Math.min(14, this.voxel * scale * .9));
    const points = this.cells.map(p => [...project(p), p[3]]).sort((p, q) => p[2] - q[2]);
    ctx.globalAlpha = .78;
    for (const [x, y, , color] of points) {
      ctx.fillStyle = color;
      ctx.fillRect(x - side / 2, y - side / 2, side, side);
    }
    ctx.globalAlpha = 1;
    for (const marker of this.markers) {
      this.drawPose(ctx, project, marker, scale, w, h);
    }
    ctx.fillStyle = "#74654a";
    ctx.fillText(`网格 ${grid} m`, 10, h - 10);
  }

  drawPose(ctx, project, marker, scale, w, h) {
    const [x, y] = project(marker.position);
    const [px, py, pz] = marker.position;
    const length = Math.max(0.32, 33 / scale);
    const c = Math.cos(marker.heading), s = Math.sin(marker.heading);
    const axes = [
      ["X", "#cf4949", [px + c * length, py + s * length, pz]],
      ["Y", "#25875a", [px - s * length, py + c * length, pz]],
      ["Z", "#3265bd", [px, py, pz + length]],
    ];
    ctx.save();
    ctx.font = "bold 10px system-ui, sans-serif";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const [axis, color, point] of axes) {
      const [ex, ey] = project(point);
      const size = Math.hypot(ex - x, ey - y);
      if (size < 6) continue;
      const dx = (ex - x) / size, dy = (ey - y) / size;
      const head = Math.min(7, size * 0.35);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(ex, ey);
      ctx.lineTo(ex - dx * head + dy * head * 0.48, ey - dy * head - dx * head * 0.48);
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - dx * head - dy * head * 0.48, ey - dy * head + dx * head * 0.48);
      ctx.lineWidth = 5;
      ctx.strokeStyle = "#fff";
      ctx.stroke();
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = color;
      ctx.stroke();
      if (size >= 14) {
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "#fff";
        ctx.strokeText(axis, ex + dx * 8, ey + dy * 8);
        ctx.fillStyle = color;
        ctx.fillText(axis, ex + dx * 8, ey + dy * 8);
      }
    }
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, 2 * Math.PI);
    ctx.fillStyle = "#233e58";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    ctx.font = "bold 11px system-ui, sans-serif";
    const width = ctx.measureText(marker.id).width + 12;
    const labelX = Math.max(3, Math.min(w - width - 3, x - width / 2));
    const labelY = Math.max(3, Math.min(h - 22, y + 12));
    ctx.beginPath();
    ctx.roundRect(labelX, labelY, width, 18, 4);
    ctx.fillStyle = "#233e58";
    ctx.fill();
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#fff";
    ctx.fillText(marker.id, labelX + width / 2, labelY + 9);
    ctx.restore();
  }

  dispose() {
    this.observer.disconnect();
  }
}
