"use strict";

// One request per device, even when both fleet views display its camera.
(() => {
  const feeds = new Map();
  const bindings = new WeakMap();

  function paint(image, canvas, boxes) {
    const width = image.clientWidth, height = image.clientHeight;
    canvas.hidden = !boxes.length || !width || !height;
    if (canvas.hidden) return;
    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    const ctx = canvas.getContext("2d");
    ctx.scale(pixelRatio, pixelRatio);
    // The image uses object-fit: contain, so the video may have black bars on either axis.
    const scale = Math.min(width / image.naturalWidth, height / image.naturalHeight);
    const w = image.naturalWidth * scale, h = image.naturalHeight * scale;
    const left = (width - w) / 2, top = (height - h) / 2;
    const font = Math.max(11, Math.min(15, Math.round(width / 33)));
    const tagHeight = font + 8;
    ctx.font = '600 ' + font + 'px "Segoe UI", "Microsoft YaHei", sans-serif';
    ctx.textBaseline = "middle";
    const tags = [];
    for (const { target, score, box, verified } of boxes) {
      const [x1, y1, x2, y2] = box;
      const x = left + x1 * w / 1000, y = top + y1 * h / 1000;
      const bw = (x2 - x1) * w / 1000, bh = (y2 - y1) * h / 1000;
      const color = verified ? "#42ed87" : "#ffce42";
      ctx.strokeStyle = "rgba(0,0,0,.65)";
      ctx.lineWidth = 4;
      ctx.strokeRect(x, y, bw, bh);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, bw, bh);
      const suffix = "  " + (score * 100).toFixed(1) + "%";
      const prefix = verified ? "✓ " : "";
      const name = Array.from(target);
      while (name.length > 1 && ctx.measureText(prefix + name.join("") + "…" + suffix).width + 12 > width) name.pop();
      const text = prefix + name.join("") + (name.length < Array.from(target).length ? "…" : "") + suffix;
      const tw = Math.min(width, Math.ceil(ctx.measureText(text).width) + 12);
      const tx = Math.max(0, Math.min(x - 1, width - tw));
      const positions = [y - tagHeight, y, y + bh, y + bh - tagHeight];
      const ty = positions.find(v => v >= 0 && v + tagHeight <= height && !tags.some(tag =>
        tx < tag.x + tag.w && tx + tw > tag.x && v < tag.y + tagHeight && v + tagHeight > tag.y
      )) ?? Math.max(0, Math.min(y, height - tagHeight));
      tags.push({ x: tx, y: ty, w: tw, text, color });
    }
    for (const tag of tags) {
      ctx.fillStyle = tag.color;
      ctx.fillRect(tag.x, tag.y, tag.w, tagHeight);
      ctx.fillStyle = "#111a17";
      ctx.fillText(tag.text, tag.x + 6, tag.y + tagHeight / 2, Math.max(1, tag.w - 12));
    }
  }

  function clear(image) {
    image.hidden = true;
    image.removeAttribute("src");
    image.parentElement.querySelector(".camera-overlay").hidden = true;
    image.parentElement.querySelector(".camera-placeholder").hidden = false;
  }

  async function display(image, frame) {
    if (!frame) return clear(image);
    image.src = frame.url;
    try {
      await image.decode();
    } catch {
      if (image.src === frame.url) clear(image);
      return;
    }
    if (image.src !== frame.url) return;
    image.hidden = false;
    image.parentElement.querySelector(".camera-placeholder").hidden = true;
    paint(image, image.parentElement.querySelector(".camera-overlay"), frame.boxes);
  }

  async function poll(feed) {
    if (feed.loading || document.hidden) return;
    feed.loading = true;
    let frame = null;
    try {
      const response = await fetch("/api/camera/" + encodeURIComponent(feed.id) + "?overlay=1",
        { signal: AbortSignal.timeout(2900) });
      if (!response.ok) throw Error();
      const blob = await response.blob();
      if (feeds.get(feed.id) !== feed) return;
      let boxes = [];
      try { boxes = JSON.parse(response.headers.get("X-Detections") || "[]"); } catch {}
      frame = { url: URL.createObjectURL(blob), boxes };
    } catch {
      // Clear old pixels and labels together on a lost camera.
    } finally {
      feed.loading = false;
    }
    if (feed.frame) URL.revokeObjectURL(feed.frame.url);
    feed.frame = frame;
    for (const image of feed.images) display(image, frame);
  }

  window.showCameraFeed = (image, id) => {
    const old = bindings.get(image);
    if (old && old.feed.id === id) return;
    if (old) {
      old.observer.disconnect();
      old.feed.images.delete(image);
      bindings.delete(image);
      if (!old.feed.images.size) {
        feeds.delete(old.feed.id);
        if (old.feed.frame) URL.revokeObjectURL(old.feed.frame.url);
      }
    }
    clear(image);
    if (!id) return;
    if (!feeds.has(id)) feeds.set(id, { id, images: new Set() });
    const feed = feeds.get(id);
    const observer = new ResizeObserver(() => {
      if (!image.hidden && feed.frame && image.src === feed.frame.url && image.complete) {
        paint(image, image.parentElement.querySelector(".camera-overlay"), feed.frame.boxes);
      }
    });
    observer.observe(image.parentElement);
    bindings.set(image, { feed, observer });
    feed.images.add(image);
    if (feed.frame) display(image, feed.frame);
    else poll(feed);
  };

  function update() {
    for (const feed of feeds.values()) {
      for (const image of feed.images) {
        if (!image.isConnected) window.showCameraFeed(image, null);
      }
      if (feed.images.size) poll(feed);
    }
  }
  setInterval(update, 350);
  document.addEventListener("visibilitychange", update);
})();
