(function () {
  "use strict";
  var reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var DPR = Math.min(window.devicePixelRatio || 1, 2);

  function hexRgb(hex) {
    hex = hex.trim().replace("#", "");
    if (hex.length === 3) hex = hex.replace(/./g, "$&$&");
    var n = parseInt(hex, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  var ACC = hexRgb(getComputedStyle(document.body).getPropertyValue("--accent") || "#ff4f1a");
  var INK = [17, 17, 17], GRAY = [168, 165, 157];
  function rgba(c, a) { return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a + ")"; }

  // Seeded random so schematics look the same on every visit.
  function rng(seed) { return function () { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; }; }

  // Canvas helper: sizes to its box, redraws on resize, animates only while visible.
  function stage(canvas, draw) {
    var ctx = canvas.getContext("2d"), w = 0, h = 0, visible = false, raf = 0, t0 = performance.now();
    if (canvas.dataset.h) canvas.style.height = canvas.dataset.h + "px";
    function size() {
      w = canvas.clientWidth; h = canvas.clientHeight;
      if (!w || !h) return;
      canvas.width = Math.round(w * DPR); canvas.height = Math.round(h * DPR);
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
      if (!visible || reduce) draw(ctx, w, h, reduce ? 99999 : 0);
    }
    function loop(now) { draw(ctx, w, h, (now - t0) / 1000); if (visible) raf = requestAnimationFrame(loop); }
    new ResizeObserver(size).observe(canvas);
    if (reduce) return;
    new IntersectionObserver(function (es) {
      visible = es[0].isIntersecting;
      cancelAnimationFrame(raf); if (visible) raf = requestAnimationFrame(loop);
    }).observe(canvas);
  }

  /* ---------- Ultrasound: five streams flowing into one MCAP file ---------- */
  function sync(canvas) {
    stage(canvas, function (ctx, w, h, t) {
      var lanes = [
        { name: "Kinect · eye-in-hand", gap: 16 }, { name: "Kinect · eye-on-base", gap: 16 },
        { name: "Clarius B-mode", gap: 46 }, { name: "iiwa joint states", gap: 9 }, { name: "microphone", gap: 5 }
      ];
      var left = Math.min(150, w * 0.42), sinkW = Math.min(86, w * 0.2), sinkX = w - sinkW, lineX = sinkX - 18, top = 12, laneH = (h - 24) / lanes.length;
      ctx.clearRect(0, 0, w, h);
      ctx.font = (w < 420 ? "10px" : "11.5px") + " 'DM Mono', monospace"; ctx.textBaseline = "middle";
      lanes.forEach(function (l, i) {
        var y = top + laneH * (i + 0.5), us = i === 2;
        ctx.fillStyle = "#74726c"; ctx.fillText(l.name, 0, y);
        ctx.strokeStyle = "#d9d6ce"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(lineX, y); ctx.stroke();
        var off = (t * 60) % l.gap;
        for (var x = left + off; x < lineX; x += l.gap) {
          var near = 1 - Math.min(1, (lineX - x) / 60);
          ctx.fillStyle = rgba(us ? INK : ACC, 0.35 + near * 0.65);
          ctx.fillRect(x, y - (us ? 7 : 5), us ? 3 : 2, us ? 14 : 10);
        }
        ctx.strokeStyle = rgba(ACC, 0.3); ctx.beginPath(); ctx.moveTo(lineX, y);
        ctx.bezierCurveTo(lineX + 12, y, sinkX - 4, h / 2, sinkX + 2, h / 2); ctx.stroke();
      });
      ctx.strokeStyle = rgba(ACC, 0.8); ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(lineX, top); ctx.lineTo(lineX, h - top); ctx.stroke(); ctx.setLineDash([]);
      var bh = 70, by = h / 2 - bh / 2, fill = (t * 0.18) % 1;
      ctx.fillStyle = "#fbfaf7"; ctx.strokeStyle = rgba(INK, 1);
      ctx.fillRect(sinkX + 4, by, sinkW - 6, bh); ctx.strokeRect(sinkX + 4.5, by + 0.5, sinkW - 7, bh - 1);
      ctx.fillStyle = rgba(ACC, 0.22); ctx.fillRect(sinkX + 5, by + bh - 1 - (bh - 2) * fill, sinkW - 8, (bh - 2) * fill);
      ctx.fillStyle = "#111"; ctx.textAlign = "center"; ctx.font = "500 12px 'DM Mono', monospace";
      ctx.fillText(".mcap", sinkX + 4 + (sinkW - 6) / 2, h / 2); ctx.textAlign = "left";
    });
  }

  /* ---------- Thesis: brain network changing across visits (schematic) ---------- */
  var brainModel = (function () {
    var r = rng(11), nodes = [], edges = [];
    while (nodes.length < 64) {
      var x = r() * 2 - 1, y = r() * 2 - 1;
      var side = x < 0 ? -1 : 1, ex = (x - side * 0.47) / 0.46, ey = y / 0.86;
      if (ex * ex + ey * ey > 1 || Math.abs(x) < 0.04) continue;
      nodes.push({ x: x, y: y, ph: r() * 6.28 });
    }
    for (var i = 0; i < nodes.length; i++) for (var j = i + 1; j < nodes.length; j++) {
      var d = Math.hypot(nodes[i].x - nodes[j].x, nodes[i].y - nodes[j].y);
      if (d < 0.36 || (r() < 0.012)) edges.push({ a: i, b: j, v: [r() < 0.55, r() < 0.45, r() < 0.32], cross: Math.sign(nodes[i].x) !== Math.sign(nodes[j].x) });
    }
    return { nodes: nodes, edges: edges };
  })();

  function brain(canvas) {
    var nodes = brainModel.nodes, edges = brainModel.edges, chip = canvas.parentElement.querySelector("[data-visit]");
    var VISIT = 3.2;
    stage(canvas, function (ctx, w, h, t) {
      var tt = reduce ? 0 : t / VISIT, vi = Math.floor(tt) % 3, nx = (vi + 1) % 3, f = Math.max(0, Math.min(1, (tt % 1 - 0.7) / 0.3));
      if (chip) chip.textContent = "visit " + (vi + 1) + (vi === 2 ? " · conversion risk ↑" : "");
      var S = Math.min(w / 2.3, (h - 56) / 1.85), ox = w / 2, oy = (h - 40) / 2 + 8;
      ctx.clearRect(0, 0, w, h);
      if (S < 20) return;
      ctx.strokeStyle = "#d0cdc4"; ctx.lineWidth = 1;
      [-1, 1].forEach(function (s) { ctx.beginPath(); ctx.ellipse(ox + s * 0.49 * S, oy, 0.5 * S, 0.9 * S, 0, 0, 7); ctx.stroke(); });
      edges.forEach(function (e) {
        var on = (e.v[vi] ? 1 : 0) * (1 - f) + (e.v[nx] ? 1 : 0) * f;
        if (on < 0.02) return;
        var A = nodes[e.a], B = nodes[e.b];
        ctx.strokeStyle = e.cross ? rgba(INK, 0.35 * on) : rgba(ACC, 0.5 * on);
        ctx.beginPath(); ctx.moveTo(ox + A.x * S, oy + A.y * S);
        ctx.quadraticCurveTo(ox + (A.x + B.x) / 2 * S, oy + ((A.y + B.y) / 2 - (e.cross ? 0.25 : 0)) * S, ox + B.x * S, oy + B.y * S); ctx.stroke();
      });
      nodes.forEach(function (n) {
        var pulse = 0.5 + 0.5 * Math.sin(t * 2 + n.ph);
        ctx.fillStyle = rgba(ACC, 0.14 * pulse); ctx.beginPath(); ctx.arc(ox + n.x * S, oy + n.y * S, 7, 0, 7); ctx.fill();
        ctx.fillStyle = rgba(INK, 0.9); ctx.beginPath(); ctx.arc(ox + n.x * S, oy + n.y * S, 2.2, 0, 7); ctx.fill();
      });
      ctx.font = "11px 'DM Mono', monospace"; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
      for (var k = 0; k < 3; k++) {
        var xx = w / 2 + (k - 1) * 70, yy = h - 16, act = k === vi;
        ctx.fillStyle = act ? rgba(ACC, 1) : "#b9b6ae"; ctx.beginPath(); ctx.arc(xx, yy - 14, act ? 4 : 3, 0, 7); ctx.fill();
        ctx.fillStyle = act ? "#111" : "#74726c"; ctx.fillText("V" + (k + 1), xx, yy);
      }
      ctx.strokeStyle = "#b9b6ae"; ctx.beginPath(); ctx.moveTo(w / 2 - 64, h - 30); ctx.lineTo(w / 2 - 6, h - 30); ctx.moveTo(w / 2 + 6, h - 30); ctx.lineTo(w / 2 + 64, h - 30); ctx.stroke();
      ctx.textAlign = "left";
    });
  }

  var schematics = { sync: sync, brain: brain };
  document.querySelectorAll("canvas[data-schematic]").forEach(function (c) { schematics[c.dataset.schematic](c); });

  /* ---------- Bars: widths from data, grow in when visible ---------- */
  document.querySelectorAll(".bars").forEach(function (ul) {
    var fills = ul.querySelectorAll(".fill"), vals = ul.querySelectorAll(".val");
    vals.forEach(function (v) { v.style.left = (+v.dataset.v * 100) + "%"; });
    function grow() { fills.forEach(function (f) { f.style.width = (+f.dataset.v * 100) + "%"; }); }
    if (reduce) return grow();
    new IntersectionObserver(function (es, o) { if (es[0].isIntersecting) { grow(); o.disconnect(); } }, { threshold: 0.4 }).observe(ul);
  });

  /* ---------- Videos play only while on screen ---------- */
  document.querySelectorAll("video[data-inview]").forEach(function (vid) {
    if (reduce) { vid.controls = true; return; }
    new IntersectionObserver(function (es) {
      if (es[0].isIntersecting) { vid.preload = "auto"; vid.play().catch(function () {}); } else vid.pause();
    }, { threshold: 0.4 }).observe(vid);
  });

  /* ---------- Tabs: one project area at a time, routed by URL hash ---------- */
  var tabs = Array.prototype.slice.call(document.querySelectorAll('[role="tab"]'));
  if (tabs.length) {
    var panels = tabs.map(function (t) { return document.getElementById(t.getAttribute("aria-controls")); });
    var select = function (i) {
      tabs.forEach(function (t, k) {
        t.setAttribute("aria-selected", k === i);
        t.tabIndex = k === i ? 0 : -1;
        panels[k].hidden = k !== i;
      });
    };
    // A hash may name a tab (#ml) or anything inside one (#recurrsens).
    var follow = function () {
      var el = document.getElementById(location.hash.slice(1));
      var i = panels.findIndex(function (p) { return p.contains(el); });
      if (i < 0) return;
      select(i);
      (el === panels[i] ? tabs[0].parentElement : el).scrollIntoView();
    };
    tabs.forEach(function (t, i) {
      var open = function () {
        var bar = t.parentElement;
        select(i);
        history.replaceState(null, "", "#" + panels[i].id);
        // If the bar is stuck, start the new tab from its first project.
        var first = panels[i].getBoundingClientRect().top + scrollY - bar.offsetHeight;
        if (scrollY > first) scrollTo({ top: first, behavior: "instant" });
      };
      t.addEventListener("click", function (e) { e.preventDefault(); open(); });
      t.addEventListener("keydown", function (e) {
        var step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!step) return;
        e.preventDefault();
        var n = (i + step + tabs.length) % tabs.length;
        tabs[n].focus(); tabs[n].click();
      });
    });
    select(0);
    addEventListener("hashchange", follow);
    follow();
  }

  /* ---------- Detail sheets, routed by URL hash ---------- */
  var sheets = {}, openedByClick = false;
  document.querySelectorAll("dialog.sheet").forEach(function (d) {
    sheets[d.id.replace(/^d-/, "")] = d;
    d.querySelector(".close").addEventListener("click", function () { d.close(); });
    d.addEventListener("click", function (e) { if (e.target === d) d.close(); });
    d.addEventListener("close", function () {
      document.querySelectorAll("main video[data-inview]").forEach(function (v) {
        var r = v.getBoundingClientRect();
        if (!reduce && r.bottom > 0 && r.top < innerHeight) v.play().catch(function () {});
      });
      if (location.hash.slice(1) === d.id.slice(2)) {
        if (openedByClick) history.back();
        else history.replaceState(null, "", location.pathname + location.search);
      }
      openedByClick = false;
    });
  });

  function route() {
    var key = location.hash.slice(1), want = sheets[key];
    Object.keys(sheets).forEach(function (k) { if (sheets[k] !== want && sheets[k].open) sheets[k].close(); });
    if (want && !want.open) {
      document.querySelectorAll("main video").forEach(function (v) { v.pause(); });
      want.showModal();
      want.scrollTop = 0;
    }
  }
  document.querySelectorAll("a.tile").forEach(function (a) {
    a.addEventListener("click", function () { openedByClick = true; });
  });
  addEventListener("hashchange", route);
  route();
})();
