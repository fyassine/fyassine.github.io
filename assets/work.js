(function () {
  "use strict";
  var reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function halfShown(r) { return Math.min(r.bottom, innerHeight) - Math.max(r.top, 0) >= r.height / 2 && r.height > 0; }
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
      visible = es[es.length - 1].intersectionRatio >= 0.5;
      cancelAnimationFrame(raf); if (visible) raf = requestAnimationFrame(loop);
    }, { threshold: [0, 0.5] }).observe(canvas);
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

  /* ---------- Videos play only while on screen, with accessible toggle ---------- */
  function videoKey(vid) {
    if (!vid) return "video";
    if (vid.dataset.project) return vid.dataset.project;
    var holder = vid.closest("[data-project]");
    if (holder) return holder.dataset.project;
    var idEl = vid.closest("article[id], dialog[id], section[id], [id]");
    if (idEl && idEl.id) return idEl.id.replace(/^d-/, "");
    var src = vid.getAttribute("src") || "";
    var m = src.match(/([^\/]+)\.[^.\/?]+(?:\?.*)?$/);
    return m ? m[1] : "video";
  }

  var SVG_NS = "http://www.w3.org/2000/svg";
  var ICON_PAUSE = "M1.5 1H4V9H1.5ZM6 1H8.5V9H6Z";
  var ICON_PLAY = "M2 1L9 5L2 9Z";

  document.querySelectorAll("video[data-inview]").forEach(function (vid) {
    var box = vid.closest(".fig, .media") || vid.parentElement;
    var controls = document.createElement("div");
    controls.className = "vid-controls";
    controls.setAttribute("role", "group");
    controls.setAttribute("aria-label", "Playback controls");
    controls.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopPropagation();
    });

    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "vid-btn vid-toggle";

    var ico = document.createElementNS(SVG_NS, "svg");
    ico.setAttribute("class", "vid-ico");
    ico.setAttribute("viewBox", "0 0 10 10");
    ico.setAttribute("aria-hidden", "true");
    ico.setAttribute("focusable", "false");
    var icoPath = document.createElementNS(SVG_NS, "path");
    ico.appendChild(icoPath);

    var lbl = document.createElement("span");
    btn.appendChild(ico);
    btn.appendChild(lbl);

    var speedBtn = document.createElement("button");
    speedBtn.type = "button";
    speedBtn.className = "vid-btn vid-speed";
    speedBtn.textContent = "2\u00d7";

    var restartBtn = document.createElement("button");
    restartBtn.type = "button";
    restartBtn.className = "vid-btn vid-restart";
    restartBtn.setAttribute("aria-label", "Restart animation");
    restartBtn.title = "Restart animation";
    var rIco = document.createElementNS(SVG_NS, "svg");
    rIco.setAttribute("class", "vid-ico");
    rIco.setAttribute("viewBox", "0 0 12 12");
    rIco.setAttribute("aria-hidden", "true");
    rIco.setAttribute("focusable", "false");
    var rPath = document.createElementNS(SVG_NS, "path");
    /* circular arrow, counter-clockwise */
    rPath.setAttribute("d", "M2.1 4A4.3 4.3 0 1 1 1.7 6M1.6 1.2V4.3H4.7");
    rIco.appendChild(rPath);
    restartBtn.appendChild(rIco);

    function syncBtn() {
      var paused = vid.paused;
      icoPath.setAttribute("d", paused ? ICON_PLAY : ICON_PAUSE);
      lbl.textContent = paused ? "Play" : "Pause";
      btn.setAttribute("aria-pressed", paused ? "true" : "false");
      btn.setAttribute("aria-label", paused ? "Play animation" : "Pause animation");
      btn.title = paused ? "Play animation" : "Pause animation";
    }

    function syncSpeed() {
      var fast = vid.playbackRate >= 1.5;
      speedBtn.setAttribute("aria-pressed", fast ? "true" : "false");
      speedBtn.setAttribute("aria-label", fast ? "Return to normal speed (2\u00d7 active)" : "Play at 2\u00d7 speed");
      speedBtn.title = fast ? "2\u00d7 speed active \u2014 click for 1\u00d7" : "Play at 2\u00d7 speed";
    }

    btn.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopPropagation();
      if (vid.paused) {
        vid._userPaused = false;
        vid.preload = "auto";
        vid.play().catch(syncBtn);
      } else {
        vid._userPaused = true;
        vid.pause();
      }
      syncBtn();
    });

    speedBtn.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopPropagation();
      var nextRate = vid.playbackRate >= 1.5 ? 1 : 2;
      vid.defaultPlaybackRate = nextRate;
      vid.playbackRate = nextRate;
      syncSpeed();
    });

    restartBtn.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopPropagation();
      vid._userPaused = false;
      vid.preload = "auto";
      try { vid.currentTime = 0; } catch (err) {}
      vid.play().catch(syncBtn);
    });

    vid.addEventListener("play", syncBtn);
    vid.addEventListener("pause", syncBtn);
    vid.addEventListener("ratechange", syncSpeed);
    vid.addEventListener("loadedmetadata", function () {
      if (vid.defaultPlaybackRate && vid.playbackRate !== vid.defaultPlaybackRate) {
        vid.playbackRate = vid.defaultPlaybackRate;
      }
      syncSpeed();
    });

    controls.appendChild(btn);
    controls.appendChild(speedBtn);
    controls.appendChild(restartBtn);
    if (box) {
      var cap = box.classList.contains("fig") ? box.querySelector("figcaption") : null;
      (cap || box).appendChild(controls);
    }

    syncBtn();
    syncSpeed();

    if (reduce) {
      vid.controls = true;
      if (vid.dataset.poster && !vid.getAttribute("poster")) vid.setAttribute("poster", vid.dataset.poster);
      return;
    }

    /* Warm-up: promote poster and start buffering one viewport ahead */
    var saveData = !!(navigator.connection && navigator.connection.saveData);
    vid._left = true;
    new IntersectionObserver(function (es, obs) {
      if (!es.some(function (e) { return e.isIntersecting; })) return;
      obs.unobserve(vid);
      if (vid.dataset.poster && !vid.getAttribute("poster")) {
        vid.setAttribute("poster", vid.dataset.poster);
      }
      if (reduce || vid._warm) return;
      vid._warm = true;
      vid.preload = saveData ? "metadata" : "auto";
      if (!saveData && vid.paused && (vid.networkState === 0 || vid.readyState === 0)) vid.load();
    }, { rootMargin: "100% 0px 100% 0px", threshold: 0 }).observe(vid);

    /* Play when at least half visible, pause below that (from frame 0 after fully leaving) */
    new IntersectionObserver(function (es) {
      var e = es[es.length - 1];
      vid._inview = e.intersectionRatio >= 0.5;
      if (vid._inview) {
        if (vid._left) {
          vid._left = false;
          try { vid.currentTime = 0; } catch (err) {}
        }
        if (!vid._userPaused) {
          vid.preload = "auto";
          vid.play().catch(syncBtn);
        }
      } else {
        vid.pause();
        if (!e.isIntersecting) vid._left = true;
      }
    }, { threshold: [0, 0.5] }).observe(vid);
  });

  /* Phones can refuse autoplay (e.g. iOS Low Power Mode) or pause in the background:
     retry the on-screen videos on the next tap and when the page is shown again */
  function resumeVideos(e) {
    if (e && e.target.closest && e.target.closest(".vid-controls")) return;
    var sheet = document.querySelector("dialog[open]");
    document.querySelectorAll("video[data-inview]").forEach(function (v) {
      if (v._inview && v.paused && !v._userPaused && (!sheet || sheet.contains(v))) v.play().catch(function () {});
    });
  }
  document.addEventListener("touchend", resumeVideos, { passive: true });
  document.addEventListener("click", resumeVideos);
  document.addEventListener("visibilitychange", function () { if (!document.hidden) resumeVideos(); });

  /* ---------- Simplified / Detailed animation slider ---------- */
  var modeToggled = false, modeBars = [];
  document.querySelectorAll("figure[data-modes]").forEach(function (fig) {
    var bar = fig.querySelector(".mode-bar");
    var slider = fig.querySelector(".mode-slider");
    var btns = fig.querySelectorAll(".mode-lbl");
    var vid = fig.querySelector("video");
    var caps = fig.querySelectorAll("figcaption > span");
    var scope = fig.closest(".row, dialog.sheet");
    var lede = scope ? scope.querySelector(".lede[data-simple]") : null;
    if (!slider || !vid) return;
    slider.value = "1";

    if (bar) {
      modeBars.push(bar);
      var hint = document.createElement("span");
      hint.className = "mode-hint";
      hint.setAttribute("aria-hidden", "true");
      hint.textContent = "← simpler";
      hint.addEventListener("click", function () { apply(0, true); });
      bar.appendChild(hint);
      bar.classList.toggle("is-simple", +slider.value === 0);
      var stopHint = function () { bar.classList.remove("hint"); };
      bar.addEventListener("pointerenter", stopHint);
      bar.addEventListener("focusin", stopHint);
      if (!reduce) {
        new IntersectionObserver(function (es, obs) {
          if (es[0].isIntersecting) {
            if (!modeToggled && +slider.value === 1 && !bar.dataset.hinted) {
              bar.dataset.hinted = "1";
              bar.classList.add("hint");
            }
            obs.disconnect();
          }
        }, { threshold: 0.45 }).observe(fig);
      }
    }

    function apply(mode, userTriggered) {
      var detailed = mode === 1;
      var k = detailed ? "detailed" : "simple";
      slider.value = String(mode);
      btns.forEach(function (b) { b.setAttribute("aria-pressed", String(+b.dataset.val === mode)); });
      if (bar) bar.classList.toggle("is-simple", !detailed);
      if (userTriggered) {
        modeToggled = true;
        modeBars.forEach(function (mb) { mb.classList.remove("hint"); });
      }
      var nextSrc = fig.dataset[k + "Src"];
      var nextPoster = fig.dataset[k + "Poster"];
      var nextAria = fig.dataset[k + "Aria"];
      if (nextPoster) {
        if (vid.getAttribute("poster")) vid.setAttribute("poster", nextPoster);
        else vid.dataset.poster = nextPoster;
      }
      if (nextAria) vid.setAttribute("aria-label", nextAria);
      if (caps.length >= 1 && fig.dataset[k + "Cap"]) caps[0].textContent = fig.dataset[k + "Cap"];
      if (caps.length >= 2 && fig.dataset[k + "Note"]) caps[1].textContent = fig.dataset[k + "Note"];
      if (lede && lede.dataset[k]) lede.innerHTML = lede.dataset[k];
      if (nextSrc && vid.getAttribute("src") !== nextSrc) {
        var rate = vid.defaultPlaybackRate || vid.playbackRate || 1;
        vid.setAttribute("src", nextSrc);
        vid.load();
        vid.defaultPlaybackRate = rate;
        vid.playbackRate = rate;
        if (userTriggered && !reduce && !vid._userPaused) {
          var r = vid.getBoundingClientRect();
          if (halfShown(r)) vid.play().catch(function () {});
        }
      }
    }

    slider.addEventListener("input", function () { apply(+slider.value, true); });
    slider.addEventListener("change", function () { apply(+slider.value, true); });
    btns.forEach(function (b) {
      b.addEventListener("click", function () { apply(+b.dataset.val, true); });
    });
    addEventListener("pageshow", function () {
      if (!modeToggled) apply(1, false);
    });
  });

  /* ---------- Hero title: three sentences rotate (subject up, predicate down) ---------- */
  var rot = document.querySelector(".hero h1 .rot");
  if (rot && !reduce) (function () {
    var HOLD = 1600, delay = 600, hero = rot.closest(".hero");
    var words = [].slice.call(rot.querySelectorAll(".w")), preds = [].slice.call(rot.querySelectorAll(".p"));
    var subj = rot.querySelector(".subj"), sx = rot.querySelector(".sx"), sxi = rot.querySelector(".sxi");
    var cur = 0, timer = 0, hover = false, focus = false, visible = true, widths = [], sW = 0, rt = 0;
    var snap = function (fn) {
      rot.classList.add("snap"); fn(); void rot.offsetWidth; rot.classList.remove("snap");
    };
    function measure() {
      rot.classList.add("snap");
      widths = words.map(function (w) { return w.getBoundingClientRect().width; });
      sW = sxi.getBoundingClientRect().width;
      subj.style.width = widths[cur] + "px";
      sx.style.width = (cur === 2 ? sW : 0) + "px";
      void rot.offsetWidth; rot.classList.remove("snap");
    }
    function leave(el) { el.classList.remove("on"); el.classList.add("gone"); }
    function enter(el) { el.classList.add("on"); }
    function go(n) {
      var old = cur; cur = n;
      // reset incoming items to their start side first (no transition), then animate both ways
      snap(function () { [words[n], preds[n], sxi].forEach(function (el) { el.classList.remove("gone"); }); });
      leave(words[old]); enter(words[n]);
      leave(preds[old]); enter(preds[n]);
      if (n === 2) enter(sxi); else if (old === 2) leave(sxi); else sxi.classList.add("gone");
      subj.style.width = widths[n] + "px";
      sx.style.width = (n === 2 ? sW : 0) + "px";
      hero.style.setProperty("--accent", preds[n].getAttribute("data-accent"));
    }
    function update() {
      var run = !hover && !focus && visible && !document.hidden;
      if (run && !timer) timer = setTimeout(function () { timer = 0; go((cur + 1) % 3); delay = HOLD; update(); }, delay);
      else if (!run && timer) { clearTimeout(timer); timer = 0; }
    }
    function init() {
      preds.forEach(function (p) { p.style.color = p.getAttribute("data-accent"); });
      rot.classList.add("js"); measure();
      var h1 = rot.parentNode;
      h1.addEventListener("mouseenter", function () { hover = true; update(); });
      h1.addEventListener("mouseleave", function () { hover = false; update(); });
      h1.addEventListener("focusin", function () { focus = true; update(); });
      h1.addEventListener("focusout", function () { focus = false; update(); });
      document.addEventListener("visibilitychange", update);
      if ("IntersectionObserver" in window) new IntersectionObserver(function (es) {
        visible = es[es.length - 1].intersectionRatio >= 0.5; update();
      }, { threshold: [0, 0.5] }).observe(rot);
      addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(measure, 150); });
      update();
    }
    init(); // start right away, then re-measure word widths once the web font is in
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(measure);
  })();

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
    // Leaving a detail sheet keeps the reader where they were.
    addEventListener("hashchange", function (e) { if (e.oldURL.indexOf("#d-") < 0) follow(); });
    follow();
  }

  /* ---------- Detail sheets, routed by URL hash ---------- */
  var sheets = {}, openedByClick = false;
  document.querySelectorAll("dialog.sheet").forEach(function (d) {
    sheets[d.id] = d;
    d.querySelector(".close").addEventListener("click", function () { d.close(); });
    d.addEventListener("click", function (e) { if (e.target === d) d.close(); });
    d.addEventListener("close", function () {
      document.querySelectorAll("main video[data-inview]").forEach(function (v) {
        var r = v.getBoundingClientRect();
        if (!reduce && !v._userPaused && halfShown(r)) v.play().catch(function () {});
      });
      if (location.hash.slice(1) === d.id) {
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
  // pushState opens a sheet without the browser scrolling to it, so closing returns to the same spot.
  document.querySelectorAll('a[href^="#d-"]').forEach(function (a) {
    a.addEventListener("click", function (e) {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      openedByClick = true;
      history.pushState(null, "", a.getAttribute("href"));
      route();
    });
  });
  addEventListener("hashchange", route);
  route();

  /* ---------- Visitor role bar (UI + session state) ---------- */
  function ssGet(k) { try { return sessionStorage.getItem(k); } catch (e) { return null; } }
  function ssSet(k, v) { try { sessionStorage.setItem(k, v); } catch (e) {} }
  function lsGet(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
  function lsSet(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
  function lsDel(k) { try { localStorage.removeItem(k); } catch (e) {} }

  var roleTag = ssGet("yl_role") || "";
  var visitorBar = document.querySelector(".visitor-bar");
  if (visitorBar) {
    if (!roleTag && !ssGet("yl_role_closed")) {
      /* Pop up after 20 s on the page or 10 s of one video, whichever comes first */
      var siteSecs = 0;
      var showVisitorBar = function () {
        var sheet = document.querySelector("dialog.sheet[open]"); // a modal sheet would cover the pop-up
        if (sheet) sheet.addEventListener("close", showVisitorBar, { once: true });
        else visitorBar.hidden = false;
      };
      var waitTimer = setInterval(function () {
        if (document.hidden) return;
        var watched = false;
        document.querySelectorAll("video[data-inview]").forEach(function (v) {
          if (!v.paused && (v._secs = (v._secs || 0) + 1) >= 10) watched = true;
        });
        if (++siteSecs >= 20 || watched) {
          clearInterval(waitTimer);
          showVisitorBar();
        }
      }, 1000);
      visitorBar.querySelector(".v-close").addEventListener("click", function () {
        ssSet("yl_role_closed", "1");
        visitorBar.hidden = true;
      });
      visitorBar.querySelectorAll("button[data-role]").forEach(function (b) {
        b.addEventListener("click", function () {
          roleTag = b.dataset.role || "";
          ssSet("yl_role", roleTag);
          visitorBar.innerHTML = "";
          var thanks = document.createElement("span");
          thanks.textContent = "Thanks.";
          visitorBar.appendChild(thanks);
          setTimeout(function () { visitorBar.hidden = true; }, 1500);
        });
      });
    }
  }

  /* ---------- Cookieless session telemetry (pulse) ---------- */
  (function pulse() {
    var ENDPOINT = (location.hostname === "127.0.0.1" || location.hostname === "localhost")
      ? "http://127.0.0.1:8797/collect"
      : "https://thinkpad.tail64ac57.ts.net:10000/collect";

    var params = new URLSearchParams(location.search);
    if (params.has("me")) {
      if (params.get("me") === "0") {
        lsDel("yl_ignore");
      } else {
        lsSet("yl_ignore", "1");
        return;
      }
    }
    if (lsGet("yl_ignore") === "1" || navigator.webdriver) return;

    function makeSid() {
      var abc = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
      var out = "";
      if (window.crypto && crypto.getRandomValues) {
        var buf = new Uint8Array(12);
        crypto.getRandomValues(buf);
        for (var i = 0; i < 12; i++) out += abc.charAt(buf[i] % abc.length);
      } else {
        for (var j = 0; j < 12; j++) out += abc.charAt(Math.floor(Math.random() * abc.length));
      }
      return out;
    }

    var sid = ssGet("yl_sid");
    if (!sid) {
      sid = makeSid();
      ssSet("yl_sid", sid);
    }

    if (params.has("ref")) {
      var qRef = params.get("ref") || "";
      if (qRef) ssSet("yl_ref", qRef);
    }
    var refTag = ssGet("yl_ref") || "";
    var referrer = document.referrer || "";

    function classifyReferrer(ref) {
      if (!ref) return "direct";
      try {
        var h = new URL(ref).hostname.toLowerCase();
        var cur = (location.hostname || "").toLowerCase();
        if (h === cur || /(^|\.)yassinelakhal\.tech$/.test(h)) return "internal";
        if (/(^|\.)linkedin\.com$/.test(h) || h === "lnkd.in") return "linkedin";
        if (/(^|\.)github\.com$/.test(h)) return "github";
        if (/(^|\.)(google\.[a-z.]+|bing\.com|duckduckgo\.com)$/.test(h)) return "search";
      } catch (e) {}
      return "other";
    }

    var referrerCat = classifyReferrer(referrer);
    var page = location.pathname || "/";
    var device = innerWidth < 640 ? "phone" : (innerWidth < 1024 ? "tablet" : "desktop");
    var viewport = innerWidth + "x" + innerHeight;
    // Hardware hints; OS and browser names are derived server-side from the User-Agent.
    var hw = {
      screen: screen.width + "x" + screen.height,
      dpr: window.devicePixelRatio || 1,
      lang: navigator.language || "",
      touch: navigator.maxTouchPoints || 0
    };
    // Chromium only: real OS version (e.g. Windows 11) and phone model
    var uad = navigator.userAgentData;
    if (uad && uad.getHighEntropyValues) {
      uad.getHighEntropyValues(["platformVersion", "model"]).then(function (v) {
        hw.platform_version = v.platformVersion;
        hw.model = v.model;
      }).catch(function () {});
    }

    var firstClickMs = null;
    var activeMs = 0;
    var visibleSince = document.hidden ? null : performance.now();

    function syncActive() {
      var now = performance.now();
      if (visibleSince !== null) {
        activeMs += Math.max(0, now - visibleSince);
        visibleSince = document.hidden ? null : now;
      } else if (!document.hidden) {
        visibleSince = now;
      }
    }

    var rowsSeen = [];
    var rowTimers = {};
    document.querySelectorAll("article.row").forEach(function (el) {
      var key = el.dataset.project || el.id;
      if (!key) return;
      new IntersectionObserver(function (es, obs) {
        var e = es[0];
        if (e.isIntersecting && e.intersectionRatio >= 0.5) {
          if (rowsSeen.indexOf(key) === -1 && !rowTimers[key]) {
            rowTimers[key] = setTimeout(function () {
              delete rowTimers[key];
              if (!document.hidden && rowsSeen.indexOf(key) === -1) {
                rowsSeen.push(key);
                obs.unobserve(el);
              }
            }, 2000);
          }
        } else if (rowTimers[key]) {
          clearTimeout(rowTimers[key]);
          delete rowTimers[key];
        }
      }, { threshold: 0.5 }).observe(el);
    });

    var videoRawMs = {};
    var videoTrackers = [];
    document.querySelectorAll("video[data-inview]").forEach(function (vid) {
      var key = videoKey(vid);
      var st = { vid: vid, key: key, visible: false, start: null };
      videoTrackers.push(st);
      st.sync = function () {
        var active = !vid.paused && !vid.ended && st.visible && !document.hidden;
        var now = performance.now();
        if (active) {
          if (st.start === null) st.start = now;
        } else if (st.start !== null) {
          videoRawMs[key] = (videoRawMs[key] || 0) + Math.max(0, now - st.start);
          st.start = null;
        }
      };
      vid.addEventListener("play", st.sync);
      vid.addEventListener("pause", st.sync);
      vid.addEventListener("ended", st.sync);
      new IntersectionObserver(function (es) {
        st.visible = es[0].isIntersecting;
        st.sync();
      }, { threshold: 0.4 }).observe(vid);
    });

    function buildVideoSeconds() {
      var now = performance.now();
      videoTrackers.forEach(function (st) {
        if (st.start !== null) {
          videoRawMs[st.key] = (videoRawMs[st.key] || 0) + Math.max(0, now - st.start);
          st.start = (!st.vid.paused && !st.vid.ended && st.visible && !document.hidden) ? now : null;
        }
      });
      var out = {};
      Object.keys(videoRawMs).forEach(function (k) {
        var s = Math.round(videoRawMs[k] / 1000);
        if (s > 0) out[k] = s;
      });
      return out;
    }

    var dialogs = {};
    function calcScrollPct(d) {
      return Math.min(100, Math.max(0, Math.round((d.scrollTop + d.clientHeight) / Math.max(1, d.scrollHeight) * 100)));
    }
    function recordDialog(d, checkAfterFrame) {
      var key = d.id.replace(/^d-/, "");
      if (!key) return;
      var pct = calcScrollPct(d);
      if (!dialogs[key]) dialogs[key] = { opened: true, max_scroll_pct: pct };
      else if (pct > dialogs[key].max_scroll_pct) dialogs[key].max_scroll_pct = pct;
      if (checkAfterFrame) {
        requestAnimationFrame(function () {
          if (!d.open) return;
          var p2 = calcScrollPct(d);
          if (p2 > dialogs[key].max_scroll_pct) dialogs[key].max_scroll_pct = p2;
        });
      }
    }
    document.querySelectorAll("dialog.sheet").forEach(function (d) {
      if (d.open) recordDialog(d, true);
      new MutationObserver(function () {
        if (d.open) recordDialog(d, true);
      }).observe(d, { attributes: true, attributeFilter: ["open"] });
      d.addEventListener("scroll", function () {
        if (d.open) recordDialog(d, false);
      }, { passive: true });
    });

    var clicks = {};
    function deriveClickKey(el) {
      if (el.dataset && el.dataset.track) return el.dataset.track;
      if (el.id === "email") return "email_reveal";
      if (el.getAttribute("role") === "tab") return "tab:" + el.id;
      if (el.classList.contains("vid-toggle")) {
        var box = el.closest(".fig, .media");
        var v = box ? box.querySelector("video") : null;
        return "vid_toggle:" + videoKey(v);
      }
      if (el.classList.contains("vid-speed")) {
        var sbox = el.closest(".fig, .media");
        var sv = sbox ? sbox.querySelector("video") : null;
        return "vid_speed:" + videoKey(sv);
      }
      var href = el.getAttribute("href") || "";
      if (href.indexOf("github.com") !== -1) return "github";
      if (href.indexOf("linkedin.com") !== -1) return "linkedin";
      if (/\.pdf(\?|$)/i.test(href)) return "cv_download";
      return "link:" + (href.replace(/^#/, "") || "/");
    }

    document.addEventListener("click", function (e) {
      var t = e.target;
      if (!t || !t.closest) return;
      var roleBtn = t.closest(".visitor-bar button[data-role]");
      if (roleBtn) {
        roleTag = roleBtn.dataset.role || "";
        if (firstClickMs === null) firstClickMs = Math.round(performance.now());
      }
      var tracked = t.closest('.vid-toggle, .vid-speed, [data-track], #email, [role="tab"], a[href]');
      if (tracked) {
        if (firstClickMs === null) firstClickMs = Math.round(performance.now());
        var cKey = deriveClickKey(tracked);
        if (cKey) clicks[cKey] = (clicks[cKey] || 0) + 1;
      } else if (firstClickMs === null && t.closest("dialog.sheet")) {
        firstClickMs = Math.round(performance.now());
      }
    }, true);

    var lastSentJson = "";
    function flush() {
      syncActive();
      var roundedActive = Math.round(activeMs);
      var payload = {
        sid: sid,
        ref_tag: refTag,
        referrer: referrer,
        referrer_cat: referrerCat,
        page: page,
        device: device,
        viewport: viewport,
        hw: hw,
        active_ms: roundedActive,
        first_click_ms: firstClickMs,
        rows_seen: rowsSeen,
        video_s: buildVideoSeconds(),
        dialogs: dialogs,
        clicks: clicks,
        role_tag: roleTag
      };
      var json = JSON.stringify(payload);
      if (json === lastSentJson) return;
      lastSentJson = json;

      var sent = false;
      if (navigator.sendBeacon) {
        try {
          sent = navigator.sendBeacon(ENDPOINT, new Blob([json], { type: "text/plain;charset=UTF-8" }));
        } catch (e) { sent = false; }
      }
      if (!sent && window.fetch) {
        fetch(ENDPOINT, { method: "POST", body: json, keepalive: true, mode: "cors" }).catch(function () {});
      }
    }

    document.addEventListener("visibilitychange", function () {
      syncActive();
      videoTrackers.forEach(function (st) { st.sync(); });
      if (document.visibilityState === "hidden") flush();
    });
    addEventListener("pagehide", flush);
    setTimeout(flush, 12000);
    // First beacon ~1 s after load so even very short visits are reported
    // (a prerendered page waits until it is actually shown).
    function firstBeacon() { setTimeout(flush, 1000); }
    if (document.prerendering) {
      document.addEventListener("prerenderingchange", firstBeacon, { once: true });
    } else {
      firstBeacon();
    }
  })();
})();
