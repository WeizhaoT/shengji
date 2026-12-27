/* Shared trajectory-based drag card selection for DoubleHearts & Shengji. */
(function () {
  "use strict";

  const DRAG_THRESHOLD_PX = 6;
  const SAMPLE_STEP_PX = 4;

  function createTrailOverlay() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.style.position = "fixed";
    svg.style.inset = "0";
    svg.style.width = "100vw";
    svg.style.height = "100vh";
    svg.style.pointerEvents = "none";
    svg.style.zIndex = "9999";

    const polyGlow = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    polyGlow.setAttribute("fill", "none");
    polyGlow.setAttribute("stroke", "rgba(250, 204, 21, 0.35)");
    polyGlow.setAttribute("stroke-width", "9");
    polyGlow.setAttribute("stroke-linecap", "round");
    polyGlow.setAttribute("stroke-linejoin", "round");

    const poly = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", "rgba(254, 240, 138, 0.92)");
    poly.setAttribute("stroke-width", "2.6");
    poly.setAttribute("stroke-linecap", "round");
    poly.setAttribute("stroke-linejoin", "round");

    svg.appendChild(polyGlow);
    svg.appendChild(poly);
    document.body.appendChild(svg);
    return { svg, polyGlow, poly };
  }

  function topmostCardAt(snapshots, x, y) {
    let best = null;
    for (let i = snapshots.length - 1; i >= 0; i--) {
      const s = snapshots[i];
      if (x >= s.left && x <= s.right && y >= s.top && y <= s.bottom) {
        if (!best || s.z > best.z || (s.z === best.z && s.order > best.order)) {
          best = s;
        }
      }
    }
    return best;
  }

  function hitTestSegment(snapshots, x0, y0, x1, y1, onHit) {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const dist = Math.hypot(dx, dy);
    const steps = Math.max(1, Math.ceil(dist / SAMPLE_STEP_PX));
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const hit = topmostCardAt(snapshots, x0 + dx * t, y0 + dy * t);
      if (hit) onHit(hit);
    }
  }

  /**
   * Attach pointer-drag trajectory selection to a card hand container.
   *
   * opts:
   *   container: HTMLElement
   *   cardSelector: string (e.g. ".hand-card" or ".card-hand")
   *   getId: (el) => number
   *   isEnabled?: () => boolean
   *   onToggle: (el, id) => void
   *   onFinish?: (touchedCount) => void
   */
  window.attachCardDragSelect = function attachCardDragSelect(opts) {
    const container = opts.container;
    if (!container) return;

    let activePointerId = null;
    let startX = 0;
    let startY = 0;
    let prevX = 0;
    let prevY = 0;
    let dragging = false;
    let suppressClick = false;
    let snapshots = [];
    let touchedIds = new Set();
    let trail = null;
    let trailPoints = [];

    function snapshotCards() {
      const els = container.querySelectorAll(opts.cardSelector);
      const out = [];
      for (let i = 0; i < els.length; i++) {
        const el = els[i];
        const id = opts.getId(el);
        if (!Number.isFinite(id)) continue;
        const r = el.getBoundingClientRect();
        if (r.width <= 0 || r.height <= 0) continue;
        const zRaw = parseInt(el.style.zIndex || getComputedStyle(el).zIndex, 10);
        out.push({
          el,
          id,
          left: r.left,
          right: r.right,
          top: r.top,
          bottom: r.bottom,
          z: Number.isFinite(zRaw) ? zRaw : i,
          order: i,
        });
      }
      return out;
    }

    function updateTrail(x, y) {
      if (!trail) trail = createTrailOverlay();
      const last = trailPoints[trailPoints.length - 1];
      if (!last || Math.hypot(x - last[0], y - last[1]) >= 2) {
        trailPoints.push([x, y]);
        if (trailPoints.length > 256) trailPoints.shift();
        const ptsAttr = trailPoints.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
        trail.poly.setAttribute("points", ptsAttr);
        trail.polyGlow.setAttribute("points", ptsAttr);
      }
    }

    function clearVisuals() {
      for (const s of snapshots) s.el.classList.remove("drag-hit");
      if (trail && trail.svg.parentNode) trail.svg.parentNode.removeChild(trail.svg);
      trail = null;
      trailPoints = [];
    }

    function handleHit(snap) {
      if (touchedIds.has(snap.id)) return;
      touchedIds.add(snap.id);
      snap.el.classList.add("drag-hit");
      opts.onToggle(snap.el, snap.id);
    }

    function endDrag() {
      if (activePointerId === null) return;
      const wasDragging = dragging;
      const count = touchedIds.size;
      activePointerId = null;
      dragging = false;
      clearVisuals();
      snapshots = [];
      touchedIds = new Set();
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerCancel);
      window.removeEventListener("blur", endDrag);

      if (wasDragging) {
        suppressClick = true;
        setTimeout(() => {
          suppressClick = false;
        }, 0);
        if (opts.onFinish) opts.onFinish(count);
      }
    }

    function onPointerMove(ev) {
      if (ev.pointerId !== activePointerId) return;
      const x = ev.clientX;
      const y = ev.clientY;

      if (!dragging) {
        if (Math.hypot(x - startX, y - startY) < DRAG_THRESHOLD_PX) return;
        dragging = true;
        updateTrail(startX, startY);
        hitTestSegment(snapshots, startX, startY, x, y, handleHit);
      } else {
        hitTestSegment(snapshots, prevX, prevY, x, y, handleHit);
      }
      updateTrail(x, y);
      prevX = x;
      prevY = y;
      ev.preventDefault();
    }

    function onPointerUp(ev) {
      if (ev.pointerId !== activePointerId) return;
      endDrag();
    }

    function onPointerCancel(ev) {
      if (ev.pointerId !== activePointerId) return;
      endDrag();
    }

    container.addEventListener("pointerdown", (ev) => {
      if (ev.pointerType === "mouse" && ev.button !== 0) return;
      if (opts.isEnabled && !opts.isEnabled()) return;
      if (activePointerId !== null) endDrag();
      snapshots = snapshotCards();
      if (snapshots.length === 0) return;
      activePointerId = ev.pointerId;
      startX = prevX = ev.clientX;
      startY = prevY = ev.clientY;
      dragging = false;
      touchedIds = new Set();
      window.addEventListener("pointermove", onPointerMove, { passive: false });
      window.addEventListener("pointerup", onPointerUp);
      window.addEventListener("pointercancel", onPointerCancel);
      window.addEventListener("blur", endDrag);
    });

    container.addEventListener(
      "click",
      (ev) => {
        if (suppressClick) {
          ev.preventDefault();
          ev.stopPropagation();
          suppressClick = false;
        }
      },
      true
    );
  };
})();
