// float-panel.js —— 注入页面：创建可拖动的「虚拟试穿」浮动面板
// 面板用 shadow DOM 与页面样式隔离，内部 iframe 加载 popup.html（复用全部现有功能）。
// 拖动标题栏可移动到页面任意位置，位置记忆到 chrome.storage.local，下次打开在原位。
// 由 background 在点击扩展图标 / 右键抓图后通过 chrome.scripting 注入。
(() => {
  // 守卫：同一页面只创建一个；已存在则置顶显示，不重复创建
  if (window.__ootd_floating_panel__) {
    const old = window.__ootd_floating_panel__;
    if (typeof old.__isMinimized === "function" && old.__isMinimized()) old.__restore();
    old.style.display = "block";
    old.style.zIndex = "2147483647";
    return;
  }

  const PANEL_W = 400;          // 面板整体宽度（含标题栏左右留白）
  const IFRAME_W = 380;         // iframe 内容宽度，与 popup body 一致
  const MAX_IFRAME_H = 640;     // iframe 最大高度（超过则内容在 iframe 内滚动）
  const TITLE_H = 36;
  const BOTTOM_GAP = 12;        // 面板底部距视口底边的留白
  const CONTENT_PAD = 6;        // iframe 贴合内容时额外留的底部余量，避免内容贴边
  const DRAG_THRESHOLD = 5;     // 拖动阈值（px），小于则视为点击，避免误触
  const STORAGE_KEY = "ootd_float_panel_pos";
  const BALL_SIZE = 44;         // 缩小后小球直径
  const BALL_EDGE_GAP = 16;     // 小球距视口左右边缘的吸附距离
  const BALL_KEY = "ootd_float_ball_pos";

  // 视口允许的 iframe 最大高度：保证整个面板（标题栏+iframe）完整落在视口内
  function viewportMaxH(top) {
    return Math.max(0, window.innerHeight - top - TITLE_H - BOTTOM_GAP);
  }

  // 读取记忆的位置，失败则用默认右上角
  chrome.storage.local.get(STORAGE_KEY)
    .then((s) => createPanel(s[STORAGE_KEY]))
    .catch(() => createPanel(null));

  function defaultPos() {
    return {
      x: Math.max(8, window.innerWidth - PANEL_W - 20),
      y: 20,
    };
  }

  function clamp(v, min, max) { return Math.max(min, Math.min(max, v)); }

  function createPanel(pos) {
    const p = pos || defaultPos();
    let iframeH = Math.min(MAX_IFRAME_H, viewportMaxH(p.y));  // 初始上限，内容消息到达后收缩贴合
    let lastContentH = 0;                                      // popup 报告的内容高度

    const host = document.createElement("div");
    host.id = "__ootd_float_panel_host__";
    Object.assign(host.style, {
      position: "fixed",
      left: p.x + "px",
      top: p.y + "px",
      width: PANEL_W + "px",
      zIndex: "2147483647",
    });
    window.__ootd_floating_panel__ = host;

    const shadow = host.attachShadow({ mode: "open" });
    shadow.innerHTML = `
      <style>
        :host { all: initial; }
        .fp-wrap {
          background: #e0e5ec;
          border-radius: 24px;
          box-shadow: 0 12px 40px rgba(0,0,0,.28), 0 2px 8px rgba(0,0,0,.10);
          overflow: hidden;
          border: 1px solid rgba(255,255,255,.6);
          font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
        }
        .fp-title {
          height: ${TITLE_H}px;
          display: flex; align-items: center; justify-content: space-between;
          padding: 0 10px 0 14px;
          cursor: move;
          user-select: none;
          background: linear-gradient(180deg, #e9edf4, #dde3ec);
          border-bottom: 1px solid rgba(0,0,0,.06);
        }
        .fp-title .t { font-size: 12.5px; font-weight: 600; color: #4a5160; letter-spacing: .2px; }
        .fp-title .t .hint { color: #9aa3b2; font-weight: 400; margin-left: 6px; font-size: 11px; }
        .fp-close {
          width: 20px; height: 20px; border-radius: 50%;
          border: none; background: rgba(0,0,0,.08); color: #7a8190;
          font-size: 12px; line-height: 1; cursor: pointer;
          display: flex; align-items: center; justify-content: center;
          transition: background .15s, color .15s;
        }
        .fp-close:hover { background: #ff6b6b; color: #fff; }
        .fp-actions { display: flex; gap: 6px; align-items: center; }
        .fp-min {
          width: 20px; height: 20px; border-radius: 50%;
          border: none; background: rgba(0,0,0,.08); color: #7a8190;
          font-size: 13px; line-height: 1; cursor: pointer; padding: 0;
          display: flex; align-items: center; justify-content: center;
          transition: background .15s, color .15s;
        }
        .fp-min:hover { background: #6d5dfc; color: #fff; }
        .fp-ball {
          position: fixed; left: 0; top: 0;
          width: 44px; height: 44px; border-radius: 50%;
          background: linear-gradient(135deg, #7c6cff, #5a4be0);
          box-shadow: 0 6px 20px rgba(90,75,224,.5), inset 0 1px 0 rgba(255,255,255,.3);
          display: none; align-items: center; justify-content: center;
          color: #fff; font-size: 20px; cursor: pointer;
          user-select: none; opacity: 0;
          transition: transform .22s cubic-bezier(.2,.8,.2,1), opacity .22s ease;
        }
        .fp-ball.visible { display: flex; opacity: 1; }
        .fp-ball:hover { transform: scale(1.12); }
        .fp-wrap {
          transition: transform .25s cubic-bezier(.2,.8,.2,1), opacity .25s ease;
          transform-origin: top right;
        }
        :host(.minimized) .fp-wrap {
          transform: scale(.12) translateY(-6px); opacity: 0; pointer-events: none;
        }
        iframe {
          display: block; width: ${IFRAME_W}px; height: ${iframeH}px;
          border: none; background: #e0e5ec;
        }
      </style>
      <div class="fp-wrap">
        <div class="fp-title">
          <span class="t">🎽 虚拟试穿<span class="hint">拖动标题栏可移动</span></span>
          <span class="fp-actions">
            <button class="fp-min" type="button" title="缩小为小球">—</button>
            <button class="fp-close" type="button" title="关闭">✕</button>
          </span>
        </div>
        <iframe src="${chrome.runtime.getURL("popup.html")}" allow="clipboard-read; clipboard-write"></iframe>
      </div>
      <div class="fp-ball" title="点击展开面板">🎽</div>
    `;

    document.body.appendChild(host);

    const iframeEl = shadow.querySelector("iframe");

    // ---------- iframe 高度自适应内容 ----------
    // popup.html 内部通过 postMessage 报告其内容高度；据此让 iframe 贴合内容，
    // 去掉内容下方的无用空白；内容超长时受 MAX/视口上限约束，iframe 内部滚动。
    function applyContentHeight(h) {
      if (!h || h <= 0) return;
      lastContentH = h;
      const top = host.getBoundingClientRect().top;
      const maxH = Math.min(MAX_IFRAME_H, viewportMaxH(top));
      const newH = Math.min(h + CONTENT_PAD, maxH);
      if (Math.abs(newH - iframeH) > 1) {
        iframeH = newH;
        iframeEl.style.height = iframeH + "px";
      }
    }
    window.addEventListener("message", (e) => {
      if (!window.__ootd_floating_panel__) return;
      if (e.source !== iframeEl.contentWindow) return;            // 只接受本面板 iframe 的消息
      const d = e.data;
      if (d && d.source === "ootd-popup" && typeof d.height === "number") {
        applyContentHeight(d.height);
      }
    });

    // 关闭按钮
    const closeBtn = shadow.querySelector(".fp-close");
    closeBtn.addEventListener("click", () => {
      host.remove();
      window.__ootd_floating_panel__ = null;
    });

    // ---------- 缩小为小球 / 点击小球展开 ----------
    const minBtn = shadow.querySelector(".fp-min");
    const ball = shadow.querySelector(".fp-ball");
    let minimized = false;
    let ballX = window.innerWidth - BALL_SIZE - BALL_EDGE_GAP;
    let ballY = Math.max(0, window.innerHeight / 2 - BALL_SIZE / 2);
    let ballDragging = false, ballMoved = false;

    // 读取小球记忆位置，没有则默认右侧居中
    chrome.storage.local.get(BALL_KEY).then((s) => {
      const bp = s && s[BALL_KEY];
      if (bp && typeof bp.x === "number" && typeof bp.y === "number") {
        ballX = clamp(bp.x, 0, Math.max(0, window.innerWidth - BALL_SIZE));
        ballY = clamp(bp.y, 0, Math.max(0, window.innerHeight - BALL_SIZE));
      }
      ball.style.left = ballX + "px";
      ball.style.top = ballY + "px";
    }).catch(() => {
      ball.style.left = ballX + "px";
      ball.style.top = ballY + "px";
    });

    function snapBallX(x) {
      return x + BALL_SIZE / 2 < window.innerWidth / 2
        ? BALL_EDGE_GAP
        : window.innerWidth - BALL_SIZE - BALL_EDGE_GAP;
    }
    function minimize() {
      if (minimized) return;
      minimized = true;
      host.classList.add("minimized");
      ball.classList.add("visible");
    }
    function restore() {
      if (!minimized) return;
      minimized = false;
      host.classList.remove("minimized");
      ball.classList.remove("visible");
    }
    minBtn.addEventListener("click", minimize);
    ball.addEventListener("click", () => {
      if (ballMoved) { ballMoved = false; return; }   // 拖动松手不触发展开
      restore();
    });
    // 暴露给顶部守卫：点击扩展图标时若处于缩小态则自动展开
    host.__isMinimized = () => minimized;
    host.__restore = restore;

    // 小球拖动：Pointer Events，松手后吸附到最近的左右边缘
    let bStartX = 0, bStartY = 0, bOrigX = 0, bOrigY = 0;
    ball.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      bStartX = e.clientX; bStartY = e.clientY;
      const rect = ball.getBoundingClientRect();
      bOrigX = rect.left; bOrigY = rect.top;
      ballDragging = false; ballMoved = false;
      try { ball.setPointerCapture(e.pointerId); } catch (_) {}
      e.preventDefault();
    });
    ball.addEventListener("pointermove", (e) => {
      try { if (!ball.hasPointerCapture(e.pointerId)) return; } catch (_) { return; }
      const dx = e.clientX - bStartX, dy = e.clientY - bStartY;
      if (!ballMoved && Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
      ballMoved = true; ballDragging = true;
      ballX = clamp(bOrigX + dx, 0, Math.max(0, window.innerWidth - BALL_SIZE));
      ballY = clamp(bOrigY + dy, 0, Math.max(0, window.innerHeight - BALL_SIZE));
      ball.style.left = ballX + "px";
      ball.style.top = ballY + "px";
    });
    function endBallDrag(e) {
      try { if (ball.hasPointerCapture(e.pointerId)) ball.releasePointerCapture(e.pointerId); } catch (_) {}
      if (ballDragging) {
        ballX = snapBallX(ballX);
        ball.style.left = ballX + "px";
        chrome.storage.local.set({ [BALL_KEY]: { x: ballX, y: ballY } }).catch(() => {});
      }
      ballDragging = false;
    }
    ball.addEventListener("pointerup", endBallDrag);
    ball.addEventListener("pointercancel", endBallDrag);

    // ---------- 拖动：Pointer Events + setPointerCapture ----------
    // 局部捕获：后续 pointermove/up 都发给标题栏，不会被 iframe 截获，也不污染全局监听。
    const titleBar = shadow.querySelector(".fp-title");
    let startX = 0, startY = 0, origX = 0, origY = 0;
    let dragging = false, moved = false;

    titleBar.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;           // 仅左键
      // 点击标题栏按钮（缩小/关闭）：不捕获指针、不 preventDefault，让按钮 click 正常触发
      if (e.target.closest && e.target.closest(".fp-actions")) return;
      startX = e.clientX; startY = e.clientY;
      const rect = host.getBoundingClientRect();
      origX = rect.left; origY = rect.top;
      dragging = false; moved = false;
      try { titleBar.setPointerCapture(e.pointerId); } catch (_) {}
      e.preventDefault();
    });

    titleBar.addEventListener("pointermove", (e) => {
      try {
        if (!titleBar.hasPointerCapture(e.pointerId)) return;
      } catch (_) { return; }
      const dx = e.clientX - startX, dy = e.clientY - startY;
      if (!moved && Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
      moved = true; dragging = true;
      const panelH = TITLE_H + iframeH;
      const nx = clamp(origX + dx, 0, Math.max(0, window.innerWidth - PANEL_W));
      const ny = clamp(origY + dy, 0, Math.max(0, window.innerHeight - panelH - BOTTOM_GAP));
      host.style.left = nx + "px";
      host.style.top = ny + "px";
    });

    function endDrag(e) {
      try {
        if (titleBar.hasPointerCapture(e.pointerId)) titleBar.releasePointerCapture(e.pointerId);
      } catch (_) {}
      if (dragging) {
        const rect = host.getBoundingClientRect();
        chrome.storage.local.set({ [STORAGE_KEY]: { x: rect.left, y: rect.top } }).catch(() => {});
      }
      dragging = false;
      if (lastContentH) applyContentHeight(lastContentH);   // 位置变了，重算高度上限
    }
    titleBar.addEventListener("pointerup", endDrag);
    titleBar.addEventListener("pointercancel", endDrag);

    // 窗口缩放时：按内容高度重算（受视口上限约束），并把面板拉回视口内
    window.addEventListener("resize", () => {
      if (!window.__ootd_floating_panel__) return;
      if (lastContentH) applyContentHeight(lastContentH);
      else {
        iframeH = Math.min(MAX_IFRAME_H, viewportMaxH(host.getBoundingClientRect().top));
        iframeEl.style.height = iframeH + "px";
      }
      const rect = host.getBoundingClientRect();
      const panelH = TITLE_H + iframeH;
      const maxLeft = Math.max(0, window.innerWidth - PANEL_W);
      const maxTop = Math.max(0, window.innerHeight - panelH - BOTTOM_GAP);
      if (rect.left > maxLeft) host.style.left = maxLeft + "px";
      if (rect.top > maxTop) host.style.top = maxTop + "px";
      // 小球：拉回视口内并重新吸附到最近边缘
      ballX = snapBallX(ballX);
      ballY = clamp(ballY, 0, Math.max(0, window.innerHeight - BALL_SIZE));
      ball.style.left = ballX + "px";
      ball.style.top = ballY + "px";
    });
  }
})();
