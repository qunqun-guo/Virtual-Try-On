// popup.js —— 插件主界面：上传双图、调用后端 /api/tryon、展示结果
(() => {
  // 非扩展环境（直接用浏览器打开预览）时，chrome.* 扩展 API 可能缺失或不完整；
  // 采用"补全式"mock：只补齐缺失部分，绝不覆盖扩展已提供的真实 API。
  // 真实扩展环境下 storage/tabs 等均已存在，此段不会改动任何真实行为。
  if (typeof chrome === "undefined") {
    window.chrome = {};
  }
  if (!chrome.storage || !chrome.storage.local) {
    const _s = {};
    const store = {
      get(keys) {
        if (keys == null) return Promise.resolve({ ..._s });
        if (typeof keys === "string")
          return Promise.resolve({ [keys]: _s[keys] });
        const o = {};
        (Array.isArray(keys) ? keys : []).forEach((k) => {
          o[k] = _s[k];
        });
        return Promise.resolve(o);
      },
      set(items) {
        Object.assign(_s, items);
        return Promise.resolve();
      },
      remove(keys) {
        (Array.isArray(keys) ? keys : [keys]).forEach((k) => delete _s[k]);
        return Promise.resolve();
      },
    };
    chrome.storage = { local: store, sync: store };
  }
  if (!chrome.tabs) chrome.tabs = {};
  if (typeof chrome.tabs.query !== "function")
    chrome.tabs.query = async () => [];
  if (typeof chrome.tabs.sendMessage !== "function")
    chrome.tabs.sendMessage = () => {};
  // 非扩展环境下截图 API 不可用，返回一张占位图，便于在浏览器里直接预览裁剪交互
  if (typeof chrome.tabs.captureVisibleTab !== "function") {
    const _fakeShot = (() => {
      try {
        const c = document.createElement("canvas");
        c.width = 420;
        c.height = 300;
        const g = c.getContext("2d");
        g.fillStyle = "#cfd4dc";
        g.fillRect(0, 0, 420, 300);
        g.fillStyle = "#6d5dfc";
        g.fillRect(130, 70, 160, 160);
        g.fillStyle = "#fff";
        g.font = "15px sans-serif";
        g.fillText("预览：截图占位图（真实扩展中截取当前网页）", 60, 155);
        return c.toDataURL("image/png");
      } catch (e) {
        return "";
      }
    })();
    chrome.tabs.captureVisibleTab = async () => _fakeShot;
  }
  if (!chrome.runtime) chrome.runtime = {};
  if (typeof chrome.runtime.openOptionsPage !== "function") {
    chrome.runtime.openOptionsPage = () => alert("请在扩展中打开设置页");
  }
  if (!chrome.action) chrome.action = {};
  if (typeof chrome.action.openPopup !== "function")
    chrome.action.openPopup = () => {};

  const $ = (id) => document.getElementById(id);
  const DEFAULT_BACKEND = "http://127.0.0.1:8000";

  const modelInput = $("modelInput"),
    clothInput = $("clothInput");
  const modelPreview = $("modelPreview"),
    clothPreview = $("clothPreview");
  const modelBox = $("modelBox"),
    clothBox = $("clothBox");
  const generateBtn = $("generateBtn");
  const statusEl = $("status");
  const resultWrap = $("resultWrap"),
    resultImg = $("resultImg"),
    downloadBtn = $("downloadBtn");
  const stepsEl = $("steps"),
    scaleEl = $("scale");
  const stepsVal = $("stepsVal"),
    scaleVal = $("scaleVal");
  const autoPrepEl = $("autoPrep");
  const backendLabel = $("backendLabel"),
    clothHint = $("clothHint");
  // 截图功能相关元素
  const captureBtn = $("captureBtn");
  const cropModal = $("cropModal"),
    cropModalClose = $("cropModalClose");
  const cropStage = $("cropStage"),
    cropImage = $("cropImage"),
    cropSelection = $("cropSelection");
  const cropCancelBtn = $("cropCancelBtn"),
    cropConfirmBtn = $("cropConfirmBtn");
  const candidateEl = $("candidateCount"),
    candidateVal = $("candidateVal");

  // 服装类型模板：与 OOTDiffusion/run/preprocess_garment.py 的 GARMENT_PRESETS 保持一致
  const GARMENT_PRESETS = {
    short_jacket: { category: "Upper-body", modelType: "auto", hemRatio: "0.58", steps: 30, scale: 2.0, candidate: 3 },
    shirt: { category: "Upper-body", modelType: "auto", hemRatio: "0.72", steps: 30, scale: 2.0, candidate: 3 },
    long_coat: { category: "Upper-body", modelType: "auto", hemRatio: "0.85", steps: 35, scale: 2.2, candidate: 3 },
    dress: { category: "Dress", modelType: "dc", hemRatio: "", steps: 30, scale: 2.0, candidate: 3 },
    bottom: { category: "Lower-body", modelType: "dc", hemRatio: "", steps: 30, scale: 2.0, candidate: 3 },
  };
  const garmentTypeEl = $("garmentType");
  const PRESET_LOCK_IDS = ["category", "modelType", "hemRatio", "steps", "scale", "candidateCount"];

  function applyGarmentPreset() {
    if (!garmentTypeEl) return;
    const preset = GARMENT_PRESETS[garmentTypeEl.value];
    PRESET_LOCK_IDS.forEach((id) => {
      const el = $(id);
      if (el) el.disabled = Boolean(preset);
    });
    if (!preset) return;
    $("category").value = preset.category;
    $("modelType").value = preset.modelType;
    if ($("hemRatio")) $("hemRatio").value = preset.hemRatio;
    stepsEl.value = preset.steps;
    scaleEl.value = preset.scale;
    candidateEl.value = preset.candidate;
    stepsEl.dispatchEvent(new Event("input"));
    scaleEl.dispatchEvent(new Event("input"));
    candidateEl.dispatchEvent(new Event("input"));
  }
  if (garmentTypeEl) garmentTypeEl.addEventListener("change", applyGarmentPreset);

  let modelFile = null,
    clothFile = null;
  let lastResultDataUrl = null;

  // ---------- 读取配置 ----------
  async function getBackend() {
    const s = await chrome.storage.local.get("backend_url");
    return s.backend_url || DEFAULT_BACKEND;
  }

  async function refreshBackendLabel() {
    const url = await getBackend();
    backendLabel.textContent = "后端: " + url;
  }

  // ---------- 图片预览 ----------
  function bindPreview(input, preview, box, setter) {
    input.addEventListener("change", () => {
      const f = input.files && input.files[0];
      if (!f) return;
      setter(f);
      const url = URL.createObjectURL(f);
      preview.src = url;
      preview.hidden = false;
      box.classList.add("has-image");
      updateGenerateBtn();
    });
  }
  bindPreview(modelInput, modelPreview, modelBox, (f) => {
    modelFile = f;
  });
  bindPreview(clothInput, clothPreview, clothBox, (f) => {
    clothFile = f;
    clothHint.textContent = "";
  });

  // 滑块：数值显示 + 轨道渐变填充随数值变化
  function updateRangeFill(el) {
    const min = +el.min,
      max = +el.max,
      pct = ((+el.value - min) / (max - min)) * 100;
    el.style.background = `linear-gradient(90deg, var(--color-blurple) 0%, var(--color-blurple) ${pct}%, transparent ${pct}%, transparent 100%)`;
  }
  stepsEl.addEventListener("input", () => {
    stepsVal.textContent = stepsEl.value;
    updateRangeFill(stepsEl);
  });
  scaleEl.addEventListener("input", () => {
    scaleVal.textContent = scaleEl.value;
    updateRangeFill(scaleEl);
  });
  updateRangeFill(stepsEl);
  updateRangeFill(scaleEl);
  if (candidateEl && candidateVal) {
    candidateEl.addEventListener("input", () => {
      candidateVal.textContent = candidateEl.value;
      updateRangeFill(candidateEl);
    });
    updateRangeFill(candidateEl);
  }

  // ---------- 参数说明弹窗（点击 ? 按钮介绍推理步数 / 引导强度的影响）----------
  const HELP_CONTENT = {
    steps: {
      title: "推理步数（n_steps）",
      html:
        '<p>扩散模型从随机噪声一步步"打磨"出最终图像的<strong>迭代次数</strong>。</p>' +
        "<ul>" +
        "<li><strong>调高</strong>：细节更丰富、边缘更清晰、纹理更细腻，但生成速度变慢、耗时增加。</li>" +
        "<li><strong>调低</strong>：生成更快，但步数过低（如低于 15）会出现模糊、噪点、服装纹理丢失。</li>" +
        "<li><strong>建议</strong>：默认 25 是画质与速度的平衡点；想更快可降到 15–20，追求细节可升到 30–40。</li>" +
        "</ul>" +
        '<p class="help-range">当前可调范围：<strong>10 – 40</strong></p>',
    },
    scale: {
      title: "引导强度（image_scale）",
      html:
        '<p>模型对服装参考图的<strong>"遵循程度"</strong>，决定生成结果有多贴近你上传的服装原图。</p>' +
        "<ul>" +
        "<li><strong>调高</strong>：更贴合服装原图的颜色、图案、款式，服装还原度高；但过高（如大于 3）可能出现过曝、色偏、伪影或人物不自然。</li>" +
        "<li><strong>调低</strong>：生成更自由、与模特融合更自然，但服装特征可能变弱，看起来像换了一件衣服。</li>" +
        "<li><strong>建议</strong>：默认 1.5 适合大多数情况；服装细节重要（花纹、logo、特殊剪裁）时可适当升到 2.0–2.5。</li>" +
        "</ul>" +
        '<p class="help-range">当前可调范围：<strong>1.0 – 5.0</strong></p>',
    },
  };

  const helpModal = $("helpModal");
  const helpModalTitle = $("helpModalTitle");
  const helpModalBody = $("helpModalBody");
  const helpModalClose = $("helpModalClose");

  function openHelpModal(key) {
    const c = HELP_CONTENT[key];
    if (!c) return;
    document
      .querySelectorAll(".neu-select.open")
      .forEach((w) => w.classList.remove("open"));
    helpModalTitle.textContent = c.title;
    helpModalBody.innerHTML = c.html;
    helpModal.hidden = false;
  }
  function closeHelpModal() {
    helpModal.hidden = true;
  }

  document.querySelectorAll(".help-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      openHelpModal(btn.dataset.help);
    });
  });
  helpModalClose.addEventListener("click", (e) => {
    e.stopPropagation();
    closeHelpModal();
  });
  helpModal.addEventListener("click", (e) => {
    if (e.target === helpModal) closeHelpModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!cropModal.hidden) {
      closeCropModal();
      return;
    } // 裁剪弹窗优先关闭
    closeHelpModal();
  });

  // ---------- 截图功能：截取当前网页 → 框选裁剪 → 作为服装图 ----------
  // 复用既有渲染链路：裁剪得到 File 后，与本地上传走同一套赋值（不改动 bindPreview）
  function applyClothFile(file, hint) {
    clothFile = file;
    clothPreview.src = URL.createObjectURL(file);
    clothPreview.hidden = false;
    clothBox.classList.add("has-image");
    if (hint != null) clothHint.textContent = hint;
    updateGenerateBtn();
  }

  function postPanel(action) {
    // 通知 float-panel（父页面）隐藏/恢复浮动面板，避免把面板本身截进图里
    try {
      window.parent.postMessage({ source: "ootd-popup", action }, "*");
    } catch (e) {}
  }

  async function captureCurrentTab() {
    captureBtn.disabled = true;
    statusEl.className = "status";
    statusEl.textContent = "正在截取当前网页…";
    try {
      postPanel("hide-panel"); // 先隐藏浮动面板
      await new Promise((r) => setTimeout(r, 180)); // 等一帧重绘，确保面板已消失
      let dataUrl;
      try {
        dataUrl = await chrome.tabs.captureVisibleTab(null, { format: "png" });
      } finally {
        postPanel("show-panel"); // 无论成败都恢复面板
      }
      if (!dataUrl) throw new Error("未获取到截图");
      await openCropModal(dataUrl);
      statusEl.textContent = "请框选服装区域，确认后作为服装图";
    } catch (err) {
      statusEl.className = "status error";
      statusEl.textContent =
        "截图失败：" + (err && err.message ? err.message : err);
    } finally {
      captureBtn.disabled = false;
    }
  }
  captureBtn.addEventListener("click", captureCurrentTab);

  // ---- 裁剪弹窗：在截图上拖拽框选（rubber-band）----
  let cropRect = null; // 当前选区 {x,y,w,h}，相对于 cropStage 的显示坐标
  let cropStart = null; // 拖拽起点

  function openCropModal(dataUrl) {
    return new Promise((resolve) => {
      cropImage.onload = () => {
        cropRect = null;
        cropStart = null;
        resetCropSelection();
        cropConfirmBtn.disabled = true;
        cropModal.hidden = false;
        resolve();
      };
      cropImage.onerror = () => resolve();
      cropImage.src = dataUrl;
    });
  }
  function closeCropModal() {
    cropModal.hidden = true;
    cropRect = null;
    cropStart = null;
    resetCropSelection();
  }
  function resetCropSelection() {
    cropSelection.hidden = true;
    cropSelection.style.left = "";
    cropSelection.style.top = "";
    cropSelection.style.width = "";
    cropSelection.style.height = "";
  }
  function stagePoint(e) {
    const r = cropStage.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(r.width, e.clientX - r.left)),
      y: Math.max(0, Math.min(r.height, e.clientY - r.top)),
    };
  }
  function paintCropSelection() {
    if (!cropRect) return;
    cropSelection.hidden = false;
    cropSelection.style.left = cropRect.x + "px";
    cropSelection.style.top = cropRect.y + "px";
    cropSelection.style.width = cropRect.w + "px";
    cropSelection.style.height = cropRect.h + "px";
  }
  function onCropMove(e) {
    if (!cropStart) return;
    const p = stagePoint(e);
    cropRect = {
      x: Math.min(cropStart.x, p.x),
      y: Math.min(cropStart.y, p.y),
      w: Math.abs(p.x - cropStart.x),
      h: Math.abs(p.y - cropStart.y),
    };
    paintCropSelection();
  }
  function onCropUp() {
    document.removeEventListener("mousemove", onCropMove);
    cropStart = null;
    if (cropRect && cropRect.w >= 8 && cropRect.h >= 8) {
      cropConfirmBtn.disabled = false;
    } else {
      cropRect = null;
      cropConfirmBtn.disabled = true;
      resetCropSelection();
    }
  }
  cropStage.addEventListener("mousedown", (e) => {
    e.preventDefault();
    cropStart = stagePoint(e);
    cropRect = { x: cropStart.x, y: cropStart.y, w: 0, h: 0 };
    paintCropSelection();
    cropConfirmBtn.disabled = true;
    document.addEventListener("mousemove", onCropMove);
    document.addEventListener("mouseup", onCropUp, { once: true });
  });

  // 确认裁剪：选区映射回原图坐标 → canvas 裁剪 → File → 写入服装图
  cropConfirmBtn.addEventListener("click", () => {
    if (!cropRect) return;
    const img = cropImage;
    const scaleX = img.naturalWidth / img.clientWidth;
    const scaleY = img.naturalHeight / img.clientHeight;
    const sx = Math.max(0, Math.round(cropRect.x * scaleX));
    const sy = Math.max(0, Math.round(cropRect.y * scaleY));
    const sw = Math.max(
      1,
      Math.min(img.naturalWidth - sx, Math.round(cropRect.w * scaleX)),
    );
    const sh = Math.max(
      1,
      Math.min(img.naturalHeight - sy, Math.round(cropRect.h * scaleY)),
    );
    const canvas = document.createElement("canvas");
    canvas.width = sw;
    canvas.height = sh;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
    canvas.toBlob((blob) => {
      if (!blob) {
        statusEl.className = "status error";
        statusEl.textContent = "裁剪失败，请重试";
        return;
      }
      const file = new File([blob], "screenshot_cloth.png", {
        type: blob.type,
      });
      applyClothFile(file, "（来自网页截图）");
      closeCropModal();
      statusEl.className = "status";
      statusEl.textContent = "已截取并裁剪，作为服装图，可生成试穿效果";
    }, "image/png");
  });
  cropModalClose.addEventListener("click", (e) => {
    e.stopPropagation();
    closeCropModal();
  });
  cropCancelBtn.addEventListener("click", closeCropModal);
  cropModal.addEventListener("click", (e) => {
    if (e.target === cropModal) closeCropModal();
  });

  function updateGenerateBtn() {
    generateBtn.disabled = !(modelFile && clothFile);
  }

  // ---------- 右键传来的服装图（background 存入 storage）----------
  async function loadPendingCloth() {
    const s = await chrome.storage.local.get([
      "pendingClothDataUrl",
      "pendingClothName",
    ]);
    if (s.pendingClothDataUrl) {
      clothPreview.src = s.pendingClothDataUrl;
      clothPreview.hidden = false;
      clothBox.classList.add("has-image");
      clothHint.textContent = "（来自页面右键）";
      // dataURL → File
      const res = await fetch(s.pendingClothDataUrl);
      const blob = await res.blob();
      clothFile = new File([blob], s.pendingClothName || "cloth.png", {
        type: blob.type,
      });
      await chrome.storage.local.remove([
        "pendingClothDataUrl",
        "pendingClothName",
      ]);
      updateGenerateBtn();
    }
  }

  // 右键抓图失败时 background 存入的错误提示，打开 popup 时展示一次
  async function loadPendingError() {
    const s = await chrome.storage.local.get("pendingClothError");
    if (s.pendingClothError) {
      statusEl.className = "status error";
      statusEl.textContent = s.pendingClothError;
      await chrome.storage.local.remove("pendingClothError");
    }
  }

  // ---------- 调后端生成 ----------
  async function generate() {
    if (!modelFile || !clothFile) return;
    generateBtn.disabled = true;
    generateBtn.classList.add("loading");
    generateBtn.textContent =
      "生成中…（首次加载模型约 2-4 分钟，之后约 30-60s）";
    statusEl.className = "status";
    statusEl.textContent = "正在上传并推理，请稍候…";
    resultWrap.hidden = true;

    const backend = await getBackend();
    const form = new FormData();
    form.append("model_image", modelFile);
    form.append("cloth_image", clothFile);
    form.append("category", $("category").value);
    form.append("model_type", $("modelType").value);
    form.append("garment_type", garmentTypeEl ? garmentTypeEl.value : "auto");
    form.append("n_steps", stepsEl.value);
    form.append("image_scale", scaleEl.value);
    form.append("auto_preprocess", autoPrepEl.checked ? "true" : "false");
    form.append("seed", "-1");
    const hemVal = $("hemRatio") ? $("hemRatio").value : "";
    if (hemVal) form.append("hem_ratio", hemVal);  // 留空=后端按服装比例自动估计
    form.append(
      "candidate_count",
      $("candidateCount") ? $("candidateCount").value : "1",
    );

    const ctrl = new AbortController();
    // 10 分钟：覆盖最慢的首次模型加载（本机实测首次约 170s），避免客户端先于后端超时
    const timer = setTimeout(() => ctrl.abort(), 600000);

    // 单次请求：成功返回结果 JSON，失败抛 Error（消息含 HTTP 状态 / detail）
    async function requestTryon() {
      const res = await fetch(backend + "/api/tryon", {
        method: "POST",
        body: form,
        signal: ctrl.signal,
      });
      if (!res.ok) {
        let msg = "HTTP " + res.status;
        try {
          const j = await res.json();
          if (j.detail) msg = j.detail;
        } catch (_) {}
        throw new Error(msg);
      }
      return res.json();
    }

    // 后端可能仍在跑上一个被客户端中断的请求（占着推理锁）→ 轮询 /health 等空闲
    async function waitForIdle(maxWaitMs) {
      const t0 = Date.now();
      while (Date.now() - t0 < maxWaitMs) {
        const waited = Math.round((Date.now() - t0) / 1000);
        statusEl.textContent = `服务正在处理上一请求，等待空闲…（已等 ${waited}s）`;
        try {
          const h = await fetch(backend + "/health", { signal: ctrl.signal });
          if (h.ok) {
            const j = await h.json();
            if (!j.busy) return true;
          }
        } catch (_) {
          /* /health 不通则继续等，最终交给请求报错 */
        }
        await new Promise((r) => setTimeout(r, 3000));
      }
      return false;
    }

    try {
      let data;
      try {
        data = await requestTryon();
      } catch (e) {
        const msg = e.message || String(e);
        // 收到 429/忙：等后端空闲后自动重试一次（解决"伪 429"）
        if (msg.includes("忙") || msg.includes("429")) {
          const idle = await waitForIdle(300000);
          if (!idle) throw new Error("等待服务空闲超时（上一请求仍未完成）");
          statusEl.className = "status";
          statusEl.textContent = "服务已空闲，重新提交推理…";
          data = await requestTryon();
        } else {
          throw e;
        }
      }
      lastResultDataUrl = "data:image/png;base64," + data.image;
      resultImg.src = lastResultDataUrl;
      downloadBtn.href = lastResultDataUrl;
      resultWrap.hidden = false;
      if (data.quality_warning) {
        statusEl.className = "status error";
        statusEl.textContent = `完成（用时 ${data.elapsed}s），但${data.quality_warning}`;
      } else {
        statusEl.className = "status success";
        statusEl.textContent = `完成 ✓ 用时 ${data.elapsed}s（${data.category} / ${data.model_type}）`;
      }
    } catch (e) {
      statusEl.className = "status error";
      const msg = e.message || String(e);
      if (/abort/i.test(msg)) {
        statusEl.textContent =
          "请求超时或被中断（后端可能仍在推理，稍后可重试）";
      } else if (msg.includes("忙") || msg.includes("429")) {
        statusEl.textContent = "服务正忙：" + msg + "（请稍后重试）";
      } else {
        statusEl.textContent =
          "失败: " + msg + "（请确认后端已启动：" + backend + "）";
      }
    } finally {
      clearTimeout(timer);
      generateBtn.disabled = false;
      generateBtn.classList.remove("loading");
      generateBtn.textContent = "生成试穿效果";
      updateGenerateBtn();
    }
  }
  generateBtn.addEventListener("click", generate);

  // 在当前页面悬浮展示结果对比（按需注入 content.js，依赖 activeTab + scripting 权限）
  $("showOnPageBtn").addEventListener("click", async () => {
    if (!lastResultDataUrl) return;
    const [tab] = await chrome.tabs.query({
      active: true,
      currentWindow: true,
    });
    if (tab && tab.id) {
      if (chrome.scripting) {
        try {
          await chrome.scripting.executeScript({
            target: { tabId: tab.id },
            files: ["content.js"],
          });
        } catch (e) {
          console.error("[ootd] 注入 content.js 失败:", e);
        }
      }
      chrome.tabs.sendMessage(tab.id, {
        action: "show-result",
        dataUrl: lastResultDataUrl,
      });
    }
  });

  $("openOptions").addEventListener("click", (e) => {
    e.preventDefault();
    chrome.runtime.openOptionsPage();
  });

  // ---------- 自定义新拟物下拉（原生 select 弹层无法 CSS 美化，用 div 重绘）----------
  function initCustomSelects() {
    const arrowSvg =
      '<svg class="neu-select-arrow" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>';

    function closeAll() {
      document
        .querySelectorAll(".neu-select.open")
        .forEach((w) => w.classList.remove("open"));
    }
    document.addEventListener("click", closeAll);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeAll();
    });

    document.querySelectorAll(".field select").forEach((sel) => {
      const wrap = document.createElement("div");
      wrap.className = "neu-select";

      const trigger = document.createElement("button");
      trigger.type = "button";
      trigger.className = "neu-select-trigger";
      trigger.innerHTML = '<span class="neu-select-label"></span>' + arrowSvg;
      const labelEl = trigger.querySelector(".neu-select-label");

      const panel = document.createElement("div");
      panel.className = "neu-select-panel";

      const options = Array.from(sel.options);
      options.forEach((o) => {
        const item = document.createElement("div");
        item.className = "neu-select-option" + (o.selected ? " selected" : "");
        item.dataset.value = o.value;
        item.textContent = o.textContent;
        item.addEventListener("click", (e) => {
          e.stopPropagation();
          sel.value = o.value;
          labelEl.textContent = o.textContent;
          panel
            .querySelectorAll(".neu-select-option")
            .forEach((x) => x.classList.remove("selected"));
          item.classList.add("selected");
          sel.dispatchEvent(new Event("change", { bubbles: true }));
          closeAll();
        });
        panel.appendChild(item);
      });

      const cur = options[sel.selectedIndex] || options[0];
      labelEl.textContent = cur ? cur.textContent : "";

      trigger.addEventListener("click", (e) => {
        e.stopPropagation();
        const willOpen = !wrap.classList.contains("open");
        closeAll();
        if (willOpen) wrap.classList.add("open");
      });

      sel.replaceWith(wrap); // 用自定义组件原位替换原生 select
      wrap.appendChild(sel); // 原生 select 移入组件内（CSS 隐藏，仅存值）
      wrap.appendChild(trigger);
      wrap.appendChild(panel);
    });
  }

  // 默认模特图：打开即展示，并加载为 File 可直接用于生成（点击框可重新上传替换）
  async function loadDefaultModel() {
    try {
      const res = await fetch("default_model.png?v=2", { cache: "no-cache" });
      if (!res.ok) return;
      const blob = await res.blob();
      modelFile = new File([blob], "default_model.png", {
        type: blob.type || "image/png",
      });
      modelPreview.src = "default_model.png?v=2";
      modelPreview.hidden = false;
      modelBox.classList.add("has-image");
      updateGenerateBtn();
    } catch (_) {
      /* 资源缺失时静默，保持空态 */
    }
  }

  // 默认服装图（右键传来的 pending 服装图会在之后覆盖它，优先级更高）
  async function loadDefaultCloth() {
    try {
      const res = await fetch("default_cloth.png?v=1", { cache: "no-cache" });
      if (!res.ok) return;
      const blob = await res.blob();
      clothFile = new File([blob], "default_cloth.png", {
        type: blob.type || "image/png",
      });
      clothPreview.src = "default_cloth.png?v=1";
      clothPreview.hidden = false;
      clothHint.textContent = "";
      clothBox.classList.add("has-image");
      updateGenerateBtn();
    } catch (_) {
      /* 资源缺失时静默，保持空态 */
    }
  }

  // ---------- 初始化（顺序执行：默认图 → pending 服装图优先覆盖） ----------
  (async () => {
    refreshBackendLabel();
    initCustomSelects();
    updateGenerateBtn();
    await loadDefaultModel();
    await loadDefaultCloth();
    await loadPendingCloth(); // 右键菜单传来的服装图优先于默认图
    await loadPendingError(); // 右键抓图失败时的错误提示
    updateGenerateBtn();
  })();
})();

// 把本页内容高度报告给父窗口（float-panel.js），让浮动面板 iframe 高度贴合内容，
// 去掉内容下方的无用空白。内容变化（生成结果/状态文字/图片加载）时自动重报。
// 放在外部 .js（popup.js）而非内联 <script>，因为 Manifest V3 禁止扩展页面的内联脚本。
(() => {
  let lastReportedH = 0;
  function reportHeight() {
    // 用 body 的高度度量真实内容高度：
    // documentElement 是根元素，其 clientHeight 等于 iframe 视口高度，
    // 当内容比视口矮时 documentElement.scrollHeight 会被钳制为视口高度，
    // 导致面板无法收缩到贴合内容；body.scrollHeight 始终反映内容真实高度。
    const body = document.body;
    const h = body
      ? Math.max(body.scrollHeight, body.offsetHeight)
      : document.documentElement.scrollHeight;
    // 高度未变化则不发消息：ResizeObserver 已覆盖大多数布局变化，
    // 轮询仅兜底，避免每秒向父窗口发送无效 postMessage。
    if (h === lastReportedH) return;
    lastReportedH = h;
    try {
      window.parent.postMessage({ source: "ootd-popup", height: h }, "*");
    } catch (e) {}
  }
  if (window.ResizeObserver) {
    const ro = new ResizeObserver(reportHeight);
    ro.observe(document.documentElement);
    ro.observe(document.body);
  }
  reportHeight();
  window.addEventListener("load", reportHeight);
  setInterval(reportHeight, 2000); // 兜底：捕获漏检的布局变化（降频 + 仅变化时发消息）
})();
