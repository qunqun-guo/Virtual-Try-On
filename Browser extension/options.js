// options.js —— 配置后端地址，测试连接
// 非扩展环境（直接用浏览器打开预览）时，chrome.* 扩展 API 不存在，提供降级 mock 避免报错；
// 真实扩展环境下 chrome.storage.local 已存在，此段不会执行，对扩展无任何影响。
if (typeof chrome === "undefined" || !chrome.storage || !chrome.storage.local) {
  const _s = {};
  const store = {
    get(keys) {
      if (keys == null) return Promise.resolve({ ..._s });
      if (typeof keys === "string") return Promise.resolve({ [keys]: _s[keys] });
      const o = {}; (Array.isArray(keys) ? keys : []).forEach(k => { o[k] = _s[k]; });
      return Promise.resolve(o);
    },
    set(items) { Object.assign(_s, items); return Promise.resolve(); },
    remove(keys) { (Array.isArray(keys) ? keys : [keys]).forEach(k => delete _s[k]); return Promise.resolve(); },
  };
  window.chrome = { storage: { local: store, sync: store } };
}

const DEFAULT_BACKEND = "http://127.0.0.1:8000";
const backendInput = document.getElementById("backend");
const msg = document.getElementById("msg");

async function load() {
  const s = await chrome.storage.local.get("backend_url");
  backendInput.value = s.backend_url || DEFAULT_BACKEND;
}

document.getElementById("saveBtn").addEventListener("click", async () => {
  const url = backendInput.value.trim().replace(/\/+$/, "");
  await chrome.storage.local.set({ backend_url: url });
  msg.className = "msg ok";
  msg.textContent = "✓ 已保存：" + url;
});

document.getElementById("testBtn").addEventListener("click", async () => {
  const url = backendInput.value.trim().replace(/\/+$/, "");
  msg.className = "msg";
  msg.textContent = "测试中…";
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 5000); // 5s 超时，避免后端无响应时一直挂起
  try {
    const res = await fetch(url + "/health", { method: "GET", signal: ctrl.signal });
    clearTimeout(timer);
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    msg.className = "msg ok";
    msg.textContent = `✓ 连接成功！模型加载状态: hd=${data.model_loaded.hd}, dc=${data.model_loaded.dc}`;
  } catch (e) {
    clearTimeout(timer);
    msg.className = "msg err";
    if ((e.message || String(e)).toLowerCase().includes("abort")) {
      msg.textContent = "✗ 连接超时（5s 未响应）：请确认后端已启动且地址正确";
    } else {
      msg.textContent = "✗ 连接失败: " + (e.message || e) + "（请确认后端已启动）";
    }
  }
});

load();
