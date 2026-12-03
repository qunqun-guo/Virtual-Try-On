// content.js —— 注入页面：收到 popup 消息时，在页面右侧悬浮展示试穿结果对比图
// 由 popup 按需 chrome.scripting.executeScript 注入（不再全站自动注入）；
// 加守卫避免同一页面被重复注入时注册多个监听器。
(() => {
  if (window.__ootd_content_injected) return;
  window.__ootd_content_injected = true;
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    // 仅处理本插件的 show-result 消息；不匹配的消息直接忽略，
    // 且不 return true（return true 会让通道保持打开等待异步响应，造成端口泄漏）。
    // showFloatingResult 是同步的，sendResponse 同步调用即可，返回 false 关闭通道。
    if (msg && msg.action === "show-result" && msg.dataUrl) {
      showFloatingResult(msg.dataUrl);
      sendResponse({ ok: true });
      return false;
    }
    return false;
  });

  function showFloatingResult(dataUrl) {
    // 移除旧的
    const old = document.getElementById("__ootd_result_panel__");
    if (old) old.remove();

    const panel = document.createElement("div");
    panel.id = "__ootd_result_panel__";
    panel.style.cssText = [
      "position:fixed", "top:20px", "right:20px", "z-index:2147483647",
      "width:300px", "background:#fff", "border:1px solid #ddd", "border-radius:10px",
      "box-shadow:0 8px 30px rgba(0,0,0,.25)", "padding:10px",
      "font-family:sans-serif",
    ].join(";");

    const title = document.createElement("div");
    title.textContent = "🎽 试穿结果";
    title.style.cssText = "font-size:13px;font-weight:600;margin-bottom:6px;display:flex;justify-content:space-between;align-items:center;";

    const closeBtn = document.createElement("span");
    closeBtn.textContent = "✕";
    closeBtn.style.cssText = "cursor:pointer;color:#999;font-size:14px;";
    closeBtn.onclick = () => panel.remove();
    title.appendChild(closeBtn);

    const img = document.createElement("img");
    img.src = dataUrl;
    img.style.cssText = "width:100%;border-radius:6px;display:block;";

    panel.appendChild(title);
    panel.appendChild(img);
    document.body.appendChild(panel);
  }
})();
