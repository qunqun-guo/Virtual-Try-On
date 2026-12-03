// background.js —— Service Worker：注册右键菜单，抓取页面图片转 base64 传给 popup
const MENU_ID = "ootd-tryon-cloth";

// 点击扩展图标 / 右键抓图后：在当前页面注入可拖动浮动面板；
// 若页面不可注入（chrome://、edge://、扩展页等），fallback 打开独立窗口。
async function openFloatingPanel(tab) {
  if (tab && tab.id != null) {
    try {
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["float-panel.js"] });
      return;
    } catch (e) {
      console.warn("[ootd] 注入浮动面板失败（可能是受限页面），改用独立窗口:", e);
    }
  }
  openPopupWindow();
}

function openPopupWindow() {
  chrome.windows.create({
    url: chrome.runtime.getURL("popup.html"),
    type: "popup",
    width: 420, height: 740,
  });
}

chrome.action.onClicked.addListener((tab) => { openFloatingPanel(tab); });

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: MENU_ID,
    title: "🎽 用此图作为服装试穿",
    contexts: ["image"],
  });
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID || !info.srcUrl) return;
  try {
    // 在 background（扩展上下文）fetch 不受页面 CORS 限制
    const res = await fetch(info.srcUrl);
    const blob = await res.blob();
    const dataUrl = await blobToDataUrl(blob);
    const name = (info.srcUrl.split("/").pop() || "cloth.png").split("?")[0];
    await chrome.storage.local.set({
      pendingClothDataUrl: dataUrl,
      pendingClothName: name,
    });
    // 打开浮动面板（让用户看到已填充的服装图，再上传模特图生成）
    openFloatingPanel(tab);
  } catch (e) {
    console.error("[ootd] 抓取图片失败:", e);
    // 把错误交给 popup 展示（避免右键后毫无反应）
    try {
      await chrome.storage.local.set({
        pendingClothError: "抓取图片失败（可能是该站点防盗链或需要登录）：" +
          (e && e.message ? e.message : String(e)),
      });
      await openFloatingPanel(tab);
    } catch (_) { /* 注入/开窗失败则忽略 */ }
  }
});

function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}
