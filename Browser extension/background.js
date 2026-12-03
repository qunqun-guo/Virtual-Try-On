// background.js —— Service Worker：注册右键菜单，抓取页面图片转 base64 传给 popup
const MENU_ID = "ootd-tryon-cloth";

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
    // 打开 popup（让用户看到已填充的服装图，再上传模特图生成）
    chrome.action.openPopup();
  } catch (e) {
    console.error("[ootd] 抓取图片失败:", e);
    // 把错误交给 popup 展示（避免右键后毫无反应）
    try {
      await chrome.storage.local.set({
        pendingClothError: "抓取图片失败（可能是该站点防盗链或需要登录）：" +
          (e && e.message ? e.message : String(e)),
      });
      await chrome.action.openPopup();
    } catch (_) { /* openPopup 需用户手势，失败则忽略 */ }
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
