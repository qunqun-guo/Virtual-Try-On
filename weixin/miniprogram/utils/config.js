// 后端地址配置。
// 开发者工具（PC）直接用 127.0.0.1 即可；真机预览需改成电脑的局域网 IP，
// 例如 http://192.168.1.8:8100，并在开发版里打开「开发调试」跳过域名校验。
const DEFAULT_BASE = 'http://127.0.0.1:8100'
const STORAGE_KEY = 'tryon_backend'

function getBase() {
  const saved = wx.getStorageSync(STORAGE_KEY)
  return (saved || DEFAULT_BASE).replace(/\/+$/, '')
}

function setBase(url) {
  const v = (url || '').trim().replace(/\/+$/, '')
  wx.setStorageSync(STORAGE_KEY, v || DEFAULT_BASE)
  return getBase()
}

function abs(path) {
  if (!path) return ''
  if (/^https?:\/\//i.test(path)) return path
  return getBase() + path
}

module.exports = { DEFAULT_BASE, getBase, setBase, abs }
