const { getBase, setBase, DEFAULT_BASE } = require('../../utils/config')
const api = require('../../utils/api')

Page({
  data: {
    base: '',
    input: '',
    testing: false,
    statusText: '',
    statusOk: false,
    detail: ''
  },

  onLoad() {
    const base = getBase()
    this.setData({ base: base, input: base })
  },

  onShow() {
    this.setData({ base: getBase() })
  },

  onInput(e) {
    this.setData({ input: e.detail.value })
  },

  onSave() {
    const value = setBase(this.data.input)
    this.setData({ base: value, input: value })
    wx.showToast({ title: '已保存', icon: 'none' })
  },

  onReset() {
    const value = setBase(DEFAULT_BASE)
    this.setData({ base: value, input: value })
    wx.showToast({ title: '已恢复默认', icon: 'none' })
  },

  onTest() {
    if (this.data.testing) return
    this.setData({ testing: true, statusText: '连接中…', statusOk: false, detail: '' })
    const startedAt = Date.now()
    api.health()
      .then((res) => {
        const cost = Date.now() - startedAt
        const files = res.files || {}
        const models = res.model_loaded || {}
        const loaded = Object.keys(models).filter((k) => models[k])
        this.setData({
          testing: false,
          statusOk: true,
          statusText: '连接正常 · ' + cost + 'ms',
          detail: '已加载模型：' + (loaded.length ? loaded.join('/') : '暂无（首次生成时加载）') +
            ' · 排队 ' + (res.queue || 0) +
            ' · 图片 ' + (files.uploads || 0) + '/' + (files.results || 0)
        })
      })
      .catch((err) => {
        this.setData({
          testing: false,
          statusOk: false,
          statusText: '连接失败',
          detail: err.message
        })
      })
  },

  onClearHistory() {
    wx.showModal({
      title: '清空衣橱记录？',
      content: '只清除本地列表，后端图片仍按 24 小时自动清理',
      confirmText: '清空',
      success: (res) => {
        if (!res.confirm) return
        wx.removeStorageSync('tryon_history')
        wx.showToast({ title: '已清空', icon: 'none' })
      }
    })
  },

  onCopyBase() {
    wx.setClipboardData({ data: this.data.base })
  }
})
