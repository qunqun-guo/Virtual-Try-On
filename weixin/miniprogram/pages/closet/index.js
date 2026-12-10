const api = require('../../utils/api')

function relativeTime(ts) {
  const diff = Date.now() - ts
  const min = Math.floor(diff / 60000)
  if (min < 1) return '刚刚'
  if (min < 60) return min + ' 分钟前'
  const hour = Math.floor(min / 60)
  if (hour < 24) return hour + ' 小时前'
  const d = new Date(ts)
  return (d.getMonth() + 1) + '月' + d.getDate() + '日'
}

Page({
  data: {
    list: [],
    empty: true
  },

  onShow() {
    this.load()
  },

  load() {
    let list = []
    try {
      list = wx.getStorageSync('tryon_history') || []
    } catch (e) {
      list = []
    }
    // 旧版本没有幂等保护，结果页每重载一次就会写一条同 task 的记录。
    // 这里按 task 去重并回写，用户打开衣橱就能自动清掉历史脏数据。
    if (Array.isArray(list) && list.length > 1) {
      const seen = {}
      const dedup = []
      list.forEach((item) => {
        const key = item.task || item.fullUrl || item.url
        if (!key) {
          dedup.push(item)
          return
        }
        if (seen[key]) return
        seen[key] = true
        dedup.push(item)
      })
      if (dedup.length !== list.length) {
        list = dedup
        try {
          wx.setStorageSync('tryon_history', list)
        } catch (e) {
          console.warn('清理重复历史失败', e)
        }
      }
    }
    const view = list.map((item) => ({
      task: item.task,
      label: item.label || '',
      garment: item.garment || '',
      time: relativeTime(item.ts),
      url: item.fullUrl || api.abs(item.url)
    }))
    this.setData({ list: view, empty: view.length === 0 })
  },

  onPreview(e) {
    const index = e.currentTarget.dataset.index
    const urls = this.data.list.map((i) => i.url)
    wx.previewImage({ current: urls[index], urls: urls })
  },

  onDelete(e) {
    const index = e.currentTarget.dataset.index
    wx.showModal({
      title: '删除这条记录？',
      content: '只删除本地记录，不影响已经保存到相册的图片',
      confirmText: '删除',
      success: (res) => {
        if (!res.confirm) return
        const list = wx.getStorageSync('tryon_history') || []
        list.splice(index, 1)
        wx.setStorageSync('tryon_history', list)
        this.load()
      }
    })
  },

  onGoTryon() {
    wx.switchTab({ url: '/pages/tryon/index' })
  }
})
