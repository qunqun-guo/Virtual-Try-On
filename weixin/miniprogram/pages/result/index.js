const api = require('../../utils/api')

const STAGE_TEXT = {
  queued: '排队中',
  loading: '正在加载模型',
  inference: '正在生成',
  finished: '已完成',
  failed: '生成失败'
}

const BAD_REASONS = ['脸/五官变形', '衣服结构不对', '背景被改变', '手部异常', '颜色或材质不符']

Page({
  data: {
    taskId: '',
    modelPath: '',
    label: '',
    garment: '',
    busy: true,
    status: 'queued',
    stageText: '排队中',
    elapsed: 0,
    queue: 0,
    resultUrl: '',
    splitPct: 50,
    qualityWarning: '',
    error: '',
    feedbackDone: false,
    coverageText: ''
  },

  onLoad(query) {
    this.compareRect = null   // 对比区容器尺寸，结果渲染后才测量
    this.imgRange = null      // aspectFit 后图片在容器内的可见范围（百分比）
    this.touchMoved = false   // 用于区分「拖动」与「点击放大」
    this.savedTaskId = ''     // 已经写入衣橱的任务号，避免重复写
    this.setData({
      taskId: query.task || '',
      modelPath: query.model ? decodeURIComponent(query.model) : '',
      label: query.label ? decodeURIComponent(query.label) : '',
      garment: query.garment || ''
    })
    this.startPoll()
  },

  onShow() {
    if (this.data.busy && !this.poller) {
      this.startPoll()
    }
    // 从相册或其他页返回时重新测量，避免尺寸漂移
    if (!this.data.busy && this.data.resultUrl) {
      wx.nextTick(() => this.measure())
    }
  },

  onHide() {
    this.stopPoll()
  },

  onUnload() {
    this.stopPoll()
  },

  stopPoll() {
    if (this.poller) {
      this.poller.stop()
      this.poller = null
    }
  },

  startPoll() {
    if (!this.data.taskId) {
      this.setData({ busy: false, error: '任务号缺失，请返回重试' })
      return
    }
    this.poller = api.pollTask(this.data.taskId, (view) => this.onTick(view))
    this.poller.promise
      .then((view) => this.onDone(view))
      .catch((err) => this.onFail(err))
  },

  onTick(view) {
    const patch = {
      status: view.status,
      stageText: STAGE_TEXT[view.stage] || STAGE_TEXT[view.status] || '处理中',
      elapsed: view.elapsed || 0,
      queue: view.queue_position || 0
    }
    this.setData(patch)
  },

  onDone(view) {
    this.poller = null
    const url = api.abs(view.result_url)
    const meta = view.meta || {}
    this.setData({
      busy: false,
      status: 'done',
      stageText: '已完成',
      elapsed: view.elapsed || 0,
      resultUrl: url,
      qualityWarning: meta.quality_warning || '',
      coverageText: this.coverageLabel(meta)
    })
    this.saveHistory(view, url)
    // 对比区是 wx:if 控制的，生成完成才会渲染；此刻才量得到真实尺寸
    wx.nextTick(() => this.measure())
    setTimeout(() => this.measure(), 350)   // 等图片解码、布局稳定后再兜底一次
  },

  /**
   * 测量对比区容器尺寸。图片是 aspectFit，容器宽高与实际图片显示区域不一致，
   * 所以还要结合图片原始比例算出可见范围，避免分割线拖到留白区。
   */
  measure() {
    wx.createSelectorQuery()
      .select('.compare')
      .boundingClientRect((rect) => {
        if (!rect || !rect.width) return
        this.compareRect = rect
        this.computeRange()
      })
      .exec()
  },

  onImgLoad(e) {
    const detail = e.detail || {}
    if (detail.width && detail.height) {
      this.naturalSize = { width: detail.width, height: detail.height }
      this.computeRange()
    }
  },

  // 计算图片在容器内 aspectFit 后的左右边界（百分比）
  computeRange() {
    const rect = this.compareRect
    const nat = this.naturalSize
    if (!rect || !nat) return
    const scale = Math.min(rect.width / nat.width, rect.height / nat.height)
    const drawnW = nat.width * scale
    const left = (rect.width - drawnW) / 2
    this.imgRange = {
      min: Math.max(0, (left / rect.width) * 100),
      max: Math.min(100, ((left + drawnW) / rect.width) * 100)
    }
  },

  onFail(err) {
    this.poller = null
    this.setData({
      busy: false,
      status: 'failed',
      error: err.message || '生成失败'
    })
    if (err.statusCode === 429) {
      this.setData({ error: '服务正忙，请稍后在「衣橱」查看或重新试穿' })
    }
  },

  coverageLabel(meta) {
    const map = { upper: '仅上身', thigh: '到大腿', full: '全身', lower: '下半身' }
    const label = map[meta.coverage] || ''
    if (!label) return ''
    const retried = meta.retried ? ' · 已自动重试一次' : ''
    return label + retried
  },

  saveHistory(view, url) {
    const taskId = view.task_id || this.data.taskId
    if (!taskId) return
    // 同一页面实例只写一次：结果页重载、切后台再回来都会重新拿到 done 状态
    if (this.savedTaskId === taskId) return
    this.savedTaskId = taskId
    try {
      const list = wx.getStorageSync('tryon_history') || []
      const idx = list.findIndex((item) => item.task === taskId)
      const prev = idx >= 0 ? list[idx] : null
      const record = {
        task: taskId,
        url: view.result_url,
        fullUrl: url,
        label: this.data.label || (prev && prev.label) || '',
        garment: this.data.garment || view.garment_type || (prev && prev.garment) || '',
        // 已存在同任务时复用原时间戳，避免每重载一次就变回「刚刚」
        ts: prev ? prev.ts : Date.now()
      }
      const rest = list.filter((item) => item.task !== taskId)
      rest.unshift(record)
      wx.setStorageSync('tryon_history', rest.slice(0, 30))
    } catch (e) {
      console.warn('保存历史失败', e)
    }
  },

  onTouchStart(e) {
    this.touchMoved = false
    if (!this.compareRect) this.measure()
    this.applyTouch(e)
  },

  onTouchMove(e) {
    this.touchMoved = true
    if (!this.compareRect) {
      this.measure()
      return
    }
    this.applyTouch(e)
  },

  // 把手指的 clientX 映射为分割线百分比
  applyTouch(e) {
    const rect = this.compareRect
    if (!rect || !e.touches || !e.touches.length) return
    const x = e.touches[0].clientX - rect.left
    let pct = Math.round((x / rect.width) * 100)
    if (this.imgRange) {
      pct = Math.max(this.imgRange.min, Math.min(this.imgRange.max, pct))
    }
    pct = Math.max(0, Math.min(100, pct))
    if (pct !== this.data.splitPct) {
      this.setData({ splitPct: pct })
    }
  },

  onSave() {
    if (!this.data.resultUrl) return
    wx.showLoading({ title: '保存中' })
    wx.downloadFile({
      url: this.data.resultUrl,
      success: (res) => {
        if (res.statusCode !== 200) {
          wx.hideLoading()
          wx.showToast({ title: '图片下载失败', icon: 'none' })
          return
        }
        wx.saveImageToPhotosAlbum({
          filePath: res.tempFilePath,
          success: () => {
            wx.hideLoading()
            wx.showToast({ title: '已保存到相册', icon: 'success' })
          },
          fail: (err) => {
            wx.hideLoading()
            const denied = (err.errMsg || '').indexOf('auth') >= 0 ||
              (err.errMsg || '').indexOf('deny') >= 0
            if (denied) {
              wx.showModal({
                title: '需要相册权限',
                content: '请在设置中允许保存图片到相册',
                confirmText: '去设置',
                success: (r) => { if (r.confirm) wx.openSetting() }
              })
            } else {
              wx.showToast({ title: '保存失败', icon: 'none' })
            }
          }
        })
      },
      fail: () => {
        wx.hideLoading()
        wx.showToast({ title: '下载失败，检查网络', icon: 'none' })
      }
    })
  },

  onAgain() {
    wx.navigateBack({
      fail: () => wx.switchTab({ url: '/pages/tryon/index' })
    })
  },

  onGood() {
    this.sendFeedback('good', [])
  },

  onBad() {
    wx.showActionSheet({
      itemList: BAD_REASONS,
      success: (res) => {
        this.sendFeedback('bad', [BAD_REASONS[res.tapIndex]])
      }
    })
  },

  sendFeedback(rating, reasons) {
    if (this.data.feedbackDone) return
    api.sendFeedback({
      task_id: this.data.taskId,
      rating: rating,
      reasons: reasons,
      garment_type: this.data.garment
    }).then(() => {
      this.setData({ feedbackDone: true })
      wx.showToast({ title: '感谢反馈', icon: 'none' })
    }).catch(() => {
      wx.showToast({ title: '反馈未提交', icon: 'none' })
    })
  },

  onShareAppMessage() {
    return {
      title: this.data.label ? ('我用「试衣间」试了件' + this.data.label) : '试衣间 · 虚拟试穿',
      path: '/pages/tryon/index',
      imageUrl: this.data.resultUrl
    }
  },

  onPreview() {
    // 拖动分割线时手指会落在图片上，松手会触发 tap，这里拦掉
    if (this.touchMoved) {
      this.touchMoved = false
      return
    }
    if (!this.data.resultUrl) return
    const urls = [this.data.resultUrl]
    if (this.data.modelPath) urls.push(this.data.modelPath)
    wx.previewImage({ current: this.data.resultUrl, urls: urls })
  }
})
