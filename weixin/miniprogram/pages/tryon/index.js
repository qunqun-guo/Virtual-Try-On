const api = require('../../utils/api')
const image = require('../../utils/image')

Page({
  data: {
    presets: [],
    garmentKey: 'tshirt',
    garmentLabel: 'T恤',
    modelPath: '',
    clothPath: '',
    modelId: '',
    clothId: '',
    steps: 30,
    scale: 2.0,
    advOpen: false,
    uploading: '',
    submitting: false,
    error: '',
    loadFailed: false
  },

  onLoad() {
    this.loadPresets()
  },

  onShow() {
    // 从结果页返回时重置按钮状态；后端地址可能在「我的」里改过
    if (this.data.submitting) {
      this.setData({ submitting: false })
    }
    if (this.data.loadFailed) {
      this.loadPresets()
    }
  },

  loadPresets() {
    this.setData({ error: '' })
    api.getPresets()
      .then((res) => {
        const presets = res.presets || []
        if (!presets.length) {
          throw new Error('后端未返回服装模板')
        }
        const current = presets.filter((p) => p.key === this.data.garmentKey)[0] || presets[0]
        getApp().globalData.presets = presets
        this.setData({
          presets: presets,
          loadFailed: false,
          garmentKey: current.key,
          garmentLabel: current.label,
          steps: current.n_steps,
          scale: current.image_scale
        })
      })
      .catch((err) => {
        this.setData({ loadFailed: true, error: err.message })
      })
  },

  onRetry() {
    this.loadPresets()
  },

  async onPickModel() {
    if (this.data.uploading) return
    await this.pickAndUpload('model')
  },

  async onPickCloth() {
    if (this.data.uploading) return
    await this.pickAndUpload('cloth')
  },

  async pickAndUpload(kind) {
    const isModel = kind === 'model'
    try {
      const path = await image.pick(isModel ? '人物照片' : '服装图')
      this.setData({ error: '', uploading: kind })
      if (isModel) {
        this.setData({ modelPath: path, modelId: '' })
      } else {
        this.setData({ clothPath: path, clothId: '' })
      }
      const info = await api.upload(path, kind)
      this.setData(isModel
        ? { modelId: info.file_id, uploading: '' }
        : { clothId: info.file_id, uploading: '' })
      wx.showToast({ title: isModel ? '人物图已就绪' : '服装图已就绪', icon: 'none' })
    } catch (err) {
      this.setData({ uploading: '' })
      if (!err.canceled) {
        this.setData({ error: err.message })
      }
    }
  },

  onSelectType(e) {
    const key = e.currentTarget.dataset.key
    const preset = this.data.presets.filter((p) => p.key === key)[0]
    if (!preset) return
    this.setData({
      garmentKey: key,
      garmentLabel: preset.label,
      steps: preset.n_steps,
      scale: preset.image_scale
    })
  },

  onToggleAdv() {
    this.setData({ advOpen: !this.data.advOpen })
  },

  onStepsChange(e) {
    this.setData({ steps: e.detail.value })
  },

  onScaleChange(e) {
    this.setData({ scale: e.detail.value })
  },

  async onGenerate() {
    if (this.data.submitting) return
    if (!this.data.modelId) {
      wx.showToast({ title: '请先上传人物照片', icon: 'none' })
      return
    }
    if (!this.data.clothId) {
      wx.showToast({ title: '请先上传服装图', icon: 'none' })
      return
    }

    this.setData({ submitting: true, error: '' })
    try {
      const res = await api.submitTryon({
        model_file_id: this.data.modelId,
        cloth_file_id: this.data.clothId,
        garment_type: this.data.garmentKey,
        n_steps: this.data.steps,
        image_scale: this.data.scale,
        seed: -1
      })
      const url = '/pages/result/index?task=' + res.task_id +
        '&model=' + encodeURIComponent(this.data.modelPath) +
        '&label=' + encodeURIComponent(this.data.garmentLabel) +
        '&garment=' + this.data.garmentKey
      wx.navigateTo({ url: url })
    } catch (err) {
      const msg = err.statusCode === 429
        ? '当前排队较多，请稍等再试'
        : err.message
      this.setData({ error: msg })
      wx.showToast({ title: msg, icon: 'none' })
    } finally {
      this.setData({ submitting: false })
    }
  }
})
