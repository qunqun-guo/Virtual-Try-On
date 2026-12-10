const { getBase } = require('./utils/config')

App({
  globalData: {
    lastResult: null,
    presets: null
  },

  onLaunch() {
    console.log('[app] backend =', getBase())
  },

  onError(err) {
    console.error('[app] error', err)
  }
})
