// 接口封装：上传 → 提交任务 → 轮询状态。
// 全部返回 Promise，调用方只管 UI。
const { getBase, abs } = require('./config')

function makeError(message, statusCode) {
  const e = new Error(message)
  e.statusCode = statusCode || 0
  return e
}

function pickDetail(data, fallback) {
  if (!data) return fallback
  if (typeof data === 'string') return data
  if (data.detail) return typeof data.detail === 'string' ? data.detail : fallback
  return fallback
}

function request(url, method, data, timeout) {
  return new Promise((resolve, reject) => {
    wx.request({
      url: getBase() + url,
      method: method || 'GET',
      data: data,
      header: { 'content-type': 'application/json' },
      timeout: timeout || 20000,
      success(res) {
        if (res.statusCode >= 200 && res.statusCode < 300) {
          resolve(res.data)
        } else {
          reject(makeError(pickDetail(res.data, 'HTTP ' + res.statusCode), res.statusCode))
        }
      },
      fail(err) {
        reject(makeError(err.errMsg || '网络请求失败，请检查后端是否已启动'))
      }
    })
  })
}

// 单文件上传：wx.uploadFile 一次只能带一个文件，所以两张图分两次调用
function upload(filePath, kind) {
  return new Promise((resolve, reject) => {
    wx.uploadFile({
      url: getBase() + '/api/v1/upload',
      filePath: filePath,
      name: 'file',
      formData: { kind: kind },
      timeout: 60000,
      success(res) {
        let body = null
        try {
          body = JSON.parse(res.data)
        } catch (e) {
          body = null
        }
        if (res.statusCode >= 200 && res.statusCode < 300 && body) {
          resolve(body)
        } else {
          reject(makeError(pickDetail(body, '上传失败 HTTP ' + res.statusCode), res.statusCode))
        }
      },
      fail(err) {
        reject(makeError(err.errMsg || '上传失败，请检查网络'))
      }
    })
  })
}

function getPresets() {
  return request('/api/v1/presets', 'GET')
}

function health() {
  return request('/health', 'GET', null, 5000)
}

function submitTryon(payload) {
  return request('/api/v1/tryon', 'POST', payload)
}

function getTask(taskId) {
  return request('/api/v1/tasks/' + taskId, 'GET', null, 15000)
}

function sendFeedback(payload) {
  return request('/api/v1/feedback', 'POST', payload)
}

/**
 * 轮询任务状态。
 * 返回 { promise, stop }：页面 onHide/onUnload 时调 stop()，避免定时器叠加。
 */
function pollTask(taskId, onTick, timeoutMs) {
  const limit = timeoutMs || 600000
  const startedAt = Date.now()
  let stopped = false
  let timer = null
  let consecutiveErrors = 0

  const promise = new Promise((resolve, reject) => {
    const finish = (fn, arg) => {
      stopped = true
      if (timer) clearTimeout(timer)
      fn(arg)
    }

    const tick = () => {
      if (stopped) return
      if (Date.now() - startedAt > limit) {
        finish(reject, makeError('生成超时，可稍后到「衣橱」查看'))
        return
      }
      getTask(taskId)
        .then((view) => {
          consecutiveErrors = 0
          if (stopped) return
          if (onTick) onTick(view)
          if (view.status === 'done') {
            finish(resolve, view)
          } else if (view.status === 'failed' || view.status === 'canceled') {
            finish(reject, makeError(view.error || '生成失败', 0))
          } else {
            timer = setTimeout(tick, 2000)
          }
        })
        .catch((err) => {
          consecutiveErrors += 1
          // 偶发网络抖动不判死刑，连续 3 次才放弃
          if (consecutiveErrors >= 3) {
            finish(reject, err)
          } else {
            timer = setTimeout(tick, 3000)
          }
        })
    }
    tick()
  })

  return {
    promise,
    stop() {
      stopped = true
      if (timer) clearTimeout(timer)
    }
  }
}

module.exports = {
  request,
  upload,
  getPresets,
  health,
  submitTryon,
  getTask,
  pollTask,
  sendFeedback,
  abs
}
