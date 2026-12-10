// 选图与压缩。
// 手机原图常见 4000x3000，直传既慢又没必要——推理输入是 768x1024，
// 长边压到 2048 对结果几乎无损，但上传体积能降一个数量级。

const MAX_SIDE = 2048
const MIN_SIDE = 200
const QUALITY = 80

function chooseImage(sourceType) {
  return new Promise((resolve, reject) => {
    wx.chooseMedia({
      count: 1,
      mediaType: ['image'],
      sourceType: sourceType || ['album', 'camera'],
      sizeType: ['compressed'],
      success(res) {
        const file = res.tempFiles && res.tempFiles[0]
        if (!file) {
          reject(new Error('未选择图片'))
          return
        }
        resolve(file.tempFilePath)
      },
      fail(err) {
        const msg = (err && err.errMsg) || ''
        const e = new Error(msg.indexOf('cancel') >= 0 ? '已取消' : '选择图片失败')
        e.canceled = msg.indexOf('cancel') >= 0
        reject(e)
      }
    })
  })
}

function getImageInfo(src) {
  return new Promise((resolve, reject) => {
    wx.getImageInfo({
      src: src,
      success: resolve,
      fail: () => reject(new Error('无法读取图片信息'))
    })
  })
}

function compress(src) {
  return new Promise((resolve) => {
    wx.compressImage({
      src: src,
      quality: QUALITY,
      success: (r) => resolve(r.tempFilePath),
      fail: () => resolve(src)          // 压缩失败就用原图，不阻断流程
    })
  })
}

/** 选图 → 校验尺寸 → 按需压缩，返回可直接上传的路径 */
async function pick(kindLabel) {
  const raw = await chooseImage()
  const info = await getImageInfo(raw)
  const longSide = Math.max(info.width, info.height)
  const shortSide = Math.min(info.width, info.height)

  if (shortSide < MIN_SIDE) {
    throw new Error(kindLabel + '分辨率过低（' + info.width + '×' + info.height + '），请重新拍摄')
  }
  if (longSide <= MAX_SIDE) {
    return raw
  }
  return compress(raw)
}

module.exports = { chooseImage, getImageInfo, compress, pick, MAX_SIDE }
