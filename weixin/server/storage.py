"""上传图与结果图的本地存储、目录管理、TTL 清理。

只负责文件，不关心推理。目录结构：

    weixin/server/data/static/uploads/{file_id}.jpg
    weixin/server/data/static/results/{task_id}.png
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path

from PIL import Image

SERVER_DIR = Path(__file__).resolve().parent
DATA_DIR = SERVER_DIR / "data"
STATIC_DIR = DATA_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
RESULT_DIR = STATIC_DIR / "results"

for _d in (UPLOAD_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MAX_SIDE = 2048          # 长边上限：超过则等比缩小，避免手机上原图直传拖慢推理
JPEG_QUALITY = 95
RETENTION_SECONDS = 24 * 3600


# 上传/任务 ID 统一为 16 位十六进制。必须严格校验：file_id 来自客户端，
# 直接拼路径会让 `..\..\某文件` 逃出上传目录，读取进程有权限访问的任意 .jpg。
_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def new_id() -> str:
    return uuid.uuid4().hex[:16]


def _safe_path(folder: Path, item_id: str, suffix: str) -> Path:
    if not isinstance(item_id, str) or not _ID_RE.fullmatch(item_id):
        raise ValueError("非法的文件 ID")
    return folder / f"{item_id}{suffix}"


def _shrink(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    """只缩小不放大：手机原图动辄 4000px，缩到 2048 对 768x1024 的推理输入无损。"""
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    ratio = max_side / float(max(w, h))
    return img.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS)


def save_upload(img: Image.Image) -> dict:
    """已校验的 PIL 图 → 归一化 JPEG，返回 file_id / 尺寸 / 相对 URL。"""
    img = _shrink(img.convert("RGB"))
    file_id = new_id()
    img.save(UPLOAD_DIR / f"{file_id}.jpg", "JPEG", quality=JPEG_QUALITY)
    return {
        "file_id": file_id,
        "width": img.width,
        "height": img.height,
        "url": f"/static/uploads/{file_id}.jpg",
    }


def upload_path(file_id: str) -> Path:
    return _safe_path(UPLOAD_DIR, file_id, ".jpg")


def upload_exists(file_id: str) -> bool:
    try:
        return upload_path(file_id).is_file()
    except ValueError:
        return False


def save_result(task_id: str, img: Image.Image) -> str:
    path = _safe_path(RESULT_DIR, task_id, ".png")
    img.save(path, "PNG")
    return f"/static/results/{task_id}.png"


def load_upload(file_id: str) -> Image.Image:
    try:
        path = upload_path(file_id)
    except ValueError as e:
        raise ValueError("非法的 file_id，请重新上传") from e
    return Image.open(path).convert("RGB")


def stats() -> dict:
    return {
        "uploads": len(list(UPLOAD_DIR.glob("*.jpg"))),
        "results": len(list(RESULT_DIR.glob("*.png"))),
    }


def cleanup(retention: int = RETENTION_SECONDS) -> int:
    """删除超过保留期的临时文件，返回删除数量。"""
    now = time.time()
    removed = 0
    for folder, pattern in ((UPLOAD_DIR, "*.jpg"), (RESULT_DIR, "*.png")):
        for f in folder.glob(pattern):
            try:
                if now - f.stat().st_mtime > retention:
                    f.unlink()
                    removed += 1
            except OSError:
                pass
    return removed


def start_cleaner(interval: int = 3600) -> None:
    def _loop():
        while True:
            time.sleep(interval)
            try:
                n = cleanup()
                if n:
                    print(f"[storage] 清理过期文件 {n} 个")
            except Exception as e:                       # noqa: BLE001
                print(f"[storage] 清理失败: {e}")

    threading.Thread(target=_loop, daemon=True, name="ttl-cleaner").start()
