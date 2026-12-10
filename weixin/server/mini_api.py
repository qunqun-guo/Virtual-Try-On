"""微信小程序适配层（FastAPI，默认 :8100）。

设计要点
--------
1. **只做适配，不做推理**：`import api_server as core` 后直接调 `core.run_tryon()`，
   预处理 / 模态选择 / 质量门控 / 后处理全部复用插件那一份实现，两端效果不会分叉。
2. **异步任务化**：`POST /api/v1/tryon` 立即返回 task_id，前端轮询，
   规避小程序约 60s 的请求超时（本机单次推理 30-60s，首次加载模型约 170s）。
3. **返回 URL 而非 base64**：小程序 setData 单次上限 1MB，3MB 的 base64 会直接卡死。

启动
----
    OOTDiffusion/venv/Scripts/python.exe weixin/server/mini_api.py
或双击 weixin/启动小程序后端.bat
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

SERVER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SERVER_DIR.parents[1]

for _p in (PROJECT_ROOT / "Browser extension",
           PROJECT_ROOT / "OOTDiffusion",
           PROJECT_ROOT / "OOTDiffusion" / "run"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import uvicorn                                              # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware          # noqa: E402
from fastapi.staticfiles import StaticFiles                 # noqa: E402
from pydantic import BaseModel                              # noqa: E402

import api_server as core                                   # noqa: E402
import storage                                              # noqa: E402
from jobs import JobStore, QueueFull                        # noqa: E402
from preprocess_garment import GARMENT_PRESETS, get_garment_preset  # noqa: E402

FEEDBACK_FILE = storage.DATA_DIR / "feedback.jsonl"


# ---------------------------------------------------------------------------
# 任务执行（在单 worker 线程里跑，不阻塞事件循环）
# ---------------------------------------------------------------------------
def _run_job(job: dict) -> None:
    task_id = job["task_id"]
    try:
        model_img = storage.load_upload(job["model_file_id"])
        garm_img = storage.load_upload(job["cloth_file_id"])
    except Exception as e:                                   # noqa: BLE001
        store.update(task_id, status="failed", stage="failed", finished=time.time(),
                     error=f"读取上传图片失败：{e}", error_code="bad_image")
        return

    preset = get_garment_preset(job["garment_type"])
    if preset is None:
        store.update(task_id, status="failed", stage="failed", finished=time.time(),
                     error=f"未知的服装类型：{job['garment_type']}", error_code="bad_param")
        return

    store.update(task_id, stage="inference")
    try:
        result, meta = core.run_tryon(
            model_img,
            garm_img,
            category=preset["category"],
            model_type=preset["model_type"],
            n_steps=job["n_steps"],
            image_scale=job["image_scale"],
            seed=job["seed"],
            auto_preprocess=True,
            candidate_count=job["candidate_count"],
            hem_ratio=preset["hem_ratio"],
            coverage=preset.get("coverage", core.COVERAGE_UPPER),
            garment_type=job["garment_type"],
        )
        url = storage.save_result(task_id, result)
        store.update(task_id, status="done", stage="finished", finished=time.time(),
                     result_url=url, meta=meta)
    except core.GPUBusyError as e:
        store.update(task_id, status="failed", stage="failed", finished=time.time(),
                     error=str(e), error_code="busy")
    except ValueError as e:
        # run_tryon 用 ValueError 表达"输入不满足要求"（如长外套看不到膝盖）
        store.update(task_id, status="failed", stage="failed", finished=time.time(),
                     error=str(e), error_code="bad_image")
    except Exception as e:                                   # noqa: BLE001
        traceback.print_exc()
        store.update(task_id, status="failed", stage="failed", finished=time.time(),
                     error=f"推理失败：{e}", error_code="internal")


store = JobStore(_run_job)

# 默认只监听本机：小程序真机预览需要局域网访问时，显式设置 MINI_API_HOST=0.0.0.0。
# 该服务没有登录与配额，暴露到局域网前请确认网络环境可信。
HOST = (os.environ.get("MINI_API_HOST", "127.0.0.1").strip() or "127.0.0.1")
_origins_env = os.environ.get(
    "MINI_API_CORS_ORIGINS", "http://127.0.0.1:8100,http://localhost:8100")
CORS_ORIGINS = [o.strip() for o in _origins_env.split(",") if o.strip()]

app = FastAPI(title="OOTDiffusion Mini Program API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,   # 小程序请求不带 Origin；这里只服务本地调试页面
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(storage.STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# 请求模型
# ---------------------------------------------------------------------------
class TryonRequest(BaseModel):
    model_file_id: str
    cloth_file_id: str
    garment_type: str
    n_steps: Optional[int] = None
    image_scale: Optional[float] = None
    seed: int = -1
    candidate_count: Optional[int] = None


class FeedbackRequest(BaseModel):
    task_id: str
    rating: str                      # good / bad
    reasons: Optional[list[str]] = None
    note: Optional[str] = None
    garment_type: Optional[str] = None


# ---------------------------------------------------------------------------
# 接口
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "name": "OOTDiffusion Mini Program API",
        "status": "running",
        "endpoints": ["/api/v1/presets", "/api/v1/upload", "/api/v1/tryon",
                      "/api/v1/tasks/{task_id}", "/health"],
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """前端用于测试连通性；stats 里能看到排队情况，便于排查"卡住"。"""
    return {
        "status": "ok",
        "model_loaded": core._model_loaded,
        "busy": store.stats()["busy"],
        "queue": store.stats()["queued"],
        "files": storage.stats(),
    }


@app.get("/api/v1/presets")
def presets():
    """7 类服装模板：前端只渲染，不硬编码参数（插件里 TYPE_DEFAULTS 曾与后端不一致）。"""
    items = []
    for key, p in GARMENT_PRESETS.items():
        items.append({
            "key": key,
            "label": p["label"],
            "category": p["category"],
            "model_type": p["model_type"],
            "coverage": p.get("coverage", core.COVERAGE_UPPER),
            "n_steps": p["n_steps"],
            "image_scale": p["image_scale"],
            "candidate_count": p["candidate_count"],
        })
    return {"presets": items,
            "limits": {
                "n_steps": [core.N_STEPS_MIN, core.N_STEPS_MAX],
                "image_scale": [core.IMAGE_SCALE_MIN, core.IMAGE_SCALE_MAX],
                "candidate_count": [core.CANDIDATE_MIN, core.CANDIDATE_MAX],
            }}


@app.post("/api/v1/upload")
async def upload(file: UploadFile = File(...), kind: str = Form("cloth")):
    """单文件上传（wx.uploadFile 一次只能带一个文件，所以两张图要分两次）。"""
    name = "模特图" if kind == "model" else "服装图"
    data = await file.read()
    if not data:
        raise HTTPException(400, f"{name}为空文件")
    if len(data) > core.MAX_UPLOAD_BYTES:
        raise HTTPException(400, f"{name}过大（>20MB），请压缩后重试")

    # 与插件共用同一套“先看尺寸、再解码”的保护，避免小体积大分辨率图撑爆内存
    img = core._decode_image_bytes(data, name)
    core._validate_decoded_image(img, name)      # 尺寸下限 + 空白图检测

    info = storage.save_upload(img)
    info["kind"] = kind
    return info


@app.post("/api/v1/tryon")
def submit(req: TryonRequest):
    preset = get_garment_preset(req.garment_type)
    if preset is None:
        raise HTTPException(400, f"未知的 garment_type：{req.garment_type}")

    for fid, label in ((req.model_file_id, "模特图"), (req.cloth_file_id, "服装图")):
        if not storage.upload_exists(fid):
            raise HTTPException(400, f"{label}已过期，请重新选择")

    n_steps = req.n_steps if req.n_steps is not None else preset["n_steps"]
    image_scale = req.image_scale if req.image_scale is not None else preset["image_scale"]
    candidate_count = (req.candidate_count if req.candidate_count is not None
                       else preset["candidate_count"])

    if not (core.N_STEPS_MIN <= n_steps <= core.N_STEPS_MAX):
        raise HTTPException(400, f"n_steps 需在 {core.N_STEPS_MIN}-{core.N_STEPS_MAX}")
    if not (core.IMAGE_SCALE_MIN <= image_scale <= core.IMAGE_SCALE_MAX):
        raise HTTPException(400, f"image_scale 需在 {core.IMAGE_SCALE_MIN}-{core.IMAGE_SCALE_MAX}")
    if not (core.CANDIDATE_MIN <= candidate_count <= core.CANDIDATE_MAX):
        raise HTTPException(400, f"candidate_count 需在 {core.CANDIDATE_MIN}-{core.CANDIDATE_MAX}")
    if req.seed < core.SEED_MIN:
        raise HTTPException(400, "seed 不能小于 -1")

    payload = {
        "model_file_id": req.model_file_id,
        "cloth_file_id": req.cloth_file_id,
        "garment_type": req.garment_type,
        "n_steps": int(n_steps),
        "image_scale": float(image_scale),
        "candidate_count": int(candidate_count),
        "seed": int(req.seed),
    }
    try:
        job = store.submit(payload)
    except QueueFull as e:
        raise HTTPException(429, str(e))

    # 粗略耗时估计：单候选约 50s，模型未加载时再加 2 分钟，仅供前端展示"预计"
    eta = 50 * int(candidate_count)
    if not core._model_loaded.get(preset["model_type"], False):
        eta += 120
    return {"task_id": job["task_id"],
            "queue_position": job["queue_position"],
            "eta": eta,
            "garment_type": req.garment_type,
            "preset": {"label": preset["label"],
                       "n_steps": int(n_steps),
                       "image_scale": float(image_scale),
                       "candidate_count": int(candidate_count)}}


@app.get("/api/v1/tasks/{task_id}")
def task(task_id: str):
    view = store.view(task_id)
    if view is None:
        raise HTTPException(404, "任务不存在或已过期")
    return view


@app.delete("/api/v1/tasks/{task_id}")
def cancel(task_id: str):
    result = store.cancel(task_id)
    if not result.get("ok") and result.get("reason") == "not_found":
        raise HTTPException(404, "任务不存在")
    return result


@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest):
    """把好评/差评落盘，作为论文 badcase 分析与用户实验的原始数据。"""
    record = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    record["ts"] = time.time()
    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    task_view = store.view(req.task_id) or {}
    record["meta"] = task_view.get("meta")
    record["garment_type"] = record.get("garment_type") or task_view.get("garment_type")
    with FEEDBACK_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"ok": True}


@app.on_event("startup")
def _on_startup():
    storage.start_cleaner()
    print(f"[mini_api] 小程序适配层已启动：http://{HOST}:8100")
    print(f"[mini_api] 静态目录：{storage.STATIC_DIR}")
    if HOST in ("0.0.0.0", "::"):
        print("[mini_api] 警告：当前监听所有网卡，局域网内可无鉴权访问；"
              "仅建议在可信 WiFi 下用于真机预览。")
    print("[mini_api] 首次推理会加载模型（约 2-4 分钟），之后单次约 30-60s")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=8100)
