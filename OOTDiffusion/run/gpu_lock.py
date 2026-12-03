# -*- coding: utf-8 -*-
"""跨进程 GPU 推理互斥锁（Windows 命名内核互斥体）。

背景：Gradio 服务（7860）与浏览器插件后端 api_server（8000）是两个独立进程，
共享同一张 GPU。若两边同时触发推理，会各自加载约 3GB 的 OOTD 模型，8GB 显存
直接 OOM。线程内的 threading.Lock 管不到另一个进程，因此需要系统级命名互斥体，
让「任意时刻只有一个进程占用 GPU 做推理」。

用法：
    from gpu_lock import acquire_gpu_lock, release_gpu_lock
    h = acquire_gpu_lock(timeout=60.0)
    if h is None: ...  # 超时，GPU 被其他进程占用
    try:
        ... 使用 GPU 推理 ...
    finally:
        release_gpu_lock(h)

实现说明：
  - Windows 下用 CreateMutexW + WaitForSingleObject；命名不带 Global\\ 前缀
    （同用户会话即可，避免 SeCreateGlobalPrivilege 权限问题）。
  - 上一个持有者若崩溃未释放，互斥体变为 abandoned，下一个 WaitForSingleObject
    会返回 WAIT_ABANDONED 并仍授予所有权——这里视为成功获取，不会永久死锁。
  - 非 Windows 平台退化为无操作（acquire 立即返回一个哨兵），保证模块可导入。
"""

import os

_MUTEX_NAME = "OOTDiffusion_GPU_Inference_Lock"
_WAIT_OBJECT_0 = 0x00000000
_WAIT_ABANDONED = 0x00000080
_WAIT_TIMEOUT = 0x00000102
_INFINITE = 0xFFFFFFFF

# 哨兵：非 Windows 或创建失败时返回，release 时无操作
_NULL_LOCK = object()

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    _k32.CreateMutexW.restype = wintypes.HANDLE
    _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.ReleaseMutex.argtypes = [wintypes.HANDLE]
    _k32.ReleaseMutex.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL

    def acquire_gpu_lock(timeout=60.0):
        """获取跨进程 GPU 锁；成功返回句柄，超时返回 None。"""
        h = _k32.CreateMutexW(None, False, _MUTEX_NAME)
        if not h:
            return _NULL_LOCK
        ms = _INFINITE if timeout is None else max(0, int(timeout * 1000))
        res = _k32.WaitForSingleObject(h, ms)
        if res in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
            return h
        _k32.CloseHandle(h)
        return None

    def release_gpu_lock(handle):
        if handle and handle is not _NULL_LOCK:
            try:
                _k32.ReleaseMutex(handle)
            finally:
                _k32.CloseHandle(handle)
else:
    def acquire_gpu_lock(timeout=60.0):  # noqa: D401
        return _NULL_LOCK

    def release_gpu_lock(handle):
        pass
