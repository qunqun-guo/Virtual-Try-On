"""生成 tabBar 图标（81x81 PNG）。

手绘涂鸦风：墨线描边 + 轻微抖动（模拟手画不直），选中为墨黑、未选中为橄榄色。
需要换风格时改这里重跑：
    OOTDiffusion/venv/Scripts/python.exe weixin/tools/make_icons.py
"""

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "miniprogram" / "assets" / "tabbar"
OUT.mkdir(parents=True, exist_ok=True)

SIZE = 81
SCALE = 5                     # 先画 5 倍再缩小，边缘更平滑
STROKE = 2.6                  # 目标线宽（px）
INK = (44, 44, 44)
OLIVE = (169, 141, 22)


def canvas():
    img = Image.new("RGBA", (SIZE * SCALE, SIZE * SCALE), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def jitter_line(d, pts, color, closed=False, amp=0.55, seed=0):
    """按点序列画线，每个点加一点点随机扰动，得到手画的歪斜感。"""
    rnd = random.Random(seed)
    s = SCALE
    path = [(x * s + rnd.uniform(-amp, amp) * s,
             y * s + rnd.uniform(-amp, amp) * s) for x, y in pts]
    if closed:
        path.append(path[0])
    d.line(path, fill=color, width=int(STROKE * s), joint="curve")


def ellipse_pts(cx, cy, rx, ry, n=40):
    return [(cx + rx * math.cos(2 * math.pi * i / n),
             cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]


def arc_pts(cx, cy, rx, ry, a0, a1, n=24):
    return [(cx + rx * math.cos(a0 + (a1 - a0) * i / n),
             cy + ry * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]


def draw_tshirt(d, color):
    body = [(28, 27), (38, 20), (43, 20), (52, 27), (64, 33), (56, 45),
            (50, 41), (50, 63), (31, 63), (31, 41), (25, 45), (17, 33)]
    jitter_line(d, body, color, closed=True, seed=11)


def draw_closet(d, color):
    box = [(19, 21), (62, 21), (62, 63), (19, 63)]
    jitter_line(d, box, color, closed=True, seed=22)
    jitter_line(d, [(40.5, 23), (40.5, 61)], color, seed=23)
    jitter_line(d, [(36, 42), (45, 42)], color, seed=24)


def draw_me(d, color):
    jitter_line(d, ellipse_pts(40.5, 27, 10.5, 10.5), color, closed=True, seed=33)
    # 肩线要落在头部下方（顶点 y≈44），否则弧线会穿过脸，看起来像一张笑脸
    jitter_line(d, arc_pts(40.5, 64, 22, 20, math.radians(196), math.radians(344)),
                color, amp=0.4, seed=34)


def build():
    for name, fn in (("tryon", draw_tshirt), ("closet", draw_closet), ("me", draw_me)):
        for suffix, color in (("", OLIVE), ("_on", INK)):
            img, d = canvas()
            fn(d, color)
            img.resize((SIZE, SIZE), Image.LANCZOS).save(OUT / f"{name}{suffix}.png")
    print("icons ->", OUT)
    for f in sorted(OUT.glob("*.png")):
        print(" ", f.name, f.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
