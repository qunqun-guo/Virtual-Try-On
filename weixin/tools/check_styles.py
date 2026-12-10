"""小程序样式静态检查。

三件事：
1. WXML 标签闭合与插值括号是否平衡；
2. WXML 里用到的 class 是否都有样式定义（含 app.wxss 全局类）；
3. 页面 wxss 里 var(--x) 引用的变量是否都在 app.wxss 定义。

跑法：
    OOTDiffusion/venv/Scripts/python.exe weixin/tools/check_styles.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "miniprogram"
SELF_CLOSING = {"image", "input", "slider", "icon", "progress"}


def check_wxml(path: Path) -> list:
    src = path.read_text(encoding="utf-8")
    stack, errors = [], []
    for m in re.finditer(r"<(/?)([a-zA-Z-]+)([^>]*?)(/?)>", src):
        closing, tag, _attrs, selfclose = m.groups()
        if closing:
            if not stack or stack[-1] != tag:
                errors.append(f"闭合不匹配 </{tag}>")
            else:
                stack.pop()
        elif selfclose or tag in SELF_CLOSING:
            continue
        else:
            stack.append(tag)
    if stack:
        errors.append(f"未闭合: {stack}")
    if src.count("{{") != src.count("}}"):
        errors.append("插值括号不平衡")
    return errors


def classes_in(src: str) -> set:
    used = set()
    for attr in re.findall(r'class="([^"]*)"', src):
        for token in re.split(r"\{\{[^}]*\}\}", attr):
            used |= {c for c in token.split() if c}
    # 只取三元表达式的两个分支（形如 {{cond ? 'a' : 'b'}}），
    # 否则 {{x === 'model'}} 里的字符串会被误当成类名
    for expr in re.findall(r"\{\{([^}]*\?[^}]*)\}\}", src):
        used |= set(re.findall(r"\?\s*'([a-zA-Z][\w-]*)'", expr))
        used |= set(re.findall(r":\s*'([a-zA-Z][\w-]*)'", expr))
    return used


def main() -> int:
    app_css = (ROOT / "app.wxss").read_text(encoding="utf-8")
    app_classes = set(re.findall(r"\.([a-zA-Z][\w-]*)", app_css))
    app_vars = set(re.findall(r"(--[a-z-]+)\s*:", app_css))

    failed = 0
    for wxml in sorted((ROOT / "pages").rglob("*.wxml")):
        errors = check_wxml(wxml)
        wxss = wxml.with_suffix(".wxss")
        css = wxss.read_text(encoding="utf-8") if wxss.exists() else ""
        defined = set(re.findall(r"\.([a-zA-Z][\w-]*)", css)) | app_classes
        missing = sorted(classes_in(wxml.read_text(encoding="utf-8")) - defined)

        missing_vars = sorted(set(re.findall(r"var\((--[a-z-]+)\)", css)) - app_vars)

        name = str(wxml.relative_to(ROOT / "pages"))
        if errors or missing or missing_vars:
            failed += 1
            print(f"FAIL {name}")
            for e in errors:
                print("   ", e)
            if missing:
                print("    未定义样式类:", missing)
            if missing_vars:
                print("    未定义 CSS 变量:", missing_vars)
        else:
            print(f"OK   {name}")

    print("\n通过" if not failed else f"\n{failed} 个文件有问题")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
