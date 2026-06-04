#!/usr/bin/env python3
"""
按 MANIFEST.json 顺序，将 L181 前的聊天 patch 应用到「另一目录」的对应文件。
不读取当前 PiLoT 工作区；只使用本目录下的 .old/.new/.full。

用法:
  python3 apply_to_target.py /path/to/OTHER/PiLoT

要求:
  - OTHER 目录里是「聊天开始前」的基线代码（patch 001 的 .old 必须能在文件里找到）
  - 按 seq 001→036 顺序执行；任一步 old 不匹配则中止并打印序号
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def apply_str_replace(target: Path, old: str, new: str) -> None:
    text = target.read_text(encoding="utf-8")
    if old not in text:
        raise ValueError(f"old_string not found in {target} (len={len(old)})")
    count = text.count(old)
    if count != 1:
        raise ValueError(f"old_string matches {count} times in {target}, expected 1")
    target.write_text(text.replace(old, new, 1), encoding="utf-8")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <TARGET_PIILOT_ROOT>", file=sys.stderr)
        return 2
    root = Path(sys.argv[1]).resolve()
    if not root.is_dir():
        print(f"Not a directory: {root}", file=sys.stderr)
        return 2

    manifest = json.loads((HERE / "MANIFEST.json").read_text(encoding="utf-8"))
    for entry in manifest:
        seq = entry["seq"]
        rel = entry["path"]
        target = root / rel
        tool = entry["tool"]
        print(f"[{seq:03d}] L{entry['line']} {tool} {rel} ...", end=" ", flush=True)
        try:
            if tool == "StrReplace":
                old = (HERE / entry["old_file"]).read_text(encoding="utf-8")
                new = (HERE / entry["new_file"]).read_text(encoding="utf-8")
                if not target.is_file():
                    raise FileNotFoundError(f"missing {target}")
                apply_str_replace(target, old, new)
            elif tool == "Write":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(
                    (HERE / entry["full_file"]).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            else:
                raise ValueError(tool)
        except Exception as e:
            print(f"FAIL\n  {e}")
            return 1
        print("OK")
    print(f"\nAll {len(manifest)} patches applied under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
