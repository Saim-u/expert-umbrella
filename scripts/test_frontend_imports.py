"""Syntax validation test for frontend/app.py."""

from __future__ import annotations

import ast
import pathlib
import sys

def test_syntax():
    path = pathlib.Path("frontend/app.py")
    if not path.exists():
        print(f"Error: {path} not found.")
        sys.exit(1)

    try:
        src = path.read_text(encoding="utf-8")
        ast.parse(src)
        print("[PASS] frontend/app.py syntax OK")
        sys.exit(0)
    except SyntaxError as e:
        print(f"[FAIL] Syntax error in frontend/app.py: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_syntax()
