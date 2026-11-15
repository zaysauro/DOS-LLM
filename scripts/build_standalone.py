"""Build a self-contained DOS-LLM executable with PyInstaller."""
from __future__ import annotations

import PyInstaller.__main__

PyInstaller.__main__.run([
    "src/dosllm/cli.py",
    "--name", "dosllm",
    "--onefile",
    "--clean",
    "--noconfirm",
    "--collect-all", "torch",
    "--hidden-import", "dosllm.model",
    "--hidden-import", "dosllm.train",
    "--hidden-import", "dosllm.generate",
    "--hidden-import", "dosllm.export",
])
