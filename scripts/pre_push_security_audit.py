"""Pre-push security, confidentiality, and size audit for the public GitHub repository."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"(^|/)data(/|$)", re.I),
    re.compile(r"submission\.jsonl", re.I),
    re.compile(r"submission\.zip", re.I),
    re.compile(r"01_segment_questions", re.I),
    re.compile(r"02_region_questions", re.I),
    re.compile(r"01_retrieval_questions", re.I),
    re.compile(r"02_tracks\.csv", re.I),
    re.compile(r"\.rar$", re.I),
    re.compile(r"赛题任务详情", re.I),
    re.compile(r"stage[12]", re.I),
]

FORBIDDEN_CONTENT_PATTERNS = [
    ("Kaggle token", re.compile(r"KGAT_[A-Za-z0-9]{16,}")),
    ("ModelScope token", re.compile(r"\bms-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)),
    ("OpenAI/API secret", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("GitHub PAT", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Personal Windows path (C:\\Users)", re.compile(r"C:\\Users\\|C:/Users/", re.I)),
    ("Local workspace path (D:\\aii)", re.compile(r"D:\\aii|D:/aii", re.I)),
    ("Private team slug", re.compile("101\u7ec4", re.I)),
    ("Real competition sample/track ID", re.compile(r"\b(?:(?:seg|reg|retrieval)_00\d{4}|traj_0\d{5})\b")),
]

TEXT_EXTS = {".py", ".md", ".txt", ".sh", ".json", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".gitignore", ".example", ""}
MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB


def main() -> None:
    issues: list[str] = []
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/") or "/__pycache__/" in rel or rel.startswith("__pycache__/") or rel.startswith(".pytest_cache/"):
            continue
        if rel.startswith("demo_synthetic/input/") or rel.startswith("demo_synthetic/output/"):
            continue
        files.append((p, rel))

    print(f"[AUDIT] Scanning {len(files)} repository files under {ROOT.name}/ ...")
    for p, rel in files:
        sz = p.stat().st_size
        if sz > MAX_FILE_BYTES:
            issues.append(f"FILE_TOO_LARGE ({sz / 1048576:.2f} MiB > 50 MiB): {rel}")
        for pat in FORBIDDEN_PATH_PATTERNS:
            if pat.search(rel):
                issues.append(f"FORBIDDEN_PATH ({pat.pattern}): {rel}")
        if p.suffix.lower() in TEXT_EXTS and p.name != "pre_push_security_audit.py":
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for label, pat in FORBIDDEN_CONTENT_PATTERNS:
                m = pat.search(text)
                if m:
                    issues.append(f"FORBIDDEN_CONTENT [{label}] in {rel}: {m.group(0)!r}")

    if issues:
        print(f"[FAIL] Found {len(issues)} audit issues:")
        for it in issues:
            print("  -", it)
        sys.exit(1)

    print(f"[PASS] Zero forbidden paths, zero secrets/personal paths, all {len(files)} files <= 50 MiB.")


if __name__ == "__main__":
    main()
