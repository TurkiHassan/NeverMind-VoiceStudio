#!/usr/bin/env python3
"""Upload/download/extract files between local machine (Windows/macOS/Linux) and Hosted Colab.

Reads the Colab proxy token from environment variable `COLAB_PROXY_TOKEN` so
secrets are never placed on command-line arguments or printed to logs.

Usage (macOS/Linux):
  COLAB_PROXY_TOKEN=... python3 scripts/colab_transfer.py upload --url <runtime_url> --local <src> --remote content/voicestudio/plan.json
  COLAB_PROXY_TOKEN=... python3 scripts/colab_transfer.py download --url <runtime_url> --remote content/voicestudio/out/report.json --local ./report.json

Usage (Windows PowerShell):
  $env:COLAB_PROXY_TOKEN="..."
  python scripts/colab_transfer.py upload --url <runtime_url> --local <src> --remote content/voicestudio/plan.json

Extract downloaded takes.tar.gz cross-platform:
  python scripts/colab_transfer.py extract --archive projects/<slug>/takes.tar.gz --out projects/<slug>
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def get_token() -> str:
    token = os.environ.get("COLAB_PROXY_TOKEN", "").strip()
    if not token:
        raise SystemExit("Missing COLAB_PROXY_TOKEN environment variable.")
    return token


def make_headers(token: str, content_type: str | None = None) -> dict[str, str]:
    headers = {
        "X-Colab-Runtime-Proxy-Token": token,
        "X-Colab-Client-Agent": "vscode",
    }
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def ensure_remote_dirs(base_url: str, remote_path: str, token: str) -> None:
    parts = [p for p in remote_path.strip("/").split("/")[:-1] if p]
    acc = []
    for part in parts:
        acc.append(part)
        dir_path = "/".join(acc)
        url = f"{base_url.rstrip('/')}/api/contents/{urllib.parse.quote(dir_path)}"
        body = json.dumps({"type": "directory"}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=make_headers(token, "application/json"), method="PUT")
        try:
            with urllib.request.urlopen(req, timeout=30):
                pass
        except urllib.error.HTTPError as exc:
            # 409 / 400 when directory already exists is fine
            if exc.code not in (400, 409):
                raise


def upload_file(base_url: str, local_path: Path, remote_path: str, token: str) -> None:
    remote_clean = remote_path.lstrip("/")
    ensure_remote_dirs(base_url, remote_clean, token)
    raw = local_path.read_bytes()
    payload = {
        "type": "file",
        "format": "base64",
        "content": base64.b64encode(raw).decode("ascii"),
    }
    url = f"{base_url.rstrip('/')}/api/contents/{urllib.parse.quote(remote_clean)}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=make_headers(token, "application/json"),
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status not in (200, 201):
            raise RuntimeError(f"Upload failed with HTTP {resp.status}")
    print(f"Uploaded {local_path.name} ({len(raw):,} bytes) -> /{remote_clean}")


def download_file(base_url: str, remote_path: str, local_path: Path, token: str) -> None:
    remote_clean = remote_path.lstrip("/")
    url = f"{base_url.rstrip('/')}/files/{urllib.parse.quote(remote_clean)}"
    req = urllib.request.Request(url, headers=make_headers(token), method="GET")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    local_path.write_bytes(data)
    print(f"Downloaded /{remote_clean} ({len(data):,} bytes) -> {local_path}")


def extract_archive(archive_path: Path, out_dir: Path) -> None:
    out_resolved = out_dir.resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            target = (out_resolved / member.name).resolve()
            if not str(target).startswith(str(out_resolved)):
                raise RuntimeError(f"Unsafe archive entry blocked: {member.name}")
        tar.extractall(out_resolved)
    print(f"Extracted {archive_path.name} -> {out_resolved}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = argparse.ArgumentParser(description="Transfer/extract files for Hosted Colab runtime")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("upload", help="Upload a local file to Colab")
    p_up.add_argument("--url", required=True, help="Colab runtime connectionInfo.url")
    p_up.add_argument("--local", required=True, help="Local source file path")
    p_up.add_argument("--remote", required=True, help="Remote path relative to root (e.g. content/voicestudio/plan.json)")

    p_dn = sub.add_parser("download", help="Download a remote file from Colab")
    p_dn.add_argument("--url", required=True, help="Colab runtime connectionInfo.url")
    p_dn.add_argument("--remote", required=True, help="Remote path relative to root (e.g. content/voicestudio/out/report.json)")
    p_dn.add_argument("--local", required=True, help="Local destination file path")

    p_ex = sub.add_parser("extract", help="Safely extract takes.tar.gz on Windows/macOS/Linux")
    p_ex.add_argument("--archive", required=True, help="Path to takes.tar.gz")
    p_ex.add_argument("--out", required=True, help="Destination project directory")

    args = parser.parse_args()

    if args.cmd == "extract":
        extract_archive(Path(args.archive), Path(args.out))
        return

    token = get_token()
    if args.cmd == "upload":
        upload_file(args.url, Path(args.local), args.remote, token)
    else:
        download_file(args.url, args.remote, Path(args.local), token)


if __name__ == "__main__":
    main()
