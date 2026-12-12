#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json
from pathlib import Path
import gdown
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "test_data" / "raw"
HF_REPO = "smtrading/VN30F1M_CSV"
HF_REVISION = "5a2e583e8cfc7c8601e90678f56cc0a39fc52d46"
GROUP7_DRIVE_ID = "1BU9X7Ipxa4BjMNG5wRC53XcuspfxHnBf"

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    hf_dir = RAW / "huggingface_dnse"
    group_dir = RAW / "group7_candidate"
    group_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HF_REPO}@{HF_REVISION}", flush=True)
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
                      local_dir=str(hf_dir), allow_patterns=["*.csv.gz", "README.md"])
    group_csv = group_dir / "group7_vn30f1m_ticks.csv"
    if not group_csv.exists() or group_csv.stat().st_size == 0:
        print("Downloading public Group7 Google Drive candidate", flush=True)
        result = gdown.download(id=GROUP7_DRIVE_ID, output=str(group_csv),
                                quiet=False, fuzzy=True)
        if not result:
            raise RuntimeError("Group7 Google Drive download failed")
    files = sorted(p for p in RAW.rglob("*") if p.is_file() and p.name != ".gitkeep")
    manifest = {
        "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
        "group7_source": "https://github.com/algotrade-education/Group7",
        "group7_drive_file_id": GROUP7_DRIVE_ID,
        "credentials_used": False,
        "files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
                   "sha256": sha256(p)} for p in files],
    }
    out = ROOT / "test_data" / "download_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Downloaded {len(files)} files; manifest: {out}", flush=True)

if __name__ == "__main__":
    main()
