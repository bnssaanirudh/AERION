"""Automated release-integrity gate for AERION release candidates.

Verifies:
  - RELEASE_MANIFEST_v1.0.0-rc2.json parses cleanly
  - default_model_id matches registry.DEFAULT_MODEL_ID (v0.6_baseline unless approved)
  - All 8 model checkpoint SHA-256 hashes match both registry and manifest
  - All 11 firmware source SHA-256 hashes match manifest (LF-normalized)
  - All 15 committed evidence file SHA-256 hashes match manifest (LF-normalized)
  - Golden ASV9 vector SHA-256 matches manifest
  - Zero hardcoded secrets via security_v09.scan_for_secrets
  - Zero broken local Markdown links via scripts/check_links.py
"""
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from aerion.registry import DEFAULT_MODEL_ID, MODEL_REGISTRY  # noqa: E402
from aerion.security_v09 import scan_for_secrets  # noqa: E402
from scripts.check_links import check_links  # noqa: E402


def _sha_raw(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_manifest(manifest_path: str | Path = "RELEASE_MANIFEST_v1.0.0-rc2.json") -> dict:
    mp = REPO_ROOT / manifest_path
    m = json.loads(mp.read_text(encoding="utf-8"))
    errors = []

    if m.get("default_model_id") != DEFAULT_MODEL_ID:
        errors.append(f"default_model_id drift: manifest={m.get('default_model_id')} registry={DEFAULT_MODEL_ID}")

    # 1. Models
    for mid, spec in MODEL_REGISTRY.items():
        p = REPO_ROOT / spec.checkpoint_path
        if not p.exists():
            errors.append(f"missing checkpoint: {spec.checkpoint_path}")
            continue
        act = _sha_raw(p)
        if act != spec.expected_sha256:
            errors.append(f"registry hash mismatch: {mid}")
        if mid not in m.get("models", {}) or m["models"][mid].get("sha256") != act:
            errors.append(f"manifest hash mismatch: {mid}")

    # 2. Firmware sources
    fw = m.get("firmware_sha256", {})
    if len(fw) < 10:
        errors.append(f"unexpectedly few firmware hashes: {len(fw)}")
    for rel, exp in fw.items():
        p = REPO_ROOT / rel
        if not p.exists() or _sha_lf(p) != exp:
            errors.append(f"firmware hash mismatch: {rel}")

    # 3. Evidence files
    ev = m.get("evidence_sha256", {})
    if len(ev) < 15:
        errors.append(f"manifest missing evidence_sha256 entries: {len(ev)}")
    for rel, exp in ev.items():
        p = REPO_ROOT / rel
        if not p.exists() or _sha_lf(p) != exp:
            errors.append(f"evidence hash mismatch: {rel}")

    # 4. Golden vectors
    gv = REPO_ROOT / "tests/golden_asv9_vectors.json"
    if not gv.exists() or _sha_lf(gv) != m.get("golden_vectors_sha256"):
        errors.append("golden_asv9_vectors.json hash mismatch")

    # 5. Secrets & Markdown links
    sec_hits = scan_for_secrets(REPO_ROOT)
    if sec_hits:
        errors.append(f"secret scan findings: {sec_hits}")
    broken_links = check_links(str(REPO_ROOT))
    if broken_links:
        errors.append(f"broken links: {broken_links}")

    result = {
        "status": "PASS" if not errors else "FAIL",
        "manifest": str(manifest_path),
        "default_model_id": DEFAULT_MODEL_ID,
        "models_checked": len(MODEL_REGISTRY),
        "firmware_checked": len(fw),
        "evidence_checked": len(ev),
        "secrets_found": len(sec_hits),
        "broken_links": len(broken_links),
        "errors": errors,
    }
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    verify_manifest()
