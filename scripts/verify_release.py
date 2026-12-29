"""Automated release-integrity gate for AERION release candidates.

Verifies:
  - RELEASE_MANIFEST_v1.0.0-rc2.json parses cleanly
  - default_model_id matches registry.DEFAULT_MODEL_ID (v0.6_baseline unless approved)
  - All 8 model checkpoint SHA-256 hashes match both registry and manifest
  - All pinned firmware source SHA-256 hashes match manifest (LF-normalized)
  - All pinned committed evidence file SHA-256 hashes match manifest (LF-normalized)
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

    # 0. Software-only release scope and truthful hardware status.
    scope = m.get("release_scope", {})
    if (scope.get("mode") != "software_only" or scope.get("additional_hardware_required") is not False
            or scope.get("physical_validation_in_scope") is not False
            or scope.get("physical_stages_executed") != 0 or scope.get("physical_stages_total") != 15
            or scope.get("production_deployment_claim") is not False
            or m.get("physical_hardware_status") != "PENDING_HARDWARE"):
        errors.append("software-only scope or unexecuted hardware status drift")
    hw = json.loads((REPO_ROOT / "evidence/v0.8/hardware_qualification_status.json").read_text(encoding="utf-8"))
    if hw.get("summary") != {"passed": 0, "failed": 0, "pending_hardware": 15, "total_stages": 15}:
        errors.append("hardware evidence must remain unexecuted for this release")
    sources = m.get("integration_source_sha256", {})
    required_sources = {"aerion/tls_gateway.py", "aerion/gateway_v09.py", "tests/test_tls_gateway.py",
                        "aerion/hil_qualify.py", "docs/SOFTWARE_RELEASE_SCOPE.md", ".github/workflows/ci.yml"}
    if not required_sources.issubset(sources):
        errors.append("incomplete integrated source hash coverage")
    for rel, exp in sources.items():
        p = REPO_ROOT / rel
        if not p.exists() or _sha_lf(p) != exp:
            errors.append(f"integrated source hash mismatch: {rel}")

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
    if len(fw) < 13 or not {"firmware/auth_v09.h", "firmware/tls_transport.h"}.issubset(fw):
        errors.append(f"unexpectedly few firmware hashes: {len(fw)}")
    for rel, exp in fw.items():
        p = REPO_ROOT / rel
        if not p.exists() or _sha_lf(p) != exp:
            errors.append(f"firmware hash mismatch: {rel}")

    # 3. Evidence files
    ev = m.get("evidence_sha256", {})
    if len(ev) < 17 or not {"evidence/rc2/hardware_preflight.json", "evidence/rc2/verification.json"}.issubset(ev):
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
        "integration_sources_checked": len(sources),
        "release_scope": scope.get("mode"),
        "physical_stages_executed": scope.get("physical_stages_executed"),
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
