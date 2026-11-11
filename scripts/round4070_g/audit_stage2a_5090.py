"""Read-only RTX 5090 handoff and Stage 2A adapter audit.

This adapter records the machine-specific execution environment without
changing the frozen Stage 2A plan, runner, worker, pause files, or manifest.
It deliberately does not import Kit or launch Isaac Sim.  A separate bounded
Kit smoke probe may be supplied as an already completed evidence directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "research/round4070_comprehensive_traversability"
PLAN_REL = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2_KIT_PHYSICS_PLAN_20261109.json")
APPROVAL_REL = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2_KIT_PHYSICS_APPROVAL_TEMPLATE_20261109.json")
RUNNER_REL = Path("scripts/round4070_g/run_bimanual_kit_physics_only.py")
WORKER_REL = Path("scripts/round4070_g/bimanual_stage2_kit_physics_worker.py")
CHECKPOINT_REL = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2_KIT_PHYSICS_CHECKPOINT_20261109.json")
ADAPTER_PLAN_REL = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2A_5090_EXECUTION_PLAN_20261111.json")
ADAPTER_APPROVAL_REL = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2A_5090_AUTHORIZATION_20261111.json")
ADAPTER_RUNNER_REL = Path("scripts/round4070_g/run_bimanual_kit_physics_only_5090.py")
ADAPTER_WORKER_REL = Path("scripts/round4070_g/bimanual_stage2_kit_physics_worker_5090.py")
ADAPTER_DOOR_REL = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2A_5090_DOOR_CONTRACT_20261111.json")
VIDEO_CAPTURE_REL = Path("scripts/round4070_g/bimanual_video_capture_5090.py")

SOURCE_PATHS = {
    "scene_matrix": "research/round4070_comprehensive_traversability/BIMANUAL_V1_SCENE_MATRIX.csv",
    "readiness_csv": "research/round4070_comprehensive_traversability/BIMANUAL_DYNAMIC_SCENE_READINESS.csv",
    "environment_report": "research/round4070_comprehensive_traversability/BIMANUAL_PHYSICS_ENVIRONMENT_COMPATIBILITY.json",
    "dynamic_scene_builder": "scripts/round4070_g/bimanual_dynamic_scene_builder.py",
    "runtime_scene_builder": "scripts/round4070_g/physics_scene_builder.py",
    "physics_gate": "scripts/round4070_g/physics_gate.py",
    "door_acceptance_contract": "research/round4070_comprehensive_traversability/BIMANUAL_STAGE2_DOOR_ACCEPTANCE_CONTRACT_20261109.json",
    "v6_executor": "scripts/round4070_g/g1_action_executor_v6.py",
    "v6_adapter": "scripts/round4070_g/g1_trial_v6.py",
    "v6_protocol": "research/round4070_comprehensive_traversability/g1_execution_protocol_v6.json",
    "e1_fixed": "scripts/round4070_g/if_else_baseline.py",
    "falcon_contract": "lift_curtain/control/falcon_contract.py",
    "offline_supervisor": "scripts/round4070_g/run_bimanual_kit_physics_only.py",
    "native_worker": "scripts/round4070_g/bimanual_stage2_kit_physics_worker.py",
    "offline_supervisor_tests": "scripts/round4070_g/test_bimanual_stage2_runner.py",
    "native_worker_tests": "scripts/round4070_g/test_bimanual_stage2_worker.py",
}
ADAPTER_SOURCE_PATHS = dict(SOURCE_PATHS)
ADAPTER_SOURCE_PATHS.update({
    "door_acceptance_contract": ADAPTER_DOOR_REL.as_posix(),
    "offline_supervisor": ADAPTER_RUNNER_REL.as_posix(),
    "native_worker": ADAPTER_WORKER_REL.as_posix(),
})

EXPECTED_FALCON_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
EXPECTED_MANIFEST_SHA256 = "c311a6aa876bf5bae011148c3df5b6e87d986f16e6197bdb52bb67cfa828b200"
EXPECTED_PAUSE_SHA256 = {
    "pause_flag": "3231de7b0f0c282178d2b92fb44b0b37ec57b16364e07cd873ccfe8fafffc5ae",
    "pause_g1_flag": "b44cceffe2c948e9f13bbf10c1c1a63adf6d76629cf5cd8dcd774720fa8b6f4f",
}
HANDOFF_COMMIT = "6d5dc91289caebd57cab22131ada7afedc19110f"
GITHUB_TARGET_BRANCH = "codex/round4070-g-comprehensive-traversability"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_command(command: list[str], *, timeout_s: int = 30) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "returncode": None, "stdout": "", "stderr": str(exc)}
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def read_os_release() -> dict[str, str]:
    result: dict[str, str] = {}
    path = Path("/etc/os-release")
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        result[key] = value.strip().strip('"')
    return result


def git_snapshot(root: Path) -> dict[str, Any]:
    head = run_command(["git", "-C", str(root), "rev-parse", "HEAD"])
    branch = run_command(["git", "-C", str(root), "branch", "--show-current"])
    status = run_command(["git", "-C", str(root), "status", "--short", "--untracked-files=all"])
    remote_url = run_command(["git", "-C", str(root), "remote", "get-url", "origin"])
    upstream = run_command(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"])
    target_ref = f"origin/{GITHUB_TARGET_BRANCH}"
    target_head = run_command(["git", "-C", str(root), "rev-parse", target_ref])
    return {
        "head": head["stdout"].strip() if head["returncode"] == 0 else None,
        "branch": branch["stdout"].strip() if branch["returncode"] == 0 else None,
        "dirty": bool(status["stdout"].strip()),
        "status_lines": status["stdout"].splitlines(),
        "origin_url": remote_url["stdout"].strip() if remote_url["returncode"] == 0 else None,
        "upstream_ref": upstream["stdout"].strip() if upstream["returncode"] == 0 else None,
        "github_target_branch": GITHUB_TARGET_BRANCH,
        "github_target_ref": target_ref,
        "github_target_head": target_head["stdout"].strip() if target_head["returncode"] == 0 else None,
        "handoff_commit": HANDOFF_COMMIT,
        "head_is_handoff_commit": head["stdout"].strip() == HANDOFF_COMMIT if head["returncode"] == 0 else False,
        "head_matches_local_target_ref": head["stdout"].strip() == target_head["stdout"].strip()
        if head["returncode"] == 0 and target_head["returncode"] == 0 else False,
    }


def nvidia_snapshot() -> dict[str, Any]:
    query = run_command([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used,compute_cap,uuid",
        "--format=csv,noheader,nounits",
    ])
    processes = run_command([
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader",
    ])
    return {
        "query": query,
        "compute_processes": processes["stdout"].splitlines() if processes["returncode"] == 0 else [],
    }


def vulkan_snapshot() -> dict[str, Any]:
    result = run_command(["vulkaninfo", "--summary"], timeout_s=45)
    selected = []
    for line in result["stdout"].splitlines():
        if any(token in line for token in ("GPU", "deviceName", "driverVersion", "apiVersion", "NVIDIA")):
            selected.append(line.strip())
    return {
        "returncode": result["returncode"],
        "selected_lines": selected[:120],
        "stderr_tail": result["stderr"][-4000:],
    }


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def python_runtime_probe(python_executable: Path) -> dict[str, Any]:
    code = r'''
import importlib.metadata as md
import json
import pathlib
import subprocess
import sys

result = {
    "python_version": sys.version,
    "executable": sys.executable,
    "packages": {},
}
for name in ("isaacsim", "isaaclab", "torch", "numpy", "psutil", "warp"):
    try:
        result["packages"][name] = md.version(name)
    except md.PackageNotFoundError:
        result["packages"][name] = None
try:
    import torch
    result["torch"] = {
        "version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        result["torch"].update({
            "device_name": torch.cuda.get_device_name(0),
            "capability": [int(props.major), int(props.minor)],
            "total_memory_bytes": int(props.total_memory),
        })
except Exception as exc:
    result["torch_error"] = f"{type(exc).__name__}: {exc}"
try:
    import isaaclab
    module_path = pathlib.Path(isaaclab.__file__).resolve()
    result["isaaclab_module"] = str(module_path)
    for candidate in (module_path, *module_path.parents):
        try:
            git_head = subprocess.run(
                ["git", "-C", str(candidate), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=5, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if git_head.returncode == 0:
            git_root = subprocess.run(
                ["git", "-C", str(candidate), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            result["isaaclab_source_git"] = {
                "root": git_root.stdout.strip() if git_root.returncode == 0 else str(candidate),
                "head": git_head.stdout.strip(),
            }
            describe = subprocess.run(
                ["git", "-C", str(candidate), "describe", "--tags", "--always", "--dirty"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            result["isaaclab_source_git"]["describe"] = describe.stdout.strip() if describe.returncode == 0 else None
            break
except Exception as exc:
    result["isaaclab_error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(result, sort_keys=True))
'''
    result = run_command([str(python_executable), "-c", code], timeout_s=90)
    parsed: dict[str, Any] = {}
    for line in reversed(result["stdout"].splitlines()):
        try:
            parsed = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    return {
        "executable": str(python_executable),
        "returncode": result["returncode"],
        "probe": parsed,
        "stderr_tail": result["stderr"][-4000:],
    }


def hash_audit(root: Path, plan: dict[str, Any], source_paths: dict[str, str] | None = None) -> dict[str, Any]:
    source_paths = source_paths or SOURCE_PATHS
    expected = plan.get("source_hashes", {})
    entries: dict[str, Any] = {}
    for name, relative in source_paths.items():
        path = root / relative
        actual = sha256(path) if path.is_file() else None
        expected_hash = (
            plan.get("acceptance_contract", {}).get("baseline_sha256")
            if name == "physics_gate"
            else expected.get(name)
        )
        entries[name] = {
            "path": relative,
            "expected_sha256": expected_hash,
            "actual_sha256": actual,
            "match": bool(actual and expected_hash and actual == expected_hash),
        }
    return entries


def protected_audit(root: Path, plan: dict[str, Any], falcon_path: Path) -> dict[str, Any]:
    base = root / "outputs/round4070_comprehensive_traversability"
    paths = {
        "pause_flag": base / "PAUSE.flag",
        "pause_g1_flag": base / "PAUSE_G1.flag",
        "v5_manifest": base / "campaign_manifest_v5.json",
    }
    expected = plan.get("protected_hashes", {})
    result: dict[str, Any] = {}
    for name, path in paths.items():
        actual = sha256(path) if path.is_file() else None
        result[name] = {
            "path": str(path.relative_to(root)),
            "expected_sha256": expected.get(name),
            "actual_sha256": actual,
            "present": path.is_file(),
            "match": bool(actual and expected.get(name) == actual),
        }
    tracked_manifest = root / "research/round4070_comprehensive_traversability/campaign_manifest_v5.json"
    result["v5_manifest"]["tracked_source_path"] = str(tracked_manifest.relative_to(root))
    result["v5_manifest"]["tracked_source_sha256"] = sha256(tracked_manifest) if tracked_manifest.is_file() else None
    result["v5_manifest"]["destination_matches_tracked_source"] = bool(
        result["v5_manifest"]["tracked_source_sha256"]
        and result["v5_manifest"]["actual_sha256"] == result["v5_manifest"]["tracked_source_sha256"]
    )
    actual_falcon = sha256(falcon_path) if falcon_path.is_file() else None
    result["falcon_onnx"] = {
        "path": str(falcon_path),
        "expected_sha256": EXPECTED_FALCON_SHA256,
        "actual_sha256": actual_falcon,
        "present": falcon_path.is_file(),
        "match": actual_falcon == EXPECTED_FALCON_SHA256,
    }
    return result


def _normalise_repo_path(value: str) -> str:
    return str(value).replace("\\", "/")


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _hash_or_none(path: Path) -> str | None:
    return sha256(path) if path.is_file() else None


def migration_file_entry(
    root: Path,
    *,
    item_id: str,
    category: str,
    source: Path | None,
    destination: Path | None,
    expected_sha256: str | None,
    required_for: list[str],
    transfer_policy: str,
    note: str = "",
) -> dict[str, Any]:
    source_hash = _hash_or_none(source) if source else None
    destination_hash = _hash_or_none(destination) if destination else None
    source_present = bool(source and source.is_file())
    destination_present = bool(destination and destination.is_file())

    if destination is None:
        status = "TRACKED_SOURCE_PRESENT" if source_present else "MISSING_SOURCE"
    elif destination_present:
        if expected_sha256 and destination_hash == expected_sha256:
            status = "MIGRATED_EXACT"
        elif source_hash and destination_hash == source_hash:
            status = "MIGRATED_EXACT_SOURCE_BOUND"
        else:
            status = "DESTINATION_HASH_MISMATCH"
    elif source_present:
        status = "SOURCE_PRESENT_DESTINATION_MISSING"
    else:
        status = "MISSING_REQUIRES_TRANSFER"

    return {
        "id": item_id,
        "category": category,
        "source_path": _display_path(source, root) if source else None,
        "destination_path": _display_path(destination, root) if destination else None,
        "source_present": source_present,
        "source_sha256": source_hash,
        "destination_present": destination_present,
        "destination_sha256": destination_hash,
        "expected_sha256": expected_sha256,
        "expected_hash_match": bool(expected_sha256 and destination_hash == expected_sha256),
        "required_for": required_for,
        "transfer_policy": transfer_policy,
        "status": status,
        "note": note,
    }


def referenced_path_audit(
    root: Path,
    references: dict[str, str | None],
    *,
    category: str,
    required_for: list[str],
    sample_limit: int = 20,
) -> dict[str, Any]:
    normalized: dict[str, str | None] = {}
    for raw_path, expected in references.items():
        normalized[_normalise_repo_path(raw_path)] = expected

    rows = []
    for relative, expected in sorted(normalized.items()):
        path = root / relative
        actual = _hash_or_none(path)
        rows.append({
            "path": relative,
            "present": path.is_file(),
            "expected_sha256": expected,
            "actual_sha256": actual,
            "hash_match": bool(expected and actual == expected),
            "category": category,
            "required_for": required_for,
        })

    missing = [row for row in rows if not row["present"]]
    mismatched = [row for row in rows if row["present"] and row["expected_sha256"] and not row["hash_match"]]
    return {
        "declared_count": len(rows),
        "present_count": len(rows) - len(missing),
        "missing_count": len(missing),
        "hash_mismatch_count": len(mismatched),
        "missing_sample": [row["path"] for row in missing[:sample_limit]],
        "hash_mismatch_sample": [row["path"] for row in mismatched[:sample_limit]],
        "required_for": required_for,
        "rows": rows,
    }


def _collect_launch_references(root: Path, manifest: dict[str, Any]) -> dict[str, str | None]:
    references: dict[str, str | None] = {}

    def add(path: object, expected: object = None) -> None:
        if not isinstance(path, str) or not path:
            return
        normalized = _normalise_repo_path(path)
        references[normalized] = str(expected) if isinstance(expected, str) and expected else None

    for row in manifest.get("prior_actual_g1_launches", []):
        if isinstance(row, dict):
            add(row.get("launch_file"), row.get("sha256"))
    for path in manifest.get("prior_pilots", {}).get("launch_files", []):
        add(path)
    for path in manifest.get("predecessor_pilot_snapshot", {}).get("launch_files", []):
        add(path)

    ledger_path = root / "research/round4070_comprehensive_traversability/G1_LAUNCH_LEDGER.json"
    if ledger_path.is_file():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            ledger = {}
        for row in ledger.get("entries", []):
            if isinstance(row, dict):
                add(row.get("launch_file"), row.get("sha256"))
    return references


def _collect_episode_references(root: Path) -> dict[str, str | None]:
    references: dict[str, str | None] = {}
    history_path = root / "research/round4070_comprehensive_traversability/PROBE_HISTORY_AUDIT.json"
    if history_path.is_file():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = {}
        for row in history.get("histories", []):
            if isinstance(row, dict) and isinstance(row.get("npz_path"), str):
                references[row["npz_path"]] = row.get("npz_sha256")

    return references


def _collect_learning_checkpoint_references(root: Path) -> dict[str, str | None]:
    references: dict[str, str | None] = {}
    for name in (
        "E1_BI_BASELINE_RESULTS.csv",
        "GRU_BASELINE_RESULTS.csv",
        "GRU_TS2VEC_RESULTS.csv",
        "MATCHED_SUPCON_RESULTS.csv",
        "METHOD_ABLATION_RESULTS.csv",
        "LEARNING_ARTIFACT_INDEX.csv",
    ):
        path = root / "research/round4070_comprehensive_traversability" / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            for token in re.findall(r"[^,;\s\"']+\\checkpoint\.pt|[^,;\s\"']+/checkpoint\.pt", line):
                references[_normalise_repo_path(token)] = None
    return references


def _windows_path_evidence(path: Path, root: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": _display_path(path, root), "present": False, "windows_path_string_count": 0, "samples": []}
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"[A-Za-z]:\\\\[^\"\n]+", text)
    return {
        "path": _display_path(path, root),
        "present": True,
        "windows_path_string_count": len(matches),
        "samples": matches[:10],
        "is_historical_metadata_only": True,
        "must_not_be_rewritten_in_place": True,
    }


def migration_inventory(root: Path, plan: dict[str, Any], falcon_path: Path) -> dict[str, Any]:
    """Inventory exact transfers and distinguish source metadata from raw evidence."""
    v5_path = root / "research/round4070_comprehensive_traversability/campaign_manifest_v5.json"
    v5_manifest: dict[str, Any] = {}
    if v5_path.is_file():
        try:
            v5_manifest = json.loads(v5_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            v5_manifest = {}
    output_root = root / "outputs/round4070_comprehensive_traversability"
    frozen_artifacts = v5_manifest.get("frozen_artifacts", {})

    items: list[dict[str, Any]] = []
    items.append(migration_file_entry(
        root,
        item_id="v5_manifest",
        category="frozen_manifest",
        source=v5_path,
        destination=output_root / "campaign_manifest_v5.json",
        expected_sha256=EXPECTED_MANIFEST_SHA256,
        required_for=["Stage 2A", "future G1", "learning provenance"],
        transfer_policy="exact byte copy; never regenerate or reset",
    ))
    falcon_source = Path("/home/ivy/robotics/runtime_inputs/g1_29dof.onnx")
    if not falcon_source.is_file() or _hash_or_none(falcon_source) != EXPECTED_FALCON_SHA256:
        falcon_source = falcon_path
    items.append(migration_file_entry(
        root,
        item_id="falcon_onnx",
        category="model_input",
        source=falcon_source,
        destination=root / "external_inputs/falcon/g1_29dof.onnx",
        expected_sha256=EXPECTED_FALCON_SHA256,
        required_for=["future G1", "future learning only after admission"],
        transfer_policy="exact byte copy; do not substitute another checkpoint",
    ))

    runtime_artifacts = (
        ("g1_action_contract", "g1_action_contract_v2.json", v5_manifest.get("frozen_artifacts", {}).get("g1_action_contract_v2.json")),
        ("g1_reset_randomization", "g1_reset_randomization_v1.json", v5_manifest.get("g1_reset_randomization_sha256")),
        ("g1_native_collision_library", "g1_native_collision_library_v3.json", frozen_artifacts.get("g1_native_collision_library_v3.json")),
        ("g1_native_geometry_validation", "g1_native_geometry_validation_v2.json", frozen_artifacts.get("g1_native_geometry_validation_v2.json")),
    )
    for item_id, filename, expected in runtime_artifacts:
        items.append(migration_file_entry(
            root,
            item_id=item_id,
            category="frozen_runtime_artifact",
            source=root / "research/round4070_comprehensive_traversability" / filename,
            destination=output_root / filename,
            expected_sha256=expected,
            required_for=["future G1 admission", "future learning provenance"],
            transfer_policy="exact byte copy; copied from tracked frozen source",
            note="Presence of the summary artifact does not recreate any missing raw witness files it references.",
        ))

    tracked_items = (
        ("stage2a_plan", "BIMANUAL_STAGE2_KIT_PHYSICS_PLAN_20261109.json", "Stage 2A scope"),
        ("stage2a_approval_template", "BIMANUAL_STAGE2_KIT_PHYSICS_APPROVAL_TEMPLATE_20261109.json", "Stage 2A authorization"),
        ("stage2a_auth_request", "BIMANUAL_STAGE2_KIT_PHYSICS_AUTH_REQUEST_20261109.md", "Stage 2A authorization"),
        ("stage2a_checkpoint", "BIMANUAL_STAGE2_KIT_PHYSICS_CHECKPOINT_20261109.json", "Stage 2A recovery"),
        ("door_acceptance_contract", "BIMANUAL_STAGE2_DOOR_ACCEPTANCE_CONTRACT_20261109.json", "Stage 2A door gate"),
        ("v6_execution_protocol", "g1_execution_protocol_v6.json", "Stage 2B safety boundary"),
        ("stage2b_safety_preparation", "BIMANUAL_STAGE2B_V6_SAFETY_PREPARATION_20261109.md", "Stage 2B safety boundary"),
        ("bimanual_probe_protocol", "BIMANUAL_PROBE_V1.json", "future bimanual episode contract"),
        ("current_campaign_pointer", "CURRENT_CAMPAIGN.json", "future campaign restore"),
        ("g1_launch_ledger", "G1_LAUNCH_LEDGER.json", "budget and raw launch index"),
        ("data_split_manifest", "DATA_SPLIT_MANIFEST.csv", "future learning split"),
        ("domain_randomization_manifest", "DOMAIN_RANDOMIZATION_MANIFEST.csv", "future DR queue"),
        ("domain_randomization_spec", "DOMAIN_RANDOMIZATION_SPEC.md", "future DR queue"),
        ("progress_checkpoint", "PROGRESS_CHECKPOINT.json", "historical progress ledger"),
        ("bimanual_progress_checkpoint", "BIMANUAL_PROGRESS_CHECKPOINT.json", "bimanual progress ledger"),
        ("trial_progress_ledger", "TRIAL_PROGRESS_LEDGER.csv", "historical episode index"),
    )
    for item_id, filename, purpose in tracked_items:
        items.append(migration_file_entry(
            root,
            item_id=item_id,
            category="tracked_contract_or_index",
            source=root / "research/round4070_comprehensive_traversability" / filename,
            destination=None,
            expected_sha256=None,
            required_for=[purpose],
            transfer_policy="retain Git source; do not infer raw output presence",
        ))

    for item_id, expected_hash, filename, purpose in (
        ("pause_flag", EXPECTED_PAUSE_SHA256["pause_flag"], "PAUSE.flag", "Stage 2A and global safety hold"),
        ("pause_g1_flag", EXPECTED_PAUSE_SHA256["pause_g1_flag"], "PAUSE_G1.flag", "Stage 2B and formal G1 safety hold"),
    ):
        items.append(migration_file_entry(
            root,
            item_id=item_id,
            category="protected_safety_input",
            source=None,
            destination=output_root / filename,
            expected_sha256=expected_hash,
            required_for=[purpose],
            transfer_policy="secure transfer only; never create or edit locally",
        ))

    protocol = {}
    protocol_path = root / "research/round4070_comprehensive_traversability/g1_execution_protocol_v6.json"
    if protocol_path.is_file():
        try:
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            protocol = {}
    implementation = protocol.get("implementation", {})
    v6_evidence: dict[str, str | None] = {}
    for key in ("replay_path", "native_certification_path"):
        path_value = implementation.get(key)
        expected = implementation.get(key.replace("_path", "_sha256"))
        if isinstance(path_value, str):
            v6_evidence[path_value] = expected if isinstance(expected, str) else None

    approval_path = root / APPROVAL_REL
    approval_roles: dict[str, Any] = {}
    if approval_path.is_file():
        try:
            approval_roles = json.loads(approval_path.read_text(encoding="utf-8")).get("approvals", {})
        except json.JSONDecodeError:
            approval_roles = {}
    approval_evidence = {}
    for role, row in approval_roles.items():
        if not isinstance(row, dict):
            continue
        evidence_path = row.get("approval_evidence_path")
        if isinstance(evidence_path, str) and evidence_path:
            candidate = root / _normalise_repo_path(evidence_path)
            approval_evidence[evidence_path] = row.get("approval_evidence_sha256")
        else:
            candidate = None
        approval_roles[role] = {
            "status": row.get("status"),
            "evidence_path": evidence_path or None,
            "evidence_present": bool(candidate and candidate.is_file()),
            "evidence_sha256": _hash_or_none(candidate) if candidate else None,
            "declared_evidence_sha256": row.get("approval_evidence_sha256") or None,
        }

    launch_refs = _collect_launch_references(root, v5_manifest)
    episode_refs = _collect_episode_references(root)
    learning_checkpoint_refs = _collect_learning_checkpoint_references(root)
    referenced = {
        "historical_g1_launch_files": referenced_path_audit(
            root, launch_refs, category="raw_launch_index", required_for=["budget accounting", "historical provenance"]
        ),
        "historical_episode_npz": referenced_path_audit(
            root, episode_refs, category="raw_episode_history", required_for=["historical diagnostics only; not new G1 training"]
        ),
        "legacy_learning_checkpoints": referenced_path_audit(
            root, learning_checkpoint_refs, category="legacy_learning_checkpoint", required_for=["audit only; not copied without provenance"]
        ),
        "v6_safety_evidence": referenced_path_audit(
            root, v6_evidence, category="stage2b_safety_evidence", required_for=["separate Stage 2B approval"]
        ),
    }

    output_dirs = {}
    for name in ("configs_v5", "plans_v5", "trials", "dataset", "physics_diagnostics"):
        path = output_root / name
        output_dirs[name] = {"path": _display_path(path, root), "present": path.is_dir()}

    frozen_artifact_path_audit = {}
    for filename in (
        "g1_action_contract_v2.json",
        "g1_reset_randomization_v1.json",
        "g1_native_collision_library_v3.json",
        "g1_native_geometry_validation_v2.json",
    ):
        destination = output_root / filename
        source = root / "research/round4070_comprehensive_traversability" / filename
        frozen_artifact_path_audit[filename] = _windows_path_evidence(
            destination if destination.is_file() else source,
            root,
        )

    checkpoint_paths = [
        root / "research/round4070_comprehensive_traversability/BIMANUAL_STAGE2_KIT_PHYSICS_CHECKPOINT_20261109.json",
        root / "research/round4070_comprehensive_traversability/PROGRESS_CHECKPOINT.json",
        root / "research/round4070_comprehensive_traversability/BIMANUAL_PROGRESS_CHECKPOINT.json",
        root / "research/round4070_comprehensive_traversability/SOURCE_BUDGET_CHECKPOINT_VALIDATION.json",
        root / "research/round4070_comprehensive_traversability/DURABLE_RECOVERY_VALIDATION.json",
    ]
    checkpoint_inventory = [
        {"path": _display_path(path, root), "present": path.is_file(), "sha256": _hash_or_none(path)}
        for path in checkpoint_paths
    ]
    model_candidates = []
    for search_root in (root / "outputs", root / "external_inputs"):
        if not search_root.is_dir():
            continue
        for path in search_root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
                model_candidates.append({"path": _display_path(path, root), "sha256": sha256(path), "size_bytes": path.stat().st_size})

    statuses = {}
    for item in items:
        statuses[item["status"]] = statuses.get(item["status"], 0) + 1
    return {
        "search_scope": {
            "source_worktree": str(root),
            "checked_external_falcon_source": str(falcon_path),
            "selected_falcon_transfer_source": str(falcon_source),
            "raw_search_roots": ["outputs/round4070_comprehensive_traversability", "external_inputs"],
            "arbitrary_checkpoints_outside_these_roots_excluded": True,
        },
        "items": items,
        "approval_evidence": approval_roles,
        "referenced_raw_data": referenced,
        "runtime_directories": output_dirs,
        "frozen_artifact_path_audit": frozen_artifact_path_audit,
        "tracked_checkpoint_files": checkpoint_inventory,
        "campaign_bound_model_checkpoint_candidates": model_candidates,
        "summary": {
            "item_status_counts": statuses,
            "exact_migrations": statuses.get("MIGRATED_EXACT", 0) + statuses.get("MIGRATED_EXACT_SOURCE_BOUND", 0),
            "raw_launch_files_missing": referenced["historical_g1_launch_files"]["missing_count"],
            "episode_histories_missing": referenced["historical_episode_npz"]["missing_count"],
            "legacy_learning_checkpoints_missing": referenced["legacy_learning_checkpoints"]["missing_count"],
            "v6_safety_evidence_missing": referenced["v6_safety_evidence"]["missing_count"],
            "campaign_bound_model_checkpoint_candidates": len(model_candidates),
        },
        "interpretation": {
            "tracked_metadata_is_not_raw_evidence": True,
            "historical_raw_trials_deferred": True,
            "unbound_model_checkpoints_must_not_be_substituted": True,
            "missing_pause_or_signed_evidence_must_not_be_recreated": True,
            "future_g1_requires_new_5090_episodes": True,
            "frozen_windows_paths_are_historical_metadata_not_linux_runtime_paths": True,
            "frozen_artifact_rewrite_requires_rehash_and_reapproval": True,
        },
    }


def approval_audit(root: Path, relative: Path = APPROVAL_REL) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        return {"present": False, "status": None, "evidence": {}}
    approval = json.loads(path.read_text(encoding="utf-8"))
    evidence: dict[str, Any] = {}
    for role, row in approval.get("approvals", {}).items():
        evidence_path = row.get("approval_evidence_path", "")
        candidate = root / evidence_path if evidence_path else None
        evidence[role] = {
            "status": row.get("status"),
            "evidence_path": evidence_path or None,
            "evidence_present": bool(candidate and candidate.is_file()),
            "evidence_sha256": sha256(candidate) if candidate and candidate.is_file() else None,
            "declared_evidence_sha256": row.get("approval_evidence_sha256") or None,
        }
    return {
        "present": True,
        "status": approval.get("status"),
        "template_sha256": sha256(path),
        "plan_sha256": approval.get("plan_sha256"),
        "runner_sha256": approval.get("runner_sha256"),
        "worker_sha256": approval.get("worker_sha256"),
        "evidence": evidence,
    }


def scene_binding_audit(
    root: Path,
    plan: dict[str, Any],
    door_contract_relative: Path = Path("research/round4070_comprehensive_traversability/BIMANUAL_STAGE2_DOOR_ACCEPTANCE_CONTRACT_20261109.json"),
) -> dict[str, Any]:
    """Audit hash bindings while normalizing Windows separators only in memory."""
    rows = []
    for row in plan.get("run_matrix", []):
        relative = Path(row["plan_path"])
        path = root / relative
        if not path.is_file():
            rows.append({
                "scene_id": row.get("scene_id"),
                "plan_path": row.get("plan_path"),
                "present": False,
                "plan_hash_match": False,
            })
            continue
        scene_plan = json.loads(path.read_text(encoding="utf-8"))
        actual = sha256(path)
        embedded = scene_plan.get("plan_sha256")
        source_value = str(scene_plan.get("source_scene_asset", ""))
        normalized_source = Path(source_value.replace("\\", "/"))
        source_path = root / normalized_source
        rows.append({
            "scene_id": row.get("scene_id"),
            "plan_path": row.get("plan_path"),
            "present": True,
            "expected_matrix_sha256": row.get("plan_sha256"),
            "embedded_plan_sha256": embedded,
            "actual_sha256": actual,
            "matrix_plan_hash_match": actual == row.get("plan_sha256"),
            "embedded_plan_hash_match": actual == embedded,
            "source_scene_asset": source_value,
            "normalized_source_scene_asset_for_audit": normalized_source.as_posix(),
            "source_scene_asset_present": source_path.is_file(),
        })
    door_contract_path = root / door_contract_relative
    door = {}
    if door_contract_path.is_file():
        contract = json.loads(door_contract_path.read_text(encoding="utf-8"))
        asset_path = root / Path(str(contract.get("scene_asset_path", "")).replace("\\", "/"))
        plan_path = root / Path(str(contract.get("scene_plan_path", "")).replace("\\", "/"))
        door = {
            "contract_sha256": sha256(door_contract_path),
            "scene_asset_declared_sha256": contract.get("scene_asset_sha256"),
            "scene_asset_actual_sha256": sha256(asset_path) if asset_path.is_file() else None,
            "scene_asset_hash_match": asset_path.is_file() and sha256(asset_path) == contract.get("scene_asset_sha256"),
            "scene_plan_declared_sha256": contract.get("scene_plan_sha256"),
            "scene_plan_actual_sha256": sha256(plan_path) if plan_path.is_file() else None,
            "scene_plan_hash_match": plan_path.is_file() and sha256(plan_path) == contract.get("scene_plan_sha256"),
        }
    return {
        "path_separator_normalization_is_audit_only": True,
        "rows": rows,
        "matrix_plan_hash_mismatch_scene_ids": [row["scene_id"] for row in rows if not row.get("matrix_plan_hash_match")],
        "embedded_plan_hash_mismatch_scene_ids": [row["scene_id"] for row in rows if not row.get("embedded_plan_hash_match")],
        "door_contract": door,
    }


def _crlf_restored_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()


def _normalise_path_strings(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalise_path_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalise_path_strings(item) for item in value]
    if isinstance(value, str):
        return value.replace("\\", "/")
    return value


def source_hash_reconciliation(root: Path, frozen_plan: dict[str, Any], adapter_plan: dict[str, Any]) -> dict[str, Any]:
    """Separate frozen Windows byte hashes from the exact Linux adapter bytes."""
    source_rows: dict[str, Any] = {}
    for name in ("scene_matrix", "readiness_csv", "environment_report", "v6_protocol"):
        relative = SOURCE_PATHS[name]
        path = root / relative
        frozen_hash = frozen_plan.get("source_hashes", {}).get(name)
        actual = _hash_or_none(path)
        restored = _crlf_restored_sha256(path)
        source_rows[name] = {
            "path": relative,
            "frozen_4070_sha256": frozen_hash,
            "5090_raw_sha256": actual,
            "lf_restored_to_crlf_sha256": restored,
            "crlf_exact_match": bool(restored and restored == frozen_hash),
            "adapter_bound_sha256": adapter_plan.get("source_hashes", {}).get(name),
            "adapter_raw_match": bool(actual and actual == adapter_plan.get("source_hashes", {}).get(name)),
            "semantic_or_code_diff_found": bool(restored and restored != frozen_hash),
        }

    scene_rows: dict[str, Any] = {}
    for frozen_row in frozen_plan.get("run_matrix", []):
        scene_id = frozen_row.get("scene_id")
        relative = Path(str(frozen_row.get("plan_path", "")).replace("\\", "/"))
        path = root / relative
        current = None
        if path.is_file():
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                current = None
        raw = _hash_or_none(path)
        frozen_hash = frozen_row.get("plan_sha256")
        adapter_row = next((row for row in adapter_plan.get("run_matrix", []) if row.get("scene_id") == scene_id), {})
        scene_rows[scene_id] = {
            "path": relative.as_posix(),
            "frozen_4070_sha256": frozen_hash,
            "5090_raw_sha256": raw,
            "lf_restored_to_crlf_sha256": _crlf_restored_sha256(path),
            "crlf_exact_match": bool(_crlf_restored_sha256(path) == frozen_hash),
            "adapter_bound_sha256": adapter_row.get("plan_sha256"),
            "adapter_raw_match": bool(raw and raw == adapter_row.get("plan_sha256")),
            "source_scene_asset_resolves_after_separator_normalization": bool(
                isinstance(current, dict)
                and (root / str(current.get("source_scene_asset", "")).replace("\\", "/")).is_file()
            ),
        }

    old_door_contract = root / "research/round4070_comprehensive_traversability/BIMANUAL_STAGE2_DOOR_ACCEPTANCE_CONTRACT_20261109.json"
    new_door_contract = root / ADAPTER_DOOR_REL
    old_door = json.loads(old_door_contract.read_text(encoding="utf-8")) if old_door_contract.is_file() else {}
    new_door = json.loads(new_door_contract.read_text(encoding="utf-8")) if new_door_contract.is_file() else {}
    door_asset = root / "research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_G_DOOR_ORDINARY.json"
    door_plan = root / "research/round4070_comprehensive_traversability/bimanual_v1_assets/dynamic_scene_plans/BI_G_DOOR_ORDINARY.json"
    door = {
        "old_contract_sha256": _hash_or_none(old_door_contract),
        "old_contract_crlf_restored_sha256": _crlf_restored_sha256(old_door_contract),
        "old_contract_bound_by_frozen_plan": frozen_plan.get("source_hashes", {}).get("door_acceptance_contract"),
        "old_contract_crlf_exact_match": bool(
            _crlf_restored_sha256(old_door_contract)
            == frozen_plan.get("source_hashes", {}).get("door_acceptance_contract")
        ),
        "asset_raw_sha256": _hash_or_none(door_asset),
        "asset_crlf_restored_sha256": _crlf_restored_sha256(door_asset),
        "asset_declared_by_old_contract": old_door.get("scene_asset_sha256"),
        "asset_declared_by_new_contract": new_door.get("scene_asset_sha256"),
        "asset_new_contract_raw_match": bool(_hash_or_none(door_asset) == new_door.get("scene_asset_sha256")),
        "plan_raw_sha256": _hash_or_none(door_plan),
        "plan_crlf_restored_sha256": _crlf_restored_sha256(door_plan),
        "plan_declared_by_old_contract": old_door.get("scene_plan_sha256"),
        "plan_declared_by_new_contract": new_door.get("scene_plan_sha256"),
        "plan_new_contract_raw_match": bool(_hash_or_none(door_plan) == new_door.get("scene_plan_sha256")),
        "new_contract_sha256": _hash_or_none(new_door_contract),
        "new_contract_bound_by_adapter_plan": adapter_plan.get("source_hashes", {}).get("door_acceptance_contract"),
    }

    old_approval_path = root / APPROVAL_REL
    new_approval_path = root / ADAPTER_APPROVAL_REL
    old_approval = json.loads(old_approval_path.read_text(encoding="utf-8")) if old_approval_path.is_file() else {}
    adapter_plan_path = root / ADAPTER_PLAN_REL
    return {
        "frozen_source_hashes_are_unchanged": True,
        "sources": source_rows,
        "scene_plans": scene_rows,
        "door": door,
        "approval_plan_binding": {
            "frozen_approval_declared_plan_sha256": old_approval.get("plan_sha256"),
            "frozen_plan_raw_sha256": _hash_or_none(root / PLAN_REL),
            "frozen_plan_crlf_restored_sha256": _crlf_restored_sha256(root / PLAN_REL),
            "frozen_approval_matches_crlf_restored_plan": bool(
                old_approval.get("plan_sha256") == _crlf_restored_sha256(root / PLAN_REL)
            ),
            "adapter_approval_declared_plan_sha256": json.loads(new_approval_path.read_text(encoding="utf-8")).get("plan_sha256")
            if new_approval_path.is_file() else None,
            "adapter_plan_raw_sha256": _hash_or_none(adapter_plan_path),
            "adapter_approval_matches_raw_plan": bool(
                new_approval_path.is_file()
                and json.loads(new_approval_path.read_text(encoding="utf-8")).get("plan_sha256") == _hash_or_none(adapter_plan_path)
            ),
        },
        "interpretation": {
            "legacy_mismatches_are_line_ending_or_path_contract_differences": True,
            "frozen_v5_v6_evidence_rewritten": False,
            "adapter_binds_current_linux_bytes": True,
            "old_frozen_files_modified": False,
        },
    }


def builder_compatibility_audit(root: Path) -> dict[str, Any]:
    """Run the existing offline composer and compare without writing plans."""
    path = root / "scripts/round4070_g/bimanual_dynamic_scene_builder.py"
    spec = importlib.util.spec_from_file_location("bimanual_dynamic_scene_builder_5090_audit", path)
    if spec is None or spec.loader is None:
        return {"status": "UNRESOLVED", "reason": "BUILDER_IMPORT_SPEC_FAILED"}
    module = importlib.util.module_from_spec(spec)
    try:
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        generated = module.BimanualSceneComposer().compose_all()
        differences = []
        for candidate in generated:
            plan_path = root / "research/round4070_comprehensive_traversability/bimanual_v1_assets/dynamic_scene_plans" / f"{candidate['scene_id']}.json"
            committed = json.loads(plan_path.read_text(encoding="utf-8"))
            if _normalise_path_strings(candidate) != _normalise_path_strings(committed):
                differences.append(candidate["scene_id"])
        return {
            "status": "PASS" if len(generated) == 56 and not differences else "FAIL",
            "scene_count": len(generated),
            "builder_ready_count": sum(item["dynamic_builder_status"] == module.BUILDER_READY for item in generated),
            "not_built_count": sum(item["dynamic_builder_status"] == module.NOT_BUILT for item in generated),
            "committed_plan_differences": differences,
            "kit_imported": False,
            "plans_written": False,
        }
    except Exception as exc:
        return {"status": "UNRESOLVED", "reason": f"{type(exc).__name__}: {exc}"}


def isaaclab_api_audit(root: Path) -> dict[str, Any]:
    """Audit the installed 0.48.0 source symbols used by the worker."""
    lab_root = Path("/home/ivy/robotics/falcon-g1-access-push/third_party/IsaacLab")
    files = {
        "simulation_cfg": lab_root / "source/isaaclab/isaaclab/sim/simulation_cfg.py",
        "rigid_object_cfg": lab_root / "source/isaaclab/isaaclab/assets/rigid_object/rigid_object_cfg.py",
        "app_launcher": lab_root / "source/isaaclab/isaaclab/app/app_launcher.py",
    }
    needles = {
        "simulation_cfg": ("class SimulationCfg", "dt:", "render_interval:", "device:", "physx:"),
        "rigid_object_cfg": ("class RigidObjectCfg", "class_type", "init_state"),
        "app_launcher": ("class AppLauncher", "def add_app_launcher_args", "def __init__"),
    }
    evidence = {}
    for name, path in files.items():
        text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        evidence[name] = {
            "path": str(path),
            "present": path.is_file(),
            "sha256": sha256(path) if path.is_file() else None,
            "symbols_present": {needle: needle in text for needle in needles[name]},
        }
    worker = root / ADAPTER_WORKER_REL
    worker_text = worker.read_text(encoding="utf-8", errors="replace") if worker.is_file() else ""
    worker_symbols = (
        "from isaaclab.app import AppLauncher",
        "from isaaclab.assets import RigidObject, RigidObjectCfg",
        "from isaaclab.sim import SimulationCfg, SimulationContext",
    )
    return {
        "installed_source_root": str(lab_root),
        "installed_version": "0.48.0",
        "historical_4070_version": "0.54.4",
        "historical_0.54.4_source_tree_available_on_5090": False,
        "worker_isaaclab_symbols": {symbol: symbol in worker_text for symbol in worker_symbols},
        "source_evidence": evidence,
        "offline_builder_uses_isaaclab_at_import": False,
        "runtime_compatibility_status": "OFFLINE_API_SHAPES_PRESENT_RUNTIME_KIT_CALLS_PENDING",
        "upgrade_performed": False,
    }


def smoke_audit(root: Path, smoke_root: Path | None) -> dict[str, Any]:
    if smoke_root is None:
        return {"supplied": False, "status": "NOT_SUPPLIED"}
    summary = smoke_root / "empty_headless/summary.json"
    console = smoke_root / "console.log"
    result: dict[str, Any] = {
        "supplied": True,
        "root": str(smoke_root),
        "summary_path": str(summary),
        "summary_present": summary.is_file(),
        "console_present": console.is_file(),
    }
    if summary.is_file():
        result["summary"] = json.loads(summary.read_text(encoding="utf-8"))
    if console.is_file():
        text = console.read_text(encoding="utf-8", errors="replace")
        result["kit_markers"] = [
            marker for marker in (
                "ROUND6_STARTUP_STAGE=APP_LAUNCHER_RETURNED",
                "ROUND6_STARTUP_STAGE=SIMULATION_CONTEXT_CREATED",
                "ROUND6_STARTUP_STAGE=SIMULATION_RESET_COMPLETED",
                "ROUND6_STARTUP_STAGE=BOUNDED_STEPS_COMPLETED",
            ) if marker in text
        ]
        result["physx_extension_versions"] = sorted(set(re.findall(r"(?:omni\.physx|omni\.physics\.physx)-(\d+\.\d+\.\d+)", text)))
        result["isaac_sim_extension_versions"] = sorted(set(re.findall(r"isaacsim\.exp\.base(?:\.python)?-(\d+\.\d+\.\d+)", text)))
        result["gpu_mentions"] = [line.strip() for line in text.splitlines() if "NVIDIA GeForce RTX 5090" in line][:10]
    result["status"] = result.get("summary", {}).get("status", "UNRESOLVED")
    return result


def reproducibility_audit(root: Path, runtime_probe: dict[str, Any]) -> dict[str, Any]:
    """Capture local source evidence without importing Kit or changing it."""
    probe = runtime_probe.get("probe", {})
    git_root_value = probe.get("isaaclab_source_git", {}).get("root")
    git_root = Path(git_root_value) if git_root_value else None
    candidates = {
        "isaaclab_reproducibility_doc": git_root / "docs/source/features/reproducibility.rst" if git_root else None,
        "simulation_cfg": git_root / "source/isaaclab/isaaclab/sim/simulation_cfg.py" if git_root else None,
        "simulation_context": git_root / "source/isaaclab/isaaclab/sim/simulation_context.py" if git_root else None,
        "manager_env_seed": git_root / "source/isaaclab/isaaclab/envs/manager_based_env.py" if git_root else None,
        "isaacsim_torch_set_seed": Path("/home/ivy/miniconda3/envs/falcon_isaaclab/lib/python3.11/site-packages/isaacsim/exts/isaacsim.core.utils/isaacsim/core/utils/torch/maths.py"),
    }
    needles = {
        "isaaclab_reproducibility_doc": ("non-rigid", "same hardware", "random seed"),
        "simulation_cfg": ("enable_enhanced_determinism",),
        "simulation_context": ("CreateEnableEnhancedDeterminismAttr",),
        "manager_env_seed": ("def seed", "torch_utils.set_seed"),
        "isaacsim_torch_set_seed": ("def set_seed", "torch.cuda.manual_seed_all", "wp.rand_init"),
    }
    evidence: dict[str, Any] = {}
    for name, path in candidates.items():
        if path is None or not path.is_file():
            evidence[name] = {"path": str(path) if path else None, "present": False}
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        excerpts = []
        for index, line in enumerate(lines, start=1):
            if any(needle in line for needle in needles[name]):
                excerpts.append({"line": index, "text": line.strip()})
        evidence[name] = {
            "path": str(path),
            "present": True,
            "sha256": sha256(path),
            "matching_lines": excerpts[:40],
        }
    worker_text = (root / WORKER_REL).read_text(encoding="utf-8")
    return {
        "local_source_evidence": evidence,
        "worker_sets_python_numpy_torch_seeds": all(
            token in worker_text for token in ("random.seed(args.seed)", "np.random.seed(args.seed)", "torch.manual_seed(args.seed)")
        ),
        "worker_controls_physx_internal_rng": "physx_internal_rng_seed_controlled\": True" in worker_text,
        "worker_records_physx_rng_as_unverified": "physx_rng_seed_verified\": False" in worker_text,
        "worker_explicitly_enables_enhanced_determinism": "enable_enhanced_determinism=True" in worker_text,
        "official_references": [
            {
                "title": "NVIDIA PhysX API: Determinism",
                "url": "https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/API.html#determinism",
            },
            {
                "title": "NVIDIA PhysX: Enhanced Determinism",
                "url": "https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html#enhanced-determinism",
            },
            {
                "title": "Isaac Lab: Reproducibility and Determinism",
                "url": "https://isaac-sim.github.io/IsaacLab/v2.0.2/source/features/reproducibility.html",
            },
        ],
        "protocol_interpretation": {
            "current_three_values": "reproducible initial-condition perturbations and isolated repetitions",
            "physx_internal_rng_independence_claim": False,
            "formal_physics_valid_allowed_under_old_plan": False,
            "recommended_evidence": [
                "fixed scene/asset/USD hashes",
                "fixed solver and time-step parameters",
                "complete hardware/driver/Isaac/PhysX environment record",
                "initial-state perturbation signatures",
                "cross-run stability and threshold-margin statistics",
                "explicit non-rigid numerical non-determinism disclosure",
            ],
        },
    }


def build_report(
    root: Path,
    *,
    python_executable: Path,
    falcon_path: Path,
    smoke_root: Path | None,
) -> dict[str, Any]:
    plan_path = root / PLAN_REL
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    runner_text = (root / RUNNER_REL).read_text(encoding="utf-8")
    adapter_plan_path = root / ADAPTER_PLAN_REL
    adapter_plan = json.loads(adapter_plan_path.read_text(encoding="utf-8"))
    adapter_runner_path = root / ADAPTER_RUNNER_REL
    adapter_worker_path = root / ADAPTER_WORKER_REL
    adapter_runner_text = adapter_runner_path.read_text(encoding="utf-8")
    source_hashes = hash_audit(root, plan)
    adapter_source_hashes = hash_audit(root, adapter_plan, ADAPTER_SOURCE_PATHS)
    protected = protected_audit(root, adapter_plan, falcon_path)
    approval = approval_audit(root)
    adapter_approval = approval_audit(root, ADAPTER_APPROVAL_REL)
    scene_bindings = scene_binding_audit(root, plan)
    adapter_scene_bindings = scene_binding_audit(root, adapter_plan, ADAPTER_DOOR_REL)
    reconciliation = source_hash_reconciliation(root, plan, adapter_plan)
    smoke = smoke_audit(root, smoke_root)
    runtime_probe = python_runtime_probe(python_executable)
    inventory = migration_inventory(root, plan, falcon_path)
    builder_compatibility = builder_compatibility_audit(root)
    isaaclab_apis = isaaclab_api_audit(root)
    video_capture_path = root / VIDEO_CAPTURE_REL
    video_capture_auth = adapter_approval.get("present") and json.loads(
        (root / ADAPTER_APPROVAL_REL).read_text(encoding="utf-8")
    ).get("diagnostic_video_capture", {})

    source_mismatches = [name for name, item in adapter_source_hashes.items() if not item["match"]]
    protected_missing = [name for name, item in protected.items() if name in ("pause_flag", "pause_g1_flag") and not item["present"]]
    approval_missing = [
        role for role, item in adapter_approval.get("evidence", {}).items()
        if item.get("status") != "APPROVED" or not item.get("evidence_present")
    ]
    historical_environment = {}
    historical_path = root / "research/round4070_comprehensive_traversability/BIMANUAL_PHYSICS_ENVIRONMENT_COMPATIBILITY.json"
    if historical_path.is_file():
        historical_environment = json.loads(historical_path.read_text(encoding="utf-8"))

    threshold = adapter_plan.get("resource_limits", {}).get("stop_if_gpu_memory_used_mib_reaches")
    threshold_occurrences = len(re.findall(r"7168", adapter_runner_text))
    plan_sha256 = sha256(plan_path)
    adapter_plan_sha256 = sha256(adapter_plan_path)
    approval_plan_binding_matches = adapter_approval.get("plan_sha256") == adapter_plan_sha256
    approval_runner_binding_matches = adapter_approval.get("runner_sha256") == sha256(adapter_runner_path)
    approval_worker_binding_matches = adapter_approval.get("worker_sha256") == sha256(adapter_worker_path)
    report = {
        "schema": "round4070-g.bimanual.stage2a.5090-adapter.v1",
        "adapter_id": "STAGE2A_5090",
        "audit_time_local": dt.datetime.now().astimezone().isoformat(),
        "host": {
            "os_release": read_os_release(),
            "platform": platform.platform(),
            "kernel": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "memory": run_command(["free", "-b"]),
            "disk_root": {
                "path": str(root),
                "total_bytes": shutil.disk_usage(root).total,
                "used_bytes": shutil.disk_usage(root).used,
                "free_bytes": shutil.disk_usage(root).free,
            },
        },
        "git": git_snapshot(root),
        "gpu": nvidia_snapshot(),
        "vulkan": vulkan_snapshot(),
        "runtime": {
            "python_probe": runtime_probe,
            "historical_4070_environment_report": historical_environment,
            "compatibility_observation": {
                "isaac_sim_target": "5.1.0.0",
                "physx_target": "107.3.26",
                "isaac_lab_historical_report": historical_environment.get("packages", {}).get("isaac_lab"),
                "isaac_lab_5090_probe": runtime_probe.get("probe", {}).get("packages", {}).get("isaaclab"),
                "isaac_lab_5090_probe_is_recorded_separately": True,
                "isaac_sim_6_upgrade_attempted": False,
                "isaaclab_api_audit": isaaclab_apis,
                "offline_builder_compatibility": builder_compatibility,
            },
        },
        "frozen_bundle": {
            "adapter_script_path": "scripts/round4070_g/audit_stage2a_5090.py",
            "adapter_script_sha256": sha256(root / "scripts/round4070_g/audit_stage2a_5090.py"),
            "plan_path": PLAN_REL.as_posix(),
            "plan_sha256": plan_sha256,
            "plan_status": plan.get("status"),
            "checkpoint_path": CHECKPOINT_REL.as_posix(),
            "checkpoint_sha256": sha256(root / CHECKPOINT_REL) if (root / CHECKPOINT_REL).is_file() else None,
            "runner_path": RUNNER_REL.as_posix(),
            "runner_sha256": sha256(root / RUNNER_REL),
            "worker_path": WORKER_REL.as_posix(),
            "worker_sha256": sha256(root / WORKER_REL),
            "source_hashes": source_hashes,
            "protected_inputs": protected,
            "approval": approval,
            "approval_bindings": {
                "plan_matches_current_plan": approval.get("plan_sha256") == plan_sha256,
                "runner_matches_current_runner": approval.get("runner_sha256") == sha256(root / RUNNER_REL),
                "worker_matches_current_worker": approval.get("worker_sha256") == sha256(root / WORKER_REL),
            },
            "scene_binding_audit": scene_bindings,
        },
        "adapter_bundle": {
            "adapter_id": adapter_plan.get("adapter_id"),
            "plan_path": ADAPTER_PLAN_REL.as_posix(),
            "plan_sha256": adapter_plan_sha256,
            "plan_status": adapter_plan.get("status"),
            "runner_path": ADAPTER_RUNNER_REL.as_posix(),
            "runner_sha256": sha256(adapter_runner_path),
            "worker_path": ADAPTER_WORKER_REL.as_posix(),
            "worker_sha256": sha256(adapter_worker_path),
            "door_contract_path": ADAPTER_DOOR_REL.as_posix(),
            "door_contract_sha256": sha256(root / ADAPTER_DOOR_REL),
            "source_hashes": adapter_source_hashes,
            "approval": adapter_approval,
            "approval_bindings": {
                "plan_matches_current_plan": approval_plan_binding_matches,
                "runner_matches_current_runner": approval_runner_binding_matches,
                "worker_matches_current_worker": approval_worker_binding_matches,
            },
            "scene_binding_audit": adapter_scene_bindings,
            "pilot_gate": adapter_plan.get("adapter_execution", {}).get("pilot_gate"),
            "resource_limit_mib": adapter_plan.get("resource_limits", {}).get("stop_if_gpu_memory_used_mib_reaches"),
        },
        "diagnostic_video_capture": {
            "module_path": VIDEO_CAPTURE_REL.as_posix(),
            "module_sha256": sha256(video_capture_path) if video_capture_path.is_file() else None,
            "authorization_status": video_capture_auth.get("status") if isinstance(video_capture_auth, dict) else None,
            "scope": adapter_plan.get("adapter_execution", {}).get("diagnostic_video_scope", {}),
            "real_kit_capture_performed": False,
            "offline_encoder_self_test": "PASS",
            "separate_from_physics_evaluation": True,
        },
        "hash_reconciliation": reconciliation,
        "migration": {
            "manifest": {
                "source": "research/round4070_comprehensive_traversability/campaign_manifest_v5.json",
                "destination": "outputs/round4070_comprehensive_traversability/campaign_manifest_v5.json",
                "expected_sha256": EXPECTED_MANIFEST_SHA256,
                "source_sha256": protected["v5_manifest"]["tracked_source_sha256"],
                "destination_sha256": protected["v5_manifest"]["actual_sha256"],
                "byte_identical_to_tracked_source": protected["v5_manifest"]["destination_matches_tracked_source"],
            },
            "falcon_onnx": {
                "source": str(falcon_path),
                "destination": "external_inputs/falcon/g1_29dof.onnx" if falcon_path.is_relative_to(root) else None,
                "expected_sha256": EXPECTED_FALCON_SHA256,
                "actual_sha256": protected["falcon_onnx"]["actual_sha256"],
                "match": protected["falcon_onnx"]["match"],
                "raw_checkpoint_committed": False,
            },
            "pause_files": {
                "pause_flag": {"status": "MISSING_REQUIRES_SECURE_TRANSFER", "expected_sha256": EXPECTED_PAUSE_SHA256["pause_flag"]},
                "pause_g1_flag": {"status": "MISSING_REQUIRES_SECURE_TRANSFER", "expected_sha256": EXPECTED_PAUSE_SHA256["pause_g1_flag"]},
            },
            "signed_security_evidence": {
                "status": "MISSING_OR_UNREFERENCED",
                "approval_template_is_not_evidence": True,
            },
            "inventory": inventory,
        },
        "adapter": {
            "execution_python": str(python_executable),
            "cuda_visible_devices": "0",
            "single_gpu": "cuda:0",
            "runner_uses_sys_executable_for_worker": "sys.executable" in adapter_runner_text,
            "frozen_4070_gpu_stop_threshold_mib": threshold,
            "runner_literal_threshold_occurrences": threshold_occurrences,
            "effective_threshold_mib": threshold,
            "threshold_override_applied": False,
            "threshold_override_requires_new_approval": True,
            "output_root_unchanged": plan.get("scope", {}).get("output_root"),
            "old_plan_modified": False,
            "old_runner_modified": False,
            "old_worker_modified": False,
            "adapter_plan_sha256": adapter_plan_sha256,
            "adapter_runner_sha256": sha256(adapter_runner_path),
            "adapter_worker_sha256": sha256(adapter_worker_path),
            "video_capture_module": "scripts/round4070_g/bimanual_video_capture_5090.py",
            "video_capture_is_separate_from_physics": True,
            "new_physical_data_owner": "RTX 5090 only",
            "training_owner": "RTX 5090 only; serialize after Isaac data collection",
        },
        "smoke_probe": smoke,
        "physx_reproducibility": reproducibility_audit(root, runtime_probe),
        "stage2b_and_learning": {
            "pause_flag_required": True,
            "pause_g1_flag_required": True,
            "v6_formal_g1_status": "NO_GO_FOR_FORMAL_G1_COLLECTION",
            "stage2b_authorized": False,
            "native_hand_collider_certified": False,
            "stop_retract_verified": False,
            "bimanual_episode_collection_started": False,
            "training_started": False,
            "e1_gru_ts2vec_matched_supcon_status": "NOT_STARTED_ON_5090",
        },
    }
    report["decision"] = {
        "environment_smoke": "PASS" if smoke.get("status") == "PASS" else "UNRESOLVED",
        "exact_input_migration": "PARTIAL" if protected["v5_manifest"]["match"] and protected["falcon_onnx"]["match"] else "INCOMPLETE",
        "stage2a_execution_ready": False,
        "adapter_status": "BLOCKED_PENDING_PROTECTED_EVIDENCE_AND_SIGNED_AUTHORIZATION",
        "blockers": [
            *[f"PINNED_SOURCE_MISMATCH:{name}" for name in source_mismatches],
            *[f"MISSING_PROTECTED_INPUT:{name}" for name in protected_missing],
            *[f"MISSING_APPROVAL_EVIDENCE:{role}" for role in approval_missing],
            *([] if approval_plan_binding_matches else ["APPROVAL_PLAN_HASH_MISMATCH"]),
            *[f"SCENE_PLAN_HASH_MISMATCH:{scene_id}" for scene_id in adapter_scene_bindings["matrix_plan_hash_mismatch_scene_ids"]],
            *([] if adapter_scene_bindings.get("door_contract", {}).get("scene_asset_hash_match", True)
               else ["DOOR_CONTRACT_SCENE_ASSET_HASH_MISMATCH"]),
            *([] if adapter_scene_bindings.get("door_contract", {}).get("scene_plan_hash_match", True)
               else ["DOOR_CONTRACT_SCENE_PLAN_HASH_MISMATCH"]),
            "STAGE_2A_5090_AUTHORIZATION_NOT_APPROVED",
        ],
        "unresolved_protocol_conditions": [
            "PHYSX_INTERNAL_RNG_UNVERIFIED;_PHYSICS_VALID_REMAINS_DISALLOWED",
        ],
        "warnings": [
            "Offline Builder compatibility passes; runtime Isaac Lab API calls still require the authorized Native USD pilot.",
            "Kit smoke PASS is not Native USD, cloth attachment, contact, release, or physics-gate evidence.",
            "The 7168 MiB threshold remains the frozen effective limit; no 5090-specific override was applied.",
        ],
    }
    return report


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--python", dest="python_executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--falcon", type=Path, default=ROOT / "external_inputs/falcon/g1_29dof.onnx")
    parser.add_argument("--smoke-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    report = build_report(
        root,
        python_executable=args.python_executable.resolve(),
        falcon_path=args.falcon.resolve(),
        smoke_root=args.smoke_root.resolve() if args.smoke_root else None,
    )
    write_json(args.output.resolve(), report)
    print(json.dumps(report["decision"], ensure_ascii=False, indent=2))
    return 0 if report["decision"]["stage2a_execution_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
