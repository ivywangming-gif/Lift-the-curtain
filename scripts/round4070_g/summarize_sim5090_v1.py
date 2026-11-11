"""Summarize actual evidence, retaining failed and mixed outcomes."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import time

from run_sim5090_v1 import OUTPUT, REPORT, ROOT, AUTHORIZATION, read, sha, write, physics_key


def summarize():
    protocols = {sha(p): read(p) for p in (OUTPUT / "protocols").glob("*.json")}
    import shutil
    source_archives = []
    for protocol_hash, protocol in protocols.items():
        for name, expected in protocol["source_sha256"].items():
            source = ROOT / "scripts/round4070_g" / name
            destination = OUTPUT / "source_snapshots" / expected / name
            if not destination.exists() and sha(source) == expected:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            source_archives.append({"protocol_sha256": protocol_hash, "file": name, "sha256": expected,
                                    "archived_exact_bytes": destination.is_file() and sha(destination) == expected})
    runs = []
    groups = defaultdict(list)
    peaks = {"gpu_mib": 0., "rss_mib": 0.}
    raw_index = []
    for invocation in sorted((OUTPUT / "runs").glob("*/invocation.json")):
        root = invocation.parent
        summary = read(root / "summary.json") if (root / "summary.json").is_file() else {}
        resources = read(root / "supervisor_resources.json") if (root / "supervisor_resources.json").is_file() else []
        for sample in resources:
            for key in peaks:
                peaks[key] = max(peaks[key], sample.get(key, 0.))
        failed = [key for key, value in {**summary.get("physics_checks", {}), **summary.get("door_checks", {})}.items() if not value]
        row = {"run_id": root.name, "scene_id": summary.get("scene_id"), "seed": summary.get("seed"),
               "protocol_sha256": summary.get("protocol_sha256"),
               "status": summary.get("new_protocol_status", "INTERRUPTED_WITHOUT_SUMMARY"),
               "native_usd_reopened": summary.get("usd_saved_and_reopened", False),
               "duration_s": summary.get("duration_actual_s", 0.),
               "failed_checks": failed, "failure_reason": summary.get("failure_reason"),
               "summary": str(root.relative_to(ROOT) / "summary.json")}
        runs.append(row)
        if row["scene_id"] and row["protocol_sha256"] in protocols:
            import hashlib, json
            key = hashlib.sha256(json.dumps(physics_key(protocols[row["protocol_sha256"]]), sort_keys=True).encode()).hexdigest()[:12]
            groups[(key, row["scene_id"])].append(row)
        for path in sorted(root.iterdir()):
            if path.is_file() and not path.name.endswith(".tmp"):
                raw_index.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)})
    scene_results = []
    for (version, scene), rows in sorted(groups.items()):
        passed = [r for r in rows if r["status"] == "RUN_CHECKS_PASS"]
        failed = [r for r in rows if r["status"] != "RUN_CHECKS_PASS"]
        seeds = sorted({r["seed"] for r in passed})
        status = "MIXED_OR_FAILED" if failed else "PHYSICS_STABLE_V1" if len(seeds) == 3 else "SINGLE_CONDITION_CHECKS_PASS"
        scene_results.append({"physics_version": version, "scene_id": scene, "status": status,
                              "latest_run_utc": max(r["run_id"].rsplit("_", 1)[-1] for r in rows),
                              "successful_initial_condition_seeds": seeds, "pass_count": len(passed), "fail_count": len(failed)})
    latest_scenes = [max((r for r in scene_results if r["scene_id"] == scene), key=lambda r: r["latest_run_utc"])
                     for scene in sorted({r["scene_id"] for r in scene_results})]
    version_results = []
    for version in sorted({r["physics_version"] for r in scene_results}):
        scenes = [r for r in scene_results if r["physics_version"] == version]
        version_results.append({"physics_version": version, "scenes_attempted": len(scenes),
            "scene_status_counts": dict(Counter(r["status"] for r in scenes)),
            "completed_pass_runs": sum(r["pass_count"] for r in scenes),
            "failed_runs": sum(r["fail_count"] for r in scenes)})
    g1 = []
    import numpy as np
    for root in sorted((OUTPUT / "g1_safety").glob("attempt*")):
        if not root.is_dir():
            continue
        path = root / "summary.json"
        g1.append({"path": path.relative_to(ROOT).as_posix(), **(
            read(path) if path.is_file() else {"status": "INTERRUPTED_WITHOUT_SUMMARY", "formal_episodes": 0})})
        history = root / "synchronized_bilateral_diagnostic.npz"
        if history.exists():
            with np.load(history, allow_pickle=False) as arrays:
                g1[-1]["recorded_npz_control_steps"] = int(arrays["q"].shape[0])
    video = []
    for path in sorted((OUTPUT / "videos").glob("*/video_quality.json")):
        video.append({"path": path.relative_to(ROOT).as_posix(), **read(path)})
    stage_peaks = {"physics_only": peaks, "g1_diagnostics": {"gpu_mib": 0., "rss_mib": 0.},
                   "video_replay": {"gpu_mib": 0., "rss_mib": 0.}}
    for path in (OUTPUT / "g1_safety").glob("*/resource_telemetry.json"):
        for sample in read(path):
            for key in stage_peaks["g1_diagnostics"]:
                stage_peaks["g1_diagnostics"][key] = max(stage_peaks["g1_diagnostics"][key], sample.get(key, 0.))
    for recording in video:
        for sample in recording.get("resource_samples", []):
            for key in stage_peaks["video_replay"]:
                stage_peaks["video_replay"][key] = max(stage_peaks["video_replay"][key], sample.get(key, 0.))
    for directory in (OUTPUT / "g1_safety", OUTPUT / "videos", OUTPUT / "protocols", OUTPUT / "source_snapshots"):
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not path.name.endswith(".tmp"):
                raw_index.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)})
    asset_source = Path("/home/ivy/Lift-the-curtain/assets/generated")
    destination = ROOT / "external_inputs/g1_5090_generated"
    assets = [{"source": str(p), "destination": str(destination / p.relative_to(asset_source)),
               "sha256": sha(p), "copy_sha256": sha(destination / p.relative_to(asset_source))}
              for p in sorted(asset_source.rglob("*.usd"))]
    report = {
        "schema": "round4070-g.sim5090.actual-results.v1", "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "owner_authorization": AUTHORIZATION, "launch_count": len(runs),
        "run_status_counts": dict(Counter(r["status"] for r in runs)),
        "runs_with_recorded_physics_time": sum(r["duration_s"] > 0. for r in runs),
        "recorded_physics_time_s": sum(r["duration_s"] for r in runs),
        "unique_scenes_attempted": len({r["scene_id"] for r in runs if r["scene_id"]}),
        "native_usd_reopened_runs": sum(r["native_usd_reopened"] for r in runs),
        "resource_peaks": peaks, "scene_results_by_physics_version": scene_results,
        "latest_scene_results": latest_scenes,
        "latest_scene_status_counts": dict(Counter(r["status"] for r in latest_scenes)),
        "physics_version_totals": version_results,
        "resource_peaks_by_stage": stage_peaks,
        "resource_sampling_note": "Supervisor sampled GPU/process-tree RSS once per second; subsecond peaks are not established",
        "latest_queue": read(OUTPUT / "state.json") if (OUTPUT / "state.json").exists() else None,
        "g1_diagnostics": g1, "videos": video, "verified_local_g1_asset_copies": assets,
        "g1_diagnostic_launch_count": len(g1),
        "g1_recorded_control_physics_steps": sum(r.get("recorded_npz_control_steps", 0) for r in g1),
        "g1_successful_force_triggered_profiles": [r["path"] for r in g1 if r.get("bounded_obstacle_profile_pass")],
        "g1_scene_combination_attempts": [r["path"] for r in g1 if r.get("synchronized_scene_diagnostic")],
        "valid_bimanual_episodes": 0, "method_comparison": "NOT_TRAINED_NO_VALID_LABELED_BIMANUAL_EPISODES",
        "formal_domain_randomized_g1_episodes": 0,
        "method_status": {name: "NOT_RUN_NO_VALID_LABELED_BIMANUAL_DATA" for name in (
            "M0_frozen_E1_BI", "M1_GRU", "M2_TS2Vec_CNN", "M3_GRU_TS2Vec", "M4_M3_MatchedSupCon",
            "M5_M2_MatchedSupCon", "M6_OrdinarySupCon")},
        "most_promising_two_methods": "UNDETERMINED_NO_COMPARABLE_RESULTS",
        "frozen_records_modified": False,
        "migration_pending": ["Two original Windows PAUSE files and historical safety evidence",
                              "Historical raw trials/NPZ and any additional learning checkpoints not already transferred"],
        "migration_scope_note": "No old record is synthesized. Pending historical files do not block this owner-authorized independent software protocol.",
        "source_archives": source_archives,
        "limitations": ["Initial-condition seeds are not internal PhysX RNG seeds",
            "All scene materials remain uncalibrated proxies",
            "Sampled 50Hz penetration evidence does not prove continuous-time collision safety",
            "G1 motion diagnostics do not admit obstacle data or traversability labels",
            "Historical Windows PAUSE evidence still missing; not a prerequisite of this independent software protocol"],
        "runs": runs,
        "resume_commands": [
            "/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_v1.py --scenes all --seeds 1",
            "/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u scripts/round4070_g/run_sim5090_v1.py --scenes all --seeds 3"],
    }
    write(OUTPUT / "raw_evidence_sha256.json", raw_index)
    report["raw_evidence_index"] = {"path": (OUTPUT / "raw_evidence_sha256.json").relative_to(ROOT).as_posix(),
                                    "sha256": sha(OUTPUT / "raw_evidence_sha256.json"), "files": len(raw_index)}
    write(REPORT / "SIM5090_ACTUAL_RESULTS_20261111.json", report)
    print({key: report[key] for key in ("launch_count", "run_status_counts", "unique_scenes_attempted", "native_usd_reopened_runs", "resource_peaks")})
    return report


if __name__ == "__main__":
    summarize()
