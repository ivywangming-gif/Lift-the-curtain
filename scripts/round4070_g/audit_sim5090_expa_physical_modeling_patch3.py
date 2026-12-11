"""Read-only evidence analysis for the physical-model engineering revision.

Writes derived artifacts to PATCH3; never edits trials, labels, or checkpoints.
"""
from __future__ import annotations

import csv
import hashlib
import json
import datetime
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/round4070_g")]
BASE = ROOT / "outputs/round4070_comprehensive_traversability"
RUNS = BASE / "sim5090_skills_v1/ordinary_skills_queue"
FINAL = BASE / "sim5090_core_v1/core_v4/experiment_a/final_r5/r2m_final_v1"
OUT = FINAL / "PHYSICAL_MODELING_INFRA_PATCH3_20261211"
REPORT = ROOT / "research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/physical_modeling_patch3_20261211"
PAIR = {
    "S1": "r2m_expa_physical_modeling_infra_patch3_train_S1_ccf83553c612682ccbdd_pbaa6d484ab4f",
    "S6": "r2m_expa_physical_modeling_infra_patch3_train_S6_025b3b12b144a12d31aa_p384094962008",
}
ONLINE = "r2m_deploy_online_smoke_S6_3fc9d933ac5ceb6796f4"


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write(p, value):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def csv_write(p, rows):
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def chunks(run, directory):
    index = read(run / directory / "index.json")
    zs = []
    for c in index["chunks"]:
        p = Path(c["path"])
        if sha(p) != c["sha256"]:
            raise ValueError("RAW_HASH_MISMATCH:" + str(p))
        with np.load(p, allow_pickle=False) as z:
            zs.append({k: z[k].copy() for k in z.files})
    return {k: np.concatenate([z[k] for z in zs]) for k in zs[0]}


def rotation(q):
    from physics_scene_builder import rotation as convert
    return convert(q)


def collider_bounds(run, standing):
    inventory = read(run / "native_body_inventory.json")
    names = read(run / "native_contract.json")["body_names"]
    result = {}
    for side in ("left", "right"):
        points = []
        for body in inventory["bodies"]:
            if body["body_name"] not in (side + "_rubber_hand", side + "_wrist_yaw_link", side + "_wrist_pitch_link", side + "_elbow_link"):
                continue
            at = names.index(body["body_name"])
            for shape in body["colliders"]:
                lo, hi = np.array(shape["aabb_local_min"]), np.array(shape["aabb_local_max"])
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                # Property-query bounds are rigid-body-local. They bound the
                # cooked shape; they are not a replacement collision surface.
                for i in range(len(standing["time_s"])):
                    if len(points) <= i:
                        points.append([])
                    world = corners @ rotation(standing["body_quat"][i, at]).T + standing["body_pos"][i, at]
                    points[i].append(float(world[:, 0].max()))
        result[side] = np.array([max(v) for v in points])
    return result


def analyze_robot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 2, figsize=(13, 13), sharex=True)
    metrics = {}
    timeline = []
    loaded = {}
    for scene, eid in PAIR.items():
        run = RUNS / eid
        with np.load(run / "standing_trace.npz") as z:
            st = {k: z[k].copy() for k in z.files}
        raw = chunks(run, "proprio_200hz")
        if not np.array_equal(raw["time"], st["time_s"]):
            raise ValueError("STANDING_RAW_TIME_MISMATCH")
        raw = {k: v[:, 0] if v.ndim > 1 and v.shape[1] == 1 else v for k, v in raw.items()}
        t = st["time_s"]
        root = st["root"]
        reference_rate = np.diff(st["upper_reference"], axis=0) / .005
        retract = int(np.flatnonzero(st["phase"] == "retract")[0])
        native = read(run / "native_contract.json")
        # The raw recording is in official policy order; standing geometry is
        # separately indexed by the persisted native body inventory.
        foot_dx = st["feet"][:, :, 0] - st["feet"][retract:retract + 1, :, 0]
        speed = np.linalg.norm(root[:, 7:10], axis=1)
        post = np.arange(len(t)) >= retract
        peak = int(np.argmax(np.where(post, speed, -np.inf)))
        delta = np.linalg.norm(root[:, :2] - root[retract, :2], axis=1)
        first = np.flatnonzero(post & (delta > .01))
        clearance = collider_bounds(run, st)
        metrics[scene] = dict(
            episode=eid, explicit_steps=len(t), raw_dt_s=float(np.median(np.diff(t))),
            retract_start_s=float(t[retract]), retract_reference_jump_rad=float(np.max(np.abs(st["upper_reference"][retract] - st["upper_reference"][retract - 1]))),
            max_reference_rate_rad_s=float(np.abs(reference_rate).max()),
            negative_base_velocity_sent=bool(np.any(st["command"][:, 0] < 0)),
            any_walk_command=bool(st["walk"].max() > 0),
            root_max_post_retract_displacement_m=float(delta[post].max()),
            root_peak_post_retract_speed_mps=float(speed[peak]), root_peak_time_s=float(t[peak]),
            first_post_retract_displacement_over_10mm_s=float(t[first[0]]) if len(first) else None,
            max_foot_x_change_m=np.abs(foot_dx[post]).max(axis=0).tolist(),
            foot_origin_max_vertical_change_m=np.abs(st["feet"][post, :, 2] - st["feet"][retract, :, 2]).max(axis=0).tolist(),
            max_tilt_rad=float(st["tilt"].max()),
            full_return=read(run / "ordinary_skill_result.json")["acceptance"]["full_return"],
            phase_transitions=[dict(time_s=float(t[i]), phase=str(st["phase"][i])) for i in np.r_[0, np.flatnonzero(st["phase"][1:] != st["phase"][:-1]) + 1]],
            raw_effort_source="Saved native applied torque (diagnostic); model effort uses versioned computable PD proxy",
            foot_contact_and_com="Not directly recorded; foot link trajectory is not a contact sensor or a mass-weighted CoM",
        )
        loaded[scene] = (st, raw)
        for i in np.flatnonzero((t >= 13.5) & (t <= 19.0)):
            timeline.append(dict(scene=scene, episode=eid, time_s=float(t[i]), phase=str(st["phase"][i]),
                root_x_m=float(root[i, 0]), root_z_m=float(root[i, 2]), root_vx_mps=float(root[i, 7]),
                tilt_rad=float(st["tilt"][i]), command_vx_mps=float(st["command"][i, 0]), walk=float(st["walk"][i]),
                left_tip_depth_m=float(st["tip"][i, 0, 0] - .72), right_tip_depth_m=float(st["tip"][i, 1, 0] - .72),
                left_wrist_forearm_outer_bound_wall_gap_m=float(.78 - clearance["left"][i]) if scene == "S6" else None,
                right_wrist_forearm_outer_bound_wall_gap_m=float(.78 - clearance["right"][i]) if scene == "S6" else None,
                left_foot_x_m=float(st["feet"][i, 0, 0]), right_foot_x_m=float(st["feet"][i, 1, 0]),
                joint_tracking_rms_rad=float(np.sqrt(np.mean((raw["q_cmd"][i] - raw["q"][i]) ** 2))),
                max_native_effort_nm=float(np.abs(raw["effort"][i]).max()),
                max_actor_output=float(np.abs(raw["action"][i]).max())))
        label = scene + (" no wall" if scene == "S1" else " 6cm wall")
        ax[0, 0].plot(t, 1000 * (root[:, 0] - root[retract, 0]), label=label)
        ax[0, 1].plot(t, root[:, 7], label=label)
        for h in range(2):
            ax[1, 0].plot(t, 1000 * (st["tip"][:, h, 0] - .72), label=f"{scene} {'LR'[h]}")
            ax[1, 1].plot(t, 1000 * foot_dx[:, h], label=f"{scene} {'LR'[h]}")
        ax[2, 0].plot(t, np.sqrt(np.mean((raw["q_cmd"] - raw["q"]) ** 2, axis=1)), label=label)
        ax[2, 1].plot(t, np.abs(raw["effort"]).max(axis=1), label=label)
        ax[3, 0].plot(t, np.abs(raw["action"]).max(axis=1), label=label)
        ax[3, 1].plot(t[1:], np.abs(reference_rate).max(axis=1), label=label)
    st1, raw1 = loaded["S1"]
    st6, raw6 = loaded["S6"]
    initial1 = np.load(RUNS / PAIR["S1"] / "cloth_initial_state.npz")
    initial6 = np.load(RUNS / PAIR["S6"] / "cloth_initial_state.npz")
    metrics["pair_quality"] = dict(
        root_initial_bit_exact=bool(np.array_equal(st1["root"][0], st6["root"][0])),
        cloth_initial_bit_exact=bool(np.array_equal(initial1["positions"], initial6["positions"])),
        reference_max_difference_rad=float(np.abs(st1["upper_reference"] - st6["upper_reference"]).max()),
        applied_references_bit_exact=False,
        caveat="Same intended path/cutoff, but feedback-governed references differ; not an exact open-loop command replay.")
    titles = ["Pelvis X from retract start [mm]", "Native pelvis Vx [m/s]", "Fixed-tip depth [mm]", "Foot link X from retract start [mm]", "All-joint target error RMS [rad]", "Max native applied torque [Nm]", "Max absolute FALCON output", "Max reference rate [rad/s]"]
    for a, title in zip(ax.flat, titles):
        a.set_title(title); a.set_xlim(13.5, 19); a.grid(alpha=.25); a.legend(fontsize=8)
        a.axvline(metrics["S6"]["retract_start_s"], color="gray", linestyle="--")
    ax[3, 0].set_xlabel("Simulation time [s]"); ax[3, 1].set_xlabel("Simulation time [s]")
    fig.suptitle("Actual 200Hz matched engineering runs; fixed-time retract, NO R2-M")
    fig.tight_layout(); fig.savefig(REPORT / "S6_RETRACT_MATCHED_DYNAMICS.png", dpi=150); plt.close(fig)
    csv_write(REPORT / "S6_RETRACT_MATCHED_TRACE.csv", timeline)
    metrics["online_saved_event"] = read(RUNS / ONLINE / "online_decision_trace.json")["committed_decision"]
    write(REPORT / "S6_MATCHED_DYNAMICS.json", metrics)
    return metrics


def inputs():
    from sim5090_core_v4_dataset import load_chunks, causal_history
    from sim5090_core_v4_online import CausalFeatureStream
    from sim5090_r2m_sensor_stream import FeatureStream
    from sim5090_falcon_foundation import ArmKinematics
    checks = []
    for eid in (PAIR["S1"], PAIR["S6"], ONLINE,
                'r2m_expa_physical_modeling_infra_patch3_S1_offsets_40f2e0f6f6b2e453',
                'r2m_expa_physical_modeling_infra_patch3_S6_offsets_5d918d1be68ebd9b'):
        run = RUNS / eid
        idx, raw, _ = load_chunks(run, "legal_proprio_200hz")
        config = read(run / "run_config.json")
        protocol = read(config["standing_protocol"])
        kin = ArmKinematics(read(config["foundation_bank"])["urdf"])
        meta = causal_history(dict(run=str(run)), OUT / "audit_histories")
        with np.load(meta["observations_path"]) as z:
            names = z["feature_names"].tolist(); groups = z["feature_groups"].tolist()
            offline = z["observations"].copy(); times = z["timestamps"].copy()
        def replay(sensor=False, mutate=False):
            stream = CausalFeatureStream(names, groups, idx["joint_names"], kin, protocol)
            if sensor:
                spec = protocol["core_online_controller"]["sensor_stream"]
                stream = FeatureStream(stream, spec, idx["joint_names"], kin, protocol)
            values, timestamps = [], []
            for j in np.flatnonzero((raw["step"] <= meta["cutoff_step"]) & np.isin(raw["phase"], ["ADVANCE", "HOLD"])):
                row = {k: v[j] for k, v in raw.items()}
                if mutate:
                    row.update(wall_gap_m=999., root_truth=np.zeros(13), cloth_nodes=np.full((825, 3), 999.), label="WRONG", contact_truth=999.)
                x = stream.observe(row)
                if x is not None:
                    values.append(x); timestamps.append(float(row["time"]))
            return np.asarray(values), np.asarray(timestamps)
        actual, t = replay()
        basic = np.array_equal(actual, offline) and np.array_equal(t, times)
        if not basic:
            raise ValueError("RAW_ONLINE_OFFLINE_FEATURE_MISMATCH:" + eid)
        extra = {}
        if eid == ONLINE:
            sensed, sensed_t = replay(True)
            with np.load(run / "r5_actual_online_inputs.npz") as z:
                saved, saved_t = z["observations"], z["timestamps"]
                # Saved online inputs cease when the decision triggers retract.
                n = len(saved)
                extra = dict(sensor_replay_saved_prefix_bit_exact=bool(np.array_equal(sensed[:n], saved)),
                    sensor_timestamps_bit_exact=bool(np.array_equal(sensed_t[:n], saved_t)),
                    sensor_reinstantiation_bit_exact=bool(np.array_equal(sensed, replay(True)[0])),
                    privileged_field_mutation_no_feature_effect=bool(np.array_equal(sensed, replay(True, True)[0])),
                    online_samples=n, raw_rebuilt_samples=len(sensed))
            if not all(extra[k] for k in extra if isinstance(extra[k], bool)):
                raise ValueError("SENSOR_PREFIX_PARITY_FAILED:" + str(extra))
        checks.append(dict(episode=eid, channels=len(names), samples=len(t), raw_to_online_20hz_bit_exact=basic, **extra))
    write(REPORT / "ACTUAL_INPUT_INTERFACE_AUDIT.json", dict(checks=checks,
        limit="Input replay and state reinitialization verified; this does not prove every inherited motion branch is privilege-free.",
        raw_effort="native applied torque in unadapted export", deployed_effort="computable PD proxy in versioned SensorStream; never pool with unadapted export"))
    return checks


def minimal():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for p in sorted(OUT.glob("MINIMAL_NATIVE*/SUMMARY.json")):
        s = read(p); reg = read(p.parent / "REGISTRATION.json")
        s = {k.replace('wall6_', 'wall_'): v for k, v in s.items()}
        csv_path = p.parent / "paired_probe_telemetry.csv"
        data = np.genfromtxt(csv_path, delimiter=",", names=True)
        data.dtype.names = tuple(k.replace('wall6_', 'wall_') for k in data.dtype.names)
        explicit_steps = int(data["step"][-1])
        probe_speed = reg.get("probe_initial_speed_mps", s.get("probe_initial_speed_mps", .05))
        probe_gap = reg.get("probe_initial_front_gap_m", .03)
        rows.append(dict(run=p.parent.name, wall_gap_m=s["wall_builder"]["wall_gap_m"], explicit_steps=explicit_steps,
            physics_dt_s=s.get('physics_dt_s', .005),
            legacy_summary_steps=s["native_steps"], reset_callback_count=s.get("reset_physics_callback_count"),
            initial_probe_speed_mps=probe_speed, initial_probe_front_gap_m=probe_gap,
            explicit_rest_offset_m=reg.get("explicit_surface_rest_offset_m"),
            no_wall_activation_speed_mps=s["no_wall_initial_max_node_speed_mps"], wall_activation_speed_mps=s["wall_initial_max_node_speed_mps"],
            no_wall_probe_final_vx_mps=s["no_wall_probe_final_speed_x_mps"], wall_probe_final_vx_mps=s["wall_probe_final_speed_x_mps"],
            max_wall_node_speed_mps=float(data["wall_cloth_max_node_speed_mps"].max()),
            min_wall_surface_gap_m=float(data["wall_cloth_to_wall_surface_gap_m"].min()),
            max_stretch=float(data["wall_max_neighbor_stretch"].max()), max_attachment_drift_m=float(data["wall_max_attachment_drift_m"].max()),
            summary_sha256=sha(p), formal_eligible=False))
        if "INITIAL_AUDIT" in p.parent.name or "PARAMETER_AUDIT" in p.parent.name or p.parent.name.endswith("RETRY03") or "NO_CONTACT" in p.parent.name or 'MOVING_EXPLICIT' in p.parent.name:
            label = f"wall {s['wall_builder']['wall_gap_m'] * 100:.0f}cm " + ("far/static probe" if probe_speed == 0 else "moving probe")
            if reg.get("explicit_surface_rest_offset_m") is not None: label += f" explicit offsets dt={s.get('physics_dt_s', .005)}"
            ax[0].plot(data["time_s"], data["wall_probe_vx_mps"], label=label)
            ax[1].plot(data["time_s"], data["wall_cloth_max_node_speed_mps"], label=label)
            ax[2].plot(data["time_s"], data["wall_cloth_to_wall_surface_gap_m"] * 1000, label=label)
    for a, title in zip(ax, ("Native rigid probe Vx [m/s]", "Maximum cloth node speed [m/s]", "Minimum geometric wall clearance [mm]")):
        a.set_title(title); a.set_xlabel("Explicit time after activation [s]"); a.grid(alpha=.25); a.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(REPORT / "MINIMAL_NATIVE_MATCHED_RESPONSE.png", dpi=150); plt.close(fig)
    csv_write(REPORT / "MINIMAL_NATIVE_RUNS.csv", rows)
    sensitivity = [r for r in rows if 'MOVING_EXPLICIT' in r['run']]
    if len(sensitivity) == 2:
        write(REPORT/'TIMESTEP_SENSITIVITY.json', dict(runs=sensitivity,
            no_wall_final_probe_vx_abs_difference_mps=abs(sensitivity[0]['no_wall_probe_final_vx_mps']-sensitivity[1]['no_wall_probe_final_vx_mps']),
            wall_final_probe_vx_abs_difference_mps=abs(sensitivity[0]['wall_probe_final_vx_mps']-sensitivity[1]['wall_probe_final_vx_mps']),
            limit='One 2cm-wall passive-probe pair at each dt; not a G1 convergence study or material calibration'))
    write(REPORT / "SUPPLEMENTAL_ENGINEERING_LEDGER.json", dict(runs=rows,
        explicit_physics_steps=sum(r["explicit_steps"] for r in rows),
        central_ledger_not_reset=True, central_native_used=read(BASE / "sim5090_skills_v1/ORDINARY_SKILLS_CHECKPOINT.json")["native_invocations_used"],
        standalone_native_runs_accounted_separately=len(rows),
        correction="RETRY02 summary native_steps=601 is an off-by-one report bug; CSV step0..600 proves 600 explicit advances. Raw summary preserved.",
        failures=[dict(path=str(p), sha256=sha(p), **read(p)) for p in sorted([
            *OUT.glob("MINIMAL_NATIVE*/FAILURE.json"),
            *(FINAL/'PHYSICAL_MODELING_PATCH3_20261211').glob("MINIMAL_NATIVE*/FAILURE.json")])]))
    return rows


def registered_runs():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    state = read(BASE / 'sim5090_skills_v1/ORDINARY_SKILLS_CHECKPOINT.json')
    ledger = {row['id']: row for row in state.get('completed', [])}
    rows, geometry, hashes = [], [], []
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    seen = set()
    for registration in sorted(OUT.glob('REGISTRATION_*.json')):
        for item in read(registration)['tasks']:
            eid = item['id']
            if eid in seen:
                continue
            seen.add(eid)
            run = Path(item['run'])
            result_path = run / 'ordinary_skill_result.json'
            result = read(result_path) if result_path.exists() else {}
            summary = read(run/'summary.json') if (run/'summary.json').exists() else {}
            entry = ledger.get(eid, {})
            protocol_sha = sha(item['protocol'])
            row = dict(episode=eid, group=read(registration)['group'],
                scene=item.get('scene_family'), raw_path=str(run),
                registered_protocol_sha256=item.get('protocol_sha256'),
                actual_immutable_protocol_sha256=protocol_sha,
                registration_protocol_hash_matches=item.get('protocol_sha256') == protocol_sha,
                native_steps=result.get('native_steps', entry.get('native_physics_steps', 0)),
                ledger_status=entry.get('status', 'NOT_COMPLETED'),
                ledger_reason=entry.get('reason'), physical_error=result.get('physical_error'),
                technical_error=result.get('technical_error'),
                full_return=result.get('acceptance', {}).get('full_return'),
                ordinary_probe=result.get('acceptance', {}).get('ordinary_probe'),
                post_retract_displacement_m=None, post_retract_peak_speed_mps=None,
                max_left_tip_depth_m=None, max_right_tip_depth_m=None,
                max_recorded_cloth_node_speed_mps=None, max_recorded_cloth_stretch=None,
                max_recorded_attachment_drift_m=None,
                sampled_gpu_peak_mib=summary.get('resource_peak',{}).get('gpu_mib'),
                sampled_rss_peak_mib=summary.get('resource_peak',{}).get('rss_mib'),
                formal_eligible=False)
            guard_index = run / 'cloth_guard_200hz/index.json'
            if guard_index.exists():
                guard = chunks(run, 'cloth_guard_200hz')
                row['max_recorded_cloth_node_speed_mps'] = float(np.max(guard['speed_mps']))
                row['max_recorded_cloth_stretch'] = float(np.max(guard['stretch']))
                row['max_recorded_attachment_drift_m'] = max(
                    float(np.max(guard['drift_top_m'])), float(np.max(guard['drift_other_m'])))
            if (run / 'standing_trace.npz').exists():
                with np.load(run / 'standing_trace.npz', allow_pickle=False) as z:
                    t, root = z['time_s'], z['root']
                    retract = np.flatnonzero(z['phase'] == 'retract')
                    row.update(max_left_tip_depth_m=float(z['tip'][:, 0, 0].max()-.72),
                               max_right_tip_depth_m=float(z['tip'][:, 1, 0].max()-.72))
                    if len(retract):
                        j = int(retract[0])
                        dx = root[j:, :2] - root[j, :2]
                        row.update(post_retract_displacement_m=float(np.linalg.norm(dx, axis=1).max()),
                            post_retract_peak_speed_mps=float(np.linalg.norm(root[j:, 7:10], axis=1).max()))
                    if row['group'] in ('retract', 'offsets') and row['scene'] in ('S1', 'S6'):
                        label = row['scene'] + ' ' + row['group']
                        ax[0, 0].plot(t, (root[:, 0]-root[0, 0])*1000, label=label)
                        ax[0, 1].plot(t, root[:, 7], label=label)
                        ax[1, 0].plot(t, (z['tip'][:, 0, 0]-.72)*1000, label=label+' L')
                        ax[1, 1].plot(t, (z['tip'][:, 1, 0]-.72)*1000, label=label+' R')
            rows.append(row)
            audit_path = run / 'S4_CLOTH_INITIALIZATION_AUDIT.json'
            if audit_path.exists():
                audit = read(audit_path)
                geometry.append(dict(episode=eid, audit=str(audit_path),
                    audit_sha256=sha(audit_path), initialization=audit,
                    material_readback=str(run/'core_native_material_readback.json'),
                    solver_readback=str(run/'solver_parameter_readback.json')))
            for name in ('run_config.json', 'effective_scene.json', 'standing_trace.npz',
                         'ordinary_skill_result.json', 'native_contract.json',
                         'native_body_inventory.json', 'proprio_200hz/index.json',
                         'legal_proprio_200hz/index.json', 'cloth_initial_state.npz'):
                path = run / name
                if path.exists():
                    hashes.append(dict(path=str(path), sha256=sha(path)))
    for a, title in zip(ax.flat, ('Pelvis X from initial [mm]', 'Pelvis Vx [m/s]', 'Left fixed-tip depth [mm]', 'Right fixed-tip depth [mm]')):
        a.set_title(title); a.set_xlim(13.5, 19); a.grid(alpha=.25); a.legend(fontsize=7)
    fig.suptitle('Same intended fixed-time retract; automatic versus explicit cloth offsets')
    fig.tight_layout(); fig.savefig(REPORT/'OFFSET_G1_MATCHED_DYNAMICS.png', dpi=150); plt.close(fig)
    csv_write(REPORT/'ENGINEERING_RUN_RESULTS.csv', rows)
    write(REPORT/'ACTUAL_GEOMETRY_AND_PARAMETER_READBACK.json', geometry)
    write(REPORT/'RAW_EVIDENCE_HASHES.json', hashes)
    write(REPORT/'ENGINEERING_RUN_ACCOUNTING.json', dict(
        registered_jobs=len(rows), positive_step_runs=sum(r['native_steps'] > 0 for r in rows),
        explicit_g1_steps=sum(r['native_steps'] for r in rows),
        zero_step_jobs=[r for r in rows if r['native_steps'] == 0],
        inherited_parent_protocol_hash_ids=[r['episode'] for r in rows if not r['registration_protocol_hash_matches']],
        unfinished_jobs=[r for r in rows if r['ledger_status'] == 'NOT_COMPLETED'],
        central_native_used=state['native_invocations_used'],
        central_ledger_not_reset=True, formal_collection=False, training=False))
    return rows


def observability():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reg_path = OUT/'REGISTRATION_OFFSETS_FULL.json'
    if not reg_path.exists():
        return
    rows = []
    fig, ax = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    events = []
    for item in read(reg_path)['tasks']:
        run = Path(item['run'])
        if not (run/'ordinary_skill_result.json').exists():
            continue
        raw = chunks(run, 'proprio_200hz')
        raw = {k: v[:, 0] if v.ndim > 1 and v.shape[1] == 1 else v for k, v in raw.items()}
        with np.load(run/'standing_trace.npz') as z:
            t = z['time_s']; phase = z['phase']; tip = z['tip']; root = z['root']
            names = read(run/'native_contract.json')['joint_names']
            scene = item['scene_family']
            joint_indices = [[i for i, n in enumerate(names) if n.startswith(side+'_') and any(j in n for j in ('shoulder', 'elbow', 'wrist'))] for side in ('left','right')]
            e = np.column_stack([np.sqrt(np.mean((raw['q_cmd'][:, ids]-raw['q'][:, ids])**2, axis=1)) for ids in joint_indices])
            torque = np.column_stack([np.max(np.abs(raw['effort'][:, ids]), axis=1) for ids in joint_indices])
            for i in np.flatnonzero((t >= 13.5) & (t <= 20)):
                rows.append(dict(episode=item['id'], scene=scene, time_s=float(t[i]), phase=str(phase[i]),
                    left_depth_m=float(tip[i,0,0]-.72), right_depth_m=float(tip[i,1,0]-.72),
                    left_tracking_rms_rad=float(e[i,0]), right_tracking_rms_rad=float(e[i,1]),
                    left_native_max_torque_nm=float(torque[i,0]), right_native_max_torque_nm=float(torque[i,1]),
                    root_x_m=float(root[i,0]), reference_source='same intended path; independent legal feedback governor'))
            for h in (0,1):
                ax[0,h].plot(t, (tip[:,h,0]-.72)*1000, label=scene)
                ax[1,h].plot(t, e[:,h], label=scene)
                ax[2,h].plot(t, torque[:,h], label=scene)
            result = read(run/'core_trial_result.json')
            events.append(dict(episode=item['id'], source_sha256=sha(run/'core_trial_result.json'),
                core_result=result, caution='Per-arm HOLD is a legal response event, not a certified collision-onset timestamp or traversability label'))
    if not rows:
        plt.close(fig); return
    for i, label in enumerate(('Fixed-tip depth [mm]', 'Arm tracking error RMS [rad]', 'Max native arm torque [Nm]')):
        for h in (0,1):
            ax[i,h].set_title(('Left ' if h == 0 else 'Right ')+label)
            ax[i,h].set_xlim(13.5,20); ax[i,h].grid(alpha=.25); ax[i,h].legend()
    fig.suptitle('Actual matched engineering histories; phases may differ after response, no classification scoring')
    fig.tight_layout(); fig.savefig(REPORT/'MATCHED_PHYSICAL_OBSERVABILITY.png', dpi=150); plt.close(fig)
    csv_write(REPORT/'MATCHED_PHYSICAL_OBSERVABILITY.csv', rows)
    write(REPORT/'MATCHED_RESPONSE_EVENTS.json', events)


def finalize():
    import psutil
    state = read(BASE / 'sim5090_skills_v1/ORDINARY_SKILLS_CHECKPOINT.json')
    if state.get('worker_pid') or state.get('current_job'):
        raise RuntimeError('FINAL_SNAPSHOT_REQUIRES_IDLE_NATIVE_QUEUE')
    results = list(csv.DictReader((REPORT/'ENGINEERING_RUN_RESULTS.csv').open()))
    proxy = {row['scene']: row for row in results if row['group'] == 'materials'}
    full = {row['scene']: row for row in results if row['group'] == 'offsets_full'}
    known = {
        'S1': ('ordinary free cloth', 'Old PATCH2 full-body passage to +3m verified; new offset passage not run', 'Old onboard map/foot-odometry passage verified; new autonomous docking not run'),
        'S2': ('heavy free cloth', 'Old PATCH2 full-body passage to +3m verified; new offset model not run', 'Old onboard map passage verified; new autonomous docking not run'),
        'S3': ('exposed rigid wall', 'Old PATCH2 stop/retract completed; no passage expected', 'Autonomous approach not validated in this revision'),
        'S4': ('cloth + 2cm wall', 'New offset probe/retract executed; return-quality issue remains', 'Not validated'),
        'S5': ('cloth + 4cm wall', 'New offset probe/retract executed; motion-quality issue remains', 'Not validated'),
        'S6': ('cloth + 6cm wall', 'See full-depth paired record; shallow fixed-time return improved', 'Old online blocked interface only; not autonomous docking certification'),
        'S7': ('PVC strip proxy', 'No new full-body passage; startup node speed 12.17m/s requires numerical review', 'PVC perception remains separate unresolved task'),
        'S8': ('open mesh proxy', 'No new full-body passage; proxy is not validated real mosquito net', 'Not validated'),
        'S9': ('moving rail proxy', 'Native moving support exercised; full passage not certified', 'Not validated'),
    }
    readiness = []
    for scene, (family, passage, autonomous) in known.items():
        row = full.get(scene, proxy.get(scene))
        probe = ('New engineering run: '+row['ledger_status']+'; full_return='+row['full_return']+
                 '; ordinary_probe='+row['ordinary_probe']) if row else 'Reuse old PATCH2 engineering record; new offset pair absent'
        readiness.append(dict(scene=scene, family=family, A1_Probe=probe,
            A1_Passage=passage, A2_Autonomous=autonomous,
            evidence_path=row['raw_path'] if row else str(FINAL/'R2M_DEPLOYMENT_CONSISTENT_PATCH2_20261210'),
            formal_readiness='NOT_RELEASED_PENDING_PHYSICS_VALIDATION',
            new_formal_labels=0, new_model_training=False))
    csv_write(REPORT/'SCENE_READINESS_MATRIX.csv', readiness)
    videos = []
    paths = sorted((OUT/'videos').glob('*.mp4'))
    old = FINAL/'R2M_DEPLOYMENT_CONSISTENT_PATCH2_20261210/videos'
    paths += [old/name for name in ('S1_R2M_PATCH2_PASSAGE.mp4', 'S2_R2M_PATCH2_PASSAGE.mp4')]
    geometry_video = ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a/GEOMETRY_AUDIT_V2/HIDDEN_WALL6_ACTUAL_GEOMETRY_1080p.mp4'
    paths.append(geometry_video)
    for p in paths:
        if not p.exists() or p.name.endswith('_encoding.mp4'):
            continue
        probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-count_frames', '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames,duration',
            '-of', 'json', str(p)], text=True))
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(p), '-f', 'null', '-'],
                       check=True, timeout=180, capture_output=True)
        meta = read(p.with_suffix('.json')) if p.with_suffix('.json').exists() else {}
        videos.append(dict(path=str(p), sha256=sha(p), full_decode_passed=True,
            streams=probe['streams'], source=meta.get('source'),
            black_frames=meta.get('black_frames'),
            caption_repair_only=meta.get('caption_repair_only', False),
            physics_reexecuted=meta.get('actual_physics_reexecuted', False)))
    write(REPORT/'VIDEO_VERIFICATION.json', videos)
    lines = ['# Native 物理证据视频', '',
        '新视频从同一episode保存的机器人及布料实际状态重放，10Hz真实时间采样、无插帧、无重新随机仿真。',
        '固定侧视显示全身与双足，俯视观察两手；RGB-D小窗保留其实际时间戳，不冒充当前帧。',
        '原在线视频仍为 DEVELOPMENT_ONLINE_UNCALIBRATED；无模型工程视频不能解释为模型判断。', '',
        '碰撞诊断旧视频使用已保存原生几何及其保守包络；rubber-hand外包络不是精确cooked面，不作为新增部署观测。', '']
    for v in videos:
        s = v['streams'][0]
        lines += [f"- [{Path(v['path']).name}]({v['path']})：{s['width']}×{s['height']}，{s.get('nb_read_frames')}帧，{s.get('duration')}s；完整解码通过。"]
    lines += ['', '旧在线S6首次重放的手部近景被侧墙遮挡，保留文件但不将其当作合格近景；该视频V2构建诊断失败，V3为修复后可用的近景版本。',
              '新完整探索S6的首版协议文字显示错误，V2改为实际新工程协议及真实full_return/motion_quality结果。最后清理重复视角标题，生成旧在线S6的V4和新完整探索S6的V3，优先查看这两个版本。标题修订逐帧保持时序，没有额外Kit或物理启动；原版均保留。',
              '不同episode各自独立展示，不拼接为一次成功。旧S1/S2通行仅证明旧物理版本的工程能力，不替代新offset版本复验。']
    (REPORT/'VIDEO_INDEX.md').write_text('\n'.join(lines)+'\n')
    workers = []
    for proc in psutil.process_iter(['pid', 'cmdline']):
        try:
            cmd = proc.info['cmdline'] or []
            if any(Path(a).name in ('sim5090_falcon_skills.py', 'render_sim5090_falcon_skills.py',
                    'run_sim5090_expa_minimal_native_probe.py') for a in cmd):
                workers.append(proc.info)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    disk = psutil.disk_usage(ROOT)
    service_query = subprocess.run(['systemctl', '--user', 'list-units', '--all', '--no-pager', '--plain'],
                                   capture_output=True, text=True)
    services = [line.strip() for line in service_query.stdout.splitlines()
                if any(token in line.lower() for token in ('sim5090', 'round4070', 'ordinary-', 'falcon-', 'r2m-', 'expa-'))]
    render_records = [dict(path=str(p), sha256=sha(p), status=read(p).get('status'),
                           error=read(p).get('error'), no_kit_launch=read(p).get('no_kit_launch',False))
                      for p in sorted((OUT/'videos').glob('*.json'))]
    write(REPORT/'RENDER_EXECUTION_LEDGER.json', dict(
        scope='This revision only; preserved render result/failure records, not physical runs',
        recorded_result_records=len(render_records),
        recorded_kit_renderer_attempts=sum(not r['no_kit_launch'] for r in render_records),
        caption_only_derivatives=sum(r['no_kit_launch'] for r in render_records), records=render_records))
    accounting = read(REPORT/'ENGINEERING_RUN_ACCOUNTING.json')
    supplemental = read(REPORT/'SUPPLEMENTAL_ENGINEERING_LEDGER.json')
    snapshot = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        base_commit='3ad2092', head_at_evidence_capture=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
        queue_status=state.get('status'), current_job=state.get('current_job'),
        worker_pid=state.get('worker_pid'), actual_native_processes=workers,
        recorded_research_service_states=services, service_query_exit_code=service_query.returncode,
        positive_step_native_runs=accounting['positive_step_runs']+len(supplemental['runs']),
        explicit_physics_advances=accounting['explicit_g1_steps']+supplemental['explicit_physics_steps'],
        zero_step_g1_jobs=len(accounting['zero_step_jobs']),
        recorded_minimal_preapp_failures=len(supplemental['failures']),
        recorded_kit_render_attempts=sum(not r['no_kit_launch'] for r in render_records),
        caption_only_video_derivatives=sum(r['no_kit_launch'] for r in render_records),
        sampled_g1_gpu_peak_mib=max(float(row['sampled_gpu_peak_mib'] or 0) for row in results),
        sampled_g1_rss_peak_mib=max(float(row['sampled_rss_peak_mib'] or 0) for row in results),
        central_native_invocations_used=state['native_invocations_used'],
        central_native_allocation=state.get('native_allocation'),
        formal_collection=False, model_training=False, calibration=False, test_confirmation=False,
        R2M_status='DEVELOPMENT_ONLINE_UNCALIBRATED', research_complete=False,
        platform=platform.platform(), gpu=subprocess.check_output(['nvidia-smi',
            '--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu','--format=csv,noheader'], text=True).strip(),
        free_ram_mib=psutil.virtual_memory().available//1024**2, disk_free_gib=disk.free/1024**3,
        unresolved=['Effective automatic cloth offsets not exposed', 'Loaded retract translation remains configuration-dependent',
                    'Mesh and time-step convergence not yet demonstrated for G1 interactions',
                    'New physical revision A1-Passage/A2 not certified', 'S7-S9 proxy task/material validation incomplete'])
    write(REPORT/'FINAL_CHECKPOINT.json', snapshot)
    scripts = ['physics_scene_builder.py','sim5090_standing_probe.py','sim5090_core_probe.py',
        'render_sim5090_falcon_skills.py','run_sim5090_expa_physical_modeling_patch3.py',
        'run_sim5090_expa_minimal_native_probe.py','audit_sim5090_expa_physical_modeling_patch3.py',
        'sim5090_core_v4_online.py','sim5090_r2m_sensor_stream.py','sim5090_r2m_final.py',
        'sim5090_ordinary_feedback.py','sim5090_falcon_foundation_contact.py',
        'run_sim5090_r2m_deployment_consistent.py']
    write(REPORT/'SOURCE_HASHES.json', dict(scope='Final working-tree source snapshot, not retroactive per-run source attribution',
        per_run_sources='Use each preserved run_config and Native source evidence for actual execution versions',
        files=[dict(path=str(ROOT/'scripts/round4070_g'/name),
        sha256=sha(ROOT/'scripts/round4070_g'/name)) for name in scripts]))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    dynamics = analyze_robot()
    checks = inputs()
    runs = minimal()
    registered = registered_runs()
    observability()
    if args.finalize:
        finalize()
    print(json.dumps(dict(report=str(REPORT), robot_metrics=dynamics, input_checks=checks, minimal_runs=len(runs), registered_runs=len(registered)), indent=2))


if __name__ == "__main__":
    main()
