"""Generate versioned LHS cloth configurations consumed by the Native PhysX builder."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run_sim5090_v1 import ROOT, sha

ASSETS = ROOT / "research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs"
OUT = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3/domain_randomization_v3"
TABLE = ROOT / "outputs/round4070_comprehensive_traversability/sim5090_v3/PHYSICAL_DOMAIN_RANDOMIZATION_V3.csv"

FACTORS = (
    ("density_kg_m3", .70, 1.30),
    ("thickness_m", .80, 1.20),
    ("stretch_stiffness", .70, 1.30),
    ("bend_stiffness", .60, 1.40),
    ("damping", .70, 1.30),
    ("static_friction", .80, 1.20),
    ("dynamic_friction", .80, 1.20),
    ("width_m", .95, 1.05),
    ("height_m", .95, 1.05),
    ("pleat_amplitude_m", 0.0, .015),
)


def lhs(count: int, dimensions: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    samples = np.empty((count, dimensions), dtype=float)
    for column in range(dimensions):
        samples[:, column] = (rng.permutation(count) + rng.random(count)) / count
    return samples


def canonical_hash(payload) -> str:
    packed = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def generate(scene_ids: list[str], count: int, seed: int) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    units = {name: ("kg/m^3" if name == "density_kg_m3"
        else "Pa" if name in ("stretch_stiffness", "bend_stiffness")
        else "s^-1" if name == "damping"
        else "dimensionless" if name.endswith("friction")
        else "m") for name, _, _ in FACTORS}
    for scene_index, scene_id in enumerate(scene_ids):
        source = ASSETS / f"{scene_id}.json"
        asset = json.loads(source.read_text(encoding="utf-8-sig"))
        scene = asset.get("scene_config", {})
        geometry, physics = scene.get("geometry", {}), scene.get("physics", {})
        if geometry.get("kind") != "surface" or any(name not in physics for name, _, _ in FACTORS[:7]):
            raise ValueError(f"{scene_id} does not expose all randomized native surface parameters")
        design_seed = seed + scene_index * 7919
        design = lhs(count, len(FACTORS), design_seed)
        for sample_index, row in enumerate(design):
            variant = json.loads(json.dumps(asset))
            variant_scene = variant["scene_config"]
            values = {}
            for (name, lower, upper), unit_position in zip(FACTORS, row):
                if name.endswith("_m") and name in geometry:
                    base = float(geometry[name])
                    value = lower + unit_position * (upper - lower) if name == "pleat_amplitude_m" else base * (lower + unit_position * (upper - lower))
                    variant_scene["geometry"][name] = float(value)
                elif name in physics:
                    base = float(physics[name])
                    variant_scene["physics"][name] = float(base * (lower + unit_position * (upper - lower)))
                    value = variant_scene["physics"][name]
                else:
                    raise ValueError(f"{scene_id} has no native builder field for {name}")
                values[name] = float(value)
            identity = {"scene_id": scene_id, "source_scene_sha256": sha(source), "values": values,
                "anchor_topology": variant_scene.get("topology"), "hidden_wall": variant_scene.get("wall")}
            physical_id = "SIM5090V3_" + canonical_hash(identity)[:20]
            variant["physical_config_id"] = physical_id
            variant_scene["physical_config_id"] = physical_id
            provenance = {"schema": "SIM5090_V3_NATIVE_PHYSICAL_CONFIG_V1",
                "scene_id": scene_id, "physical_config_id": physical_id,
                "randomization_seed": design_seed,
                "sample_index": sample_index,
                "sampler": "independent Latin hypercube within the declared bounded ranges",
                "source_scene_spec": str(source.relative_to(ROOT)),
                "source_scene_spec_sha256": sha(source), "material_parameters": values,
                "parameter_units": units, "geometry_parameters": {
                    key: variant_scene["geometry"].get(key) for key in ("width_m", "height_m", "pleat_amplitude_m")},
                "anchor_topology": variant_scene.get("topology"),
                "hidden_wall_gap_m": (variant_scene.get("wall") or {}).get("initial_gap_m"),
                "native_fields_modified": sorted(values),
                "physics_validation_status": "GENERATED_NOT_PHYSICS_VALID"}
            variant["sim5090_v3_randomization"] = provenance
            config_path = OUT / scene_id / f"{physical_id}.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(variant, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
            rows.append({"scene_id": scene_id, "physical_config_id": physical_id,
                "randomization_seed": provenance["randomization_seed"], "sample_index": sample_index,
                "sampler": provenance["sampler"], "config_path": str(config_path.relative_to(ROOT)),
                "config_sha256": sha(config_path), "source_scene_spec_sha256": sha(source),
                "parameter_units_json": json.dumps(units, sort_keys=True),
                "native_usd_sha256": "", "physx_configuration_sha256": "",
                "physics_validation_status": "GENERATED_NOT_PHYSICS_VALID",
                "usd_reopen_status": "NOT_RUN", "physics_gate_status": "NOT_RUN",
                "train_group": "UNASSIGNED", **values,
                "anchor_topology": json.dumps(provenance["anchor_topology"], sort_keys=True),
                "hidden_wall_gap_m": provenance["hidden_wall_gap_m"]})
    fields = list(rows[0]) if rows else []
    with TABLE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"SIM5090_V3_DOMAIN_CONFIGS generated={len(rows)} table={TABLE}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-ids", nargs="+", default=["BI_A01_BASIC_CLOTH"])
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=5090)
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        raise ValueError("LHS config count must be between 1 and 100 per scene")
    generate(args.scene_ids, args.count, args.seed)


if __name__ == "__main__":
    main()
