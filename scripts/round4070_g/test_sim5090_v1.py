"""Focused offline contracts for the independently authorized simulation entry."""
import copy
import unittest
from types import SimpleNamespace

import numpy as np

import run_sim5090_v1 as campaign
import sim5090_scene_repairs as repairs


class NewCampaignTests(unittest.TestCase):
    def test_existing_builder_inventory_and_missing_assets(self):
        rows = campaign.scene_rows("all")
        self.assertEqual(len(rows), 53)
        self.assertEqual(len({r["scene_id"] for r in rows}), 53)
        for row in rows:
            self.assertEqual(campaign.sha(campaign.ROOT / row["plan_path"]), row["plan_sha256"])
        self.assertEqual(rows[0]["scene_id"], "BI_A01_BASIC_CLOTH")

    def test_resume_distinguishes_actual_physics_changes(self):
        protocol = campaign.make_protocol()
        changed_logging = copy.deepcopy(protocol)
        changed_logging["source_sha256"]["run_sim5090_v1.py"] = "logging-only-revision"
        self.assertEqual(campaign.physics_key(protocol), campaign.physics_key(changed_logging))
        changed_physics = copy.deepcopy(protocol)
        changed_physics["source_sha256"]["sim5090_native_adapter.py"] = "different-physics-adapter"
        self.assertNotEqual(campaign.physics_key(protocol), campaign.physics_key(changed_physics))
        changed_threshold = copy.deepcopy(protocol)
        changed_threshold["acceptance_contract"]["checks"]["node_speed_max_mps"] = 6.
        self.assertNotEqual(campaign.physics_key(protocol), campaign.physics_key(changed_threshold))
        changed_environment = copy.deepcopy(protocol)
        changed_environment["environment"]["packages"]["isaaclab"] = "different-runtime"
        self.assertNotEqual(campaign.physics_key(protocol), campaign.physics_key(changed_environment))
        self.assertNotEqual(campaign.physics_key(protocol), campaign.physics_key(campaign.make_protocol(True)))

    def test_new_scope_preserves_technical_limits(self):
        protocol = campaign.make_protocol()
        self.assertFalse(protocol["owner_authorization"]["administrative_signatures_required"])
        self.assertFalse(protocol["owner_authorization"]["hardware_control_authorized"])
        self.assertEqual(protocol["resources"]["concurrent_kit"], 1)
        self.assertEqual(protocol["acceptance_contract"]["dt_s"], .005)
        self.assertEqual(protocol["acceptance_contract"]["checks"]["sampled_interior_penetrations"], 0)
        self.assertLess(protocol["resources"]["gpu_stop_mib"], 32607)
        self.assertTrue(campaign.OUTPUT.is_relative_to(campaign.ROOT / "outputs"))

    def test_missing_rail_limit_comes_from_frozen_plan_without_mutation(self):
        plan = campaign.read(campaign.REPORT / "bimanual_v1_assets/dynamic_scene_plans/BI_F_RIGHT_OPEN_MOVABLE.json")
        asset = campaign.read(campaign.ROOT / plan["source_scene_asset"].replace("\\", "/"))
        before = copy.deepcopy(asset)
        context = {"asset": asset, "scene": asset["scene_config"], "scene_plan": plan}
        changes = repairs.adapt_context(context)
        self.assertEqual(context["scene"]["topology"]["rail_limit_m"], .3)
        self.assertEqual(asset, before)
        self.assertEqual(len(changes), 1)

    def test_door_float32_roundtrip_accepts_encoding_but_rejects_wrong_value(self):
        model = {"max_force_nm": 1., "damping_nm_s_per_deg": 1. / 30.}
        door = dict.fromkeys(("body_rigid", "panel_collision", "joint_is_revolute", "axis_z",
                             "joint_limits_match_scene_plan", "contact_report_api_authored"), True)
        door.update(drive_max_force=1., drive_damping=float(np.float32(1. / 30.)), pass_=False)
        checks = {"stage_units_m": 1., "stage_up_axis": "Z", "physics_scene_count": 1,
                  "ground_collision": True, "mesh_checks": [], "attachment_checks": [], "door_checks": door}
        implementation = SimpleNamespace(verify_usd_stage=lambda stage, context: (False, checks, {}))
        repairs.install(implementation)
        context = {"scene_plan": {"components": [{"component_type": "HingedDoorBuilder", "plan": {"resistance_model": model}}]}}
        self.assertTrue(implementation.verify_usd_stage(None, context)[0])
        door["drive_damping"] += .001
        self.assertFalse(implementation.verify_usd_stage(None, context)[0])


if __name__ == "__main__":
    unittest.main()
