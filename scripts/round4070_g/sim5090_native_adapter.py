"""Runtime compatibility fixes confined to the independent SIM5090 campaign."""
from __future__ import annotations


def install(implementation):
    import inspect
    from bimanual_dynamic_scene_builder import BimanualSceneComposer

    # Full contact callbacks in PhysX 107.3 take three arguments. The reused
    # worker only consumes headers/data; the standard two-argument API suffices.
    source = inspect.getsource(implementation.run_worker)
    old_subscription = "subscribe_full_contact_report_events(on_contact)"
    if source.count(old_subscription) != 1:
        raise RuntimeError("Physics worker contact hook changed")
    source = source.replace(old_subscription, "subscribe_contact_report_events(on_contact)")
    source = source.replace('                sim.step(render=False)\n                probe.update(DT)',
        '                sim.step(render=False)\n'
        '                on_contact(*get_physx_simulation_interface().get_contact_report())\n'
        '                probe.update(DT)')
    source = source.replace(
        'SimulationCfg(dt=DT, render_interval=4, device="cuda:0")',
        'SimulationCfg(dt=DT, render_interval=4, device="cuda:0", physics_prim_path="/World/PhysicsScene")')
    source = source.replace('        bundle = bind_existing_scene(stage, scene, binding)',
        '        import carb.settings\n'
        '        carb.settings.get_settings().set("/physics/disableContactProcessing", False)\n'
        '        bundle = bind_existing_scene(stage, scene, binding)')
    source = source.replace('        physics_checks_pass = bool(',
        '        if scene["geometry"]["kind"] == "empty":\n'
        '            checks["contact_demonstrated"] = True\n'
        '            summary["contact_applicability"] = "NOT_APPLICABLE_EMPTY_CONTROL"\n'
        '        physics_checks_pass = bool(')
    source = source.replace(
        'if not finite or node_speed > 5.0 or stretch > 4.0',
        'if penetration > 0 or wall_penetration > 0 or wall_probe_penetration or probe_door_penetration or not finite or node_speed > 5.0 or stretch > 4.0')
    exec(compile(source, __file__ + ":adapted_worker", "exec"), implementation.__dict__)

    original_build = BimanualSceneComposer.build_native

    def build(composer, stage, asset, prim_root="/World/Bimanual"):
        from pxr import Gf, UsdGeom, UsdPhysics
        UsdGeom.Xform.Define(stage, prim_root)
        result = original_build(composer, stage, asset, prim_root=prim_root)
        if result.get("door"):
            door = result["door"]
            body = stage.GetPrimAtPath(door["door_path"])
            transform = UsdGeom.XformCommonAPI(body)
            position = transform.GetXformVectors(0.)[0]
            clearance = .02
            transform.SetTranslate(Gf.Vec3d(position[0], position[1], position[2] + clearance))
            joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(door["joint_path"]))
            anchor = joint.GetLocalPos0Attr().Get()
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(anchor[0], anchor[1], anchor[2] + clearance))
            body.SetCustomDataByKey("sim5090DoorFloorClearanceM", clearance)
        return result

    BimanualSceneComposer.build_native = build
    original_verify = implementation.verify_usd_stage

    def verify(stage, context):
        from pxr import Usd, UsdPhysics

        _, checks, solver = original_verify(stage, context)
        ground = stage.GetPrimAtPath("/World/defaultGroundPlane")
        colliders = [str(p.GetPath()) for p in Usd.PrimRange(ground)
                     if p.HasAPI(UsdPhysics.CollisionAPI)] if ground else []
        checks["ground_collision_paths"] = colliders
        checks["ground_collision"] = bool(colliders)
        for row in checks["attachment_checks"]:
            root = stage.GetPrimAtPath(row["path"])
            indices = []
            index_paths = []
            if root:
                for prim in Usd.PrimRange(root):
                    attr = prim.GetAttribute("omniphysics:vtxIndicesSrc0")
                    if attr and attr.Get() is not None:
                        indices.extend(map(int, attr.Get()))
                        index_paths.append(str(prim.GetPath()))
            expected = next((c["local_vertex_indices"] for c in context["binding_metadata"]["constraints"]
                             if c["attachment_path"] == row["path"]), None)
            row.update(vertex_indices=bool(indices), index_prim_paths=index_paths,
                       actual_vertex_indices=sorted(set(indices)),
                       expected_vertex_indices=expected,
                       vertex_indices_match_metadata=bool(expected is not None
                           and sorted(set(indices)) == sorted(set(expected))))
            row["pass"] = all(row[k] for k in ("exists", "vertex_indices", "overlap_offset",
                                               "vertex_indices_match_metadata"))
        valid = (checks["stage_units_m"] == 1.0 and checks["stage_up_axis"].upper() == "Z"
                 and checks["physics_scene_count"] == 1 and checks["ground_collision"]
                 and all(r["pass"] for r in checks["mesh_checks"] + checks["attachment_checks"])
                 and (not checks["door_checks"] or checks["door_checks"]["pass"]))
        return bool(valid), checks, solver

    implementation.verify_usd_stage = verify
