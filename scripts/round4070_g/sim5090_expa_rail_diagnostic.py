"""Bounded independent force diagnostic; never a deployed robot command."""
import numpy as np
from run_sim5090_v1 import write


def apply_force(skill):
    t=skill.elapsed*skill.dt
    if not hasattr(skill,'expa_rail_force_rows'):skill.expa_rail_force_rows=[]
    for path,body in skill.bundle.dynamic_bodies.items():
        body.update(skill.dt)
        xyz=body.data.root_pos_w[0].detach().cpu().numpy()
        if not hasattr(skill,'expa_rail_force_origins'):skill.expa_rail_force_origins={}
        origin=skill.expa_rail_force_origins.setdefault(path,xyz.copy())
        dy=float(xyz[1]-origin[1])
        # 1N for at most 0.4s, with a stricter 8cm travel cutoff; both well
        # inside the registered +/-0.3m rail. The robot remains far away.
        fy=1. if 5.<=t<5.4 and abs(dy)<.08 else 0.
        force=skill.torch.zeros((1,1,3),device=skill.device);force[0,0,1]=fy
        body.set_external_force_and_torque(force,skill.torch.zeros_like(force),is_global=True)
        body.write_data_to_sim()
        skill.expa_rail_force_rows.append(dict(time_s=t,path=path,force_world_y_n=fy,position_w_m=xyz.tolist(),displacement_y_m=dy))


def save(skill):
    rows=getattr(skill,'expa_rail_force_rows',[])
    moving=max((abs(r['displacement_y_m'])for r in rows),default=0.)
    write(skill.args.run_root/'rail_mobility_diagnostic.json',dict(
        schema='EXPA_R4_RAIL_FORCE_V1',purpose='Independent physics-only mechanism test, not learned/deployed control',
        pulse_world_y_n=1.,pulse_interval_s=[5.,5.4],travel_cutoff_m=.08,
        actual_rows=rows,actual_peak_displacement_m=moving,
        mobility_observed=bool(moving>=.002),robot_passage_claim=False,
        all_native_motion_guards_retained=True))
