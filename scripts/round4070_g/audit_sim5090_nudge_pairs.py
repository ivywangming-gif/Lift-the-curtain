"""Same-condition direct/nudge comparisons, derived only from actual trials."""
import csv
from pathlib import Path
import numpy as np
from run_sim5090_ordinary_skills_queue import OUT,read,sha

PAIRS=[
 ('controlled_far','ordinary_v40_knee_control_right_nudge_s7362','ordinary_v41_knee_control_right_direct_s7362'),
 ('rgbd_original_reference','ordinary_v42_knee_rgbd_right_nudge_s7362','ordinary_v43_knee_rgbd_right_direct_s7362'),
 ('rgbd_larger_reference','ordinary_v44_knee_rgbd_right_nudge_release_s7363','ordinary_v44_knee_rgbd_right_direct_release_s7363'),
 ('controlled_contact_reference','ordinary_v43_knee_control_right_settled_nudge_s7362','ordinary_v46_knee_control_right_settled_direct_s7362'),
]

def compare(rows):
    byid={r['id']:r for r in rows};out=[]
    for name,nudge_id,direct_id in PAIRS:
        if nudge_id not in byid or direct_id not in byid:continue
        a,b=byid[nudge_id],byid[direct_id];configs=[];protocols=[];scenes=[];initial=[]
        for r in (a,b):
            run=OUT/'ordinary_skills_queue'/r['id'];c=read(run/'run_config.json');configs.append(c);protocols.append(read(c['standing_protocol']));scenes.append(read(c['scene_config'])['scene_config'])
            with np.load(sorted((run/'proprio_200hz').glob('*.npz'))[0])as raw:initial.append({k:raw[k][0,0].copy()for k in ['q','qdot','root']})
        differences={k:[protocols[0].get(k),protocols[1].get(k)]for k in set(protocols[0])|set(protocols[1])if protocols[0].get(k)!=protocols[1].get(k)}
        equal=all(scenes[0][k]==scenes[1][k]for k in ['geometry','physics','topology','sheets','wall'])
        common=dict(pair=name,nudge_id=nudge_id,direct_id=direct_id,scene_physics_and_geometry_equal=equal,same_seed=configs[0]['seed']==configs[1]['seed'],same_initial_file_sha256=sha(Path(configs[0]['initial_pose']))==sha(Path(configs[1]['initial_pose'])),protocol_differences=differences,initial_q_max_abs_difference_rad=float(np.max(abs(initial[0]['q']-initial[1]['q']))),initial_qdot_max_abs_difference_rad_s=float(np.max(abs(initial[0]['qdot']-initial[1]['qdot']))),initial_root_max_abs_difference=float(np.max(abs(initial[0]['root']-initial[1]['root']))),n_pairs=1,inference='Descriptive paired run only; no statistical or causal advantage established; backend nondeterminism remains.')
        for label,r in [('nudge',a),('direct',b)]:
            d=r.get('interaction_release_audit')or{}
            common[label]=dict(episode=r['id'],result_sha256=r['result_sha256'],all_body_crossed=r['all_body_crossed'],complete_passage_and_release=r.get('complete_passage_and_release',False),actual_pre_body_nudge_interaction=r.get('actual_pre_body_nudge_interaction',False),proximity_duration_sampled_s=d.get('proximity_duration_sampled_s'),elapsed_s=r['elapsed_s'],max_tilt_rad=r['max_tilt_rad'],min_wall_gap_lower_m=r['min_wall_gap_lower_m'],max_cloth_speed_mps=r.get('max_native_cloth_speed_mps'),physical_or_technical_stop=r.get('physical_error')or r.get('technical_error'))
        out.append(common)
    return out

def write_csv(path,pairs):
    rows=[]
    for p in pairs:
        for method in ['nudge','direct']:
            rows.append(dict(pair=p['pair'],method=method,**p[method],same_scene=p['scene_physics_and_geometry_equal'],same_seed=p['same_seed'],same_initial_file=p['same_initial_file_sha256'],n_pairs=1))
    if rows:
        with path.open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
