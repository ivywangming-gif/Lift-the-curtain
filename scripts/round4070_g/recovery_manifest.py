"""Read-only inventory, including actual wall read-back and protocol resolution on 5090."""
import argparse
from pathlib import Path
import json
from recovery_launcher import REL,LIB,SOURCES
from run_sim5090_v1 import sha,read


def inventory(root):
    rows={}
    sources={}
    def record(path,scope='core'):
        path=Path(path)
        if not path.is_absolute():path=root/path
        key=str(path)
        if key in rows:return path
        row=dict(group=scope,available=path.is_file())
        if row['available']:row.update(bytes=path.stat().st_size,sha256=sha(path))
        rows[key]=row
        return path
    lib=record(LIB)
    if lib.is_file():
        meta=read(lib)
        for k in ('source_files','source_asset_layers'):
            for f,h in meta[k].items():
                path=record(f,'platform_calibration')
                rows[str(path)]['verified']=rows[str(path)].get('sha256')==h
        record(meta['runtime_physx_binding']['module_path'],'platform_binary_do_not_transfer_to_windows')
    record('external_inputs/falcon/g1_29dof.onnx')
    record('external_inputs/g1_5090_generated/g1_29dof_falcon_rubberhand.usd','platform_calibration')
    queue=root/REL/'sim5090_skills_v1/ordinary_skills_queue'
    jobs=dict(SOURCES,B_R1='expa_infrastructure_closure_v1_matched_b_bare_wall_r1_28f9e77292f6a37c',
              A_R1='expa_infrastructure_closure_v1_matched_a_s4_r1_62414a55fe3e9558')
    for name,job in jobs.items():
        base=queue/job
        path=record(base/'run_config.json',name)
        if not path.is_file():continue
        cfg=read(path)
        for k in ('standing_protocol','scene_config','initial_pose','foundation_bank','foundation_criteria'):
            record(cfg[k],name)
        for field,keys in [('initial_pose','source_sha256'),('foundation_bank','urdf')]:
            f=record(cfg[field],name)
            if f.is_file():
                item=read(f)[keys]
                if isinstance(item,dict):
                    for src,h in item.items():
                        path=record(src,'initial_provenance')
                        rows[str(path)]['verified']=rows[str(path)].get('sha256')==h
                else:record(item)
        if cfg.get('rgbd_config') and name in ('S1','S2'):
            rgbd=record(cfg['rgbd_config'],'passage')
            if rgbd.is_file():
                c=read(rgbd)
                for k in ('grounding_dino_local_path','sam_local_path'):
                    for f in sorted(Path(c[k]).rglob('*')):
                        if f.is_file():record(f,'passage')
        if name in ('B_R1','A_R1','S6','S4'):
            for f in ('standing_trace.npz','ordinary_skill_result.json','core_trial_result.json',
                      'core_initial_rigid_clearance.json','effective_scene.json','ordinary_commands.json',
                      'summary.json','native_contact_audit.json','native_body_inventory.json'):
                record(base/f,'historical_audit')
            for k in ('legal_proprio_200hz','proprio_200hz'):
                index=record(base/k/'index.json','historical_audit')
                if index.is_file():
                    for r in read(index)['chunks']:
                        path=record(r['path'],'historical_audit')
                        rows[str(path)]['verified']=rows[str(path)].get('sha256')==r['sha256']
        pth=record(cfg['standing_protocol'])
        if pth.is_file():
            p=read(pth)
            state={k:p.get(k) for k in ('expa_reference_response_revision','r2m_response_envelope_revision',
                'core_v4_first_response_hold_grace_s','core_authored_plane_revision','closure_stop_revision',
                'advance_budget_s','closure_return_revision','closure_stability_timeout_s')}
            state['delay_updates']=p.get('r2m_final_dr',{}).get('control_delay_updates',0)
            if (base/'core_initial_rigid_clearance.json').is_file():
                state['actual_front_x_m']=read(base/'core_initial_rigid_clearance.json')['actual_front_x_m']
            sources[name]=state
    from recovery_history import build,HIST
    for path,meta in build()['files'].items():
        actual=record(root/Path(path).relative_to(HIST),meta['group'])
        info=rows[str(actual)]
        if meta['sha256']:
            info.update(expected_sha256=meta['sha256'],verified=meta['sha256']==info.get('sha256'))
        if actual.name=='index.json' and actual.is_file():
            for chunk in read(actual)['chunks']:
                ch=record(chunk['path'],meta['group'])
                rows[str(ch)]['verified']=rows[str(ch)].get('sha256')==chunk['sha256']
    return dict(files=rows,executed_protocol=sources)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(inventory(args.root.resolve()),f,ensure_ascii=False,indent=2)
