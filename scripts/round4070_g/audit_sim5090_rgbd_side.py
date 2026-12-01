"""Separate candidate arrival from actual commanded lateral control evidence."""
import json
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha


def main():
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
    rows=[]
    for run in sorted((out/'ordinary_skills_queue').glob('ordinary_v*_rgbd_*lateral*')):
        if not (run/'ordinary_skill_result.json').exists():continue
        result=read(run/'ordinary_skill_result.json');command=read(run/'ordinary_commands.json')
        actual=[r for r in command['rows'] if r['phase']=='normal_side_move'
            and np.linalg.norm(r['body_command'][:2])>.01]
        servo=result.get('visual_side_servo',{});measurements=servo.get('records',[])
        clean=result['phase']=='complete' and not result.get('physical_error') and not result.get('technical_error')
        rows.append(dict(id=run.name,source_result_sha256=sha(run/'ordinary_skill_result.json'),
            source_commands_sha256=sha(run/'ordinary_commands.json'),
            worker_side_accepted=result['acceptance'].get('side',False),clean_complete=clean,
            directed_side_control_samples=len(actual),directed_side_control_duration_nominal_s=.02*len(actual),
            initial_current_visual_error_m=measurements[0]['error_m'] if measurements else None,
            last_current_visual_error_m=measurements[-1]['error_m'] if measurements else None,
            native_nominal_candidate_error_audit_m=servo.get('native_nominal_side_goal_error_audit_only_m') if measurements else None,
            native_net_lateral_movement_audit_m=servo.get('actual_lateral_motion_audit_only_m'),
            directed_closed_loop_lateral_demonstrated=bool(clean and result['acceptance'].get('side') and len(actual)>=10),
            scope='Candidate arrival includes approach/tapping drift; it is not evidence of a lateral servo when directed command count is zero. No contact or passage certification.'))
    report=dict(schema='RGBD_SIDE_ACTUAL_CONTROL_AUDIT_V1',trials=rows,repeated_skill_certified=False,
        note='At least multiple independent actual corrections and safe stopped evaluation required. Future/missing result files are not counted.')
    write(ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1/RGBD_SIDE_ACTUAL_CONTROL_AUDIT.json',report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
