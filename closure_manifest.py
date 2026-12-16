"""Generate the ordered deployment map, frozen protocol and portable SHA256 manifest."""
from pathlib import Path
import csv,json,hashlib,sys
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'closure'
SUM=OUT/'SHA256SUMS'
SPEC=ROOT/'R2M_FINAL_SYSTEM_CONTRACT.json'
OLD='R2M_90MM_DECISION_CONTRACT_V1.json'
V2='R2M_ACTION_CONDITIONED_DECISION_CONTRACT_V2.json'
read=lambda f:json.loads((ROOT/f).read_bytes())
sha=lambda f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
cfg=read(OLD);prev=read(V2)
def signal(i,name):
    if i<145:
        return [
            ('q','joint_pos','encoder position','rad'),
            ('qdot','joint_vel','timestamped encoder velocity estimate','rad/s'),
            ('q_cmd','target[to_isaac]','applied joint position setpoint at this sample','rad'),
            ('effort','applied_torque','calibrated actuator torque estimate, no contact truth','Nm'),
            ('q_cmd - q','target - joint_pos','executed target minus synchronous encoder','rad')][i//29]
    if i<165:
        j=(i-145)%10
        if j==0:return ('q + upper_ref + own_pose','arm reference FK','odometry x progress from first ADVANCE reference FK','m')
        if j%3==1:return ('fk','encoder_poses + tip offset','body frame hand tip FK','m')
        if j%3==2:return ('fk + own_pose','odometry FK','odometry tip delta from first ADVANCE','m')
        return ('fk + own_pose','odometry FK','(tip[t]-tip[max(start,t-4)])/0.020 in odometry','m/s')
    if i<173:
        return [('imu_ang_vel','root_ang_vel_b','body gyro','rad/s'),
                ('gravity','projected_gravity_b','IMU attitude, projected unit down in body','unit'),
                ('own_velocity','filtered_velocity','filtered support odometry XY','m/s')][(i-165)%3]
    if i==173:return ('own_height','ankle FK','negative minimum body-frame ankle z','m')
    if i<177:return ('base_command','command','executed forward / lateral / yaw rate','rad/s' if i==176 else 'm/s')
    if i<191:return ('upper_ref','upper','executed arm reference, official order[15:]','rad')
    if i<233:return ('planned_upper','path_reference','plan available now at indicated horizon, never future telemetry','rad')
    if i<238:return ('phase','core_phase','ADVANCE only, constant one-hot','flag')
    if i<240:return ('candidate','candidate','fixed zero on ADVANCE, no route labels','flag')
    return ('valid','valid','only valid samples, otherwise technical fault','flag')

def generate():
    assert len(cfg['feature_names'])==len(set(cfg['feature_names']))==241
    with (OUT/'inputs_241.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['index','name','group','legal_fields','simulation_proxy','deployment_source','unit','mean_after_reflection','std'])
        for i,name in enumerate(cfg['feature_names']):
            w.writerow([i,name,cfg['groups'][i],*signal(i,name),cfg['mean'][i],cfg['std'][i]])
    names=sorted(set(prev['artifacts'])|{V2,'system_probe.py','closure/inputs_241.csv'})
    doc=dict(schema='R2M_FINAL_SYSTEM_V1',parent='4675ac1ba6ba6de07ad1f73122d7dc6edb6f86aa',
        execution='G_ONLY_D1_SHADOW',model_authority=False,passage_authority=False,entry='system_probe.Probe',
        model=cfg['model'],checkpoint=cfg['candidate'],weight_sha256=sha(cfg['candidate']),
        preprocessing=OLD,observer=V2,feature_map='closure/inputs_241.csv',
        sensors=dict(physics_hz=200,commands_hz=50,inference_hz=20,phase='0..9 fixed at reset',
            source='synchronized legal packet, exact fields in system_probe.FIELDS',
            time='monotonic ns with sample step. Caller supplies max_age_ns and recovery_timeout_ns from host deadlines.',
            required_plane='fresh visible RGB-D plane captured at control step immediately preceding ADVANCE; local odometry frame, normal forward',
            raw_fields=cfg['legal_200'],joint_names=cfg['joint_names'],tip_offsets_m=cfg['fixed_tip_offsets_m']),
        spatial=dict(nominal_mm=90,lower_tolerance_mm=5,hard_limit_mm=94,declared_error_limit_mm=15,
            deadline_steps_after_exposure=1100,qualified='both current estimated depths >=85 mm',
            normal_target='both hands have reached 90 mm and currently qualified',
            budget='native G retains earlier path and time limits'),
        decision=dict(labels=['PASSABLE','BLOCKED'],source=['G_TERMINAL','PROTECTION'],
            priority='independent protection wins ties at all times',
            terminal='BIMANUAL_UNLOAD => BLOCKED. MM90_TARGET, ADVANCE_BUDGET or DEPTH_LIMIT => PASSABLE iff qualified, otherwise BLOCKED.',
            running='null, no passage command',fault='FAULT with no usable classification. Independent protection stays enabled.',
            model='no decision or actuation authority. G continues irrespective of shadow output.',
            advisory='D1 BLOCKED with same-hand strong, v20 <=12 mm/s, and effort delta >=0.20 Nm or tracking norm rise >=0.002 rad',
            validity='diagnostics only, at 4*(floor(t/4)+1). No replay of expired requests. No acceptance method.',
            evidence='G event dispatch_step == target_set_step == write_step, monotone ns. Log stop, onset of retract, retracted and stable separately.'),
        states=['IDLE','ADVANCE','RECOVERING','COMPLETE','FAULT'],
        development_only=True,source_commits=prev['inputs_git'],source_indexes=prev['input_manifest'],
        artifacts={k:sha(k) for k in names})
    assert doc['weight_sha256']=='d169c297ee2d257c6f5da201af6cd68f81883601cc4c329927e724e907258524'
    SPEC.write_bytes((json.dumps(doc,indent=2)+'\n').encode())
    files=names+['system_probe.py','test_system_probe.py','closure_manifest.py','closure_replay.py',
                 'R2M_FINAL_SYSTEM_HANDOVER_ZH.md',SPEC.name]+[str(p.relative_to(ROOT).as_posix()) for p in OUT.glob('*.csv')]
    SUM.write_bytes(''.join(sha(k)+'  '+k+'\n' for k in sorted(set(files))).encode())

if __name__=='__main__':
    if '--build' in sys.argv:generate()
    lines=SUM.read_text().splitlines()
    for line in lines:
        h,k=line.split('  ',1)
        if sha(k)!=h:raise ValueError(k)
    print(len(lines),'verified',sha(SUM))
