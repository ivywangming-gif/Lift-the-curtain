"""Build the one deployment contract with content identities, excluding the digest field itself."""
from mm_audit import *
def freeze(out):
    cp=torch.load(out/'tuned.pt',weights_only=True,map_location='cpu')
    paths=['mm_native.py','mm_policy.py','cpu/sim5090_falcon_foundation.py','source/g1.urdf',
           'source/sim5090_core_v4_online.py','source/sim5090_expa_v2_models.py','source/sim5090_core_models.py',
           'source/sim5090_predictive_memory.py','source/sim5090_predictive_memory_v5.py',
           'source/lift_curtain/control/falcon_contract.py','mm90/tuned.pt']
    # The packaged paths must identify the selected production of the training script.
    assert sha(out/'tuned.pt')==read(out/'model.json')['checkpoint']
    p=read(D/'episodes/e_S1/protocol.json')
    joints=read(D/'episodes/e_S1/200hz/index.json')['joint_names']
    cfg=dict(schema='R2M_90MM_DECISION_CONTRACT_V1',status='FROZEN_FOR_NATIVE_SHADOW_VALIDATION_ONLY',
      authority=False,linux_parent='be0d6eb24124e6e1c7afc443862a2c8dc63f2f54',windows_parent='c0137d809a7ca8ba17582db5e76f86026e41dc6b',
      candidate='mm90/tuned.pt',original=existing['R2M20'],original_sha256=sha(existing['R2M20']),
      model='CoreV4Memory(shared, memory=True, prediction=False), action-conditioned bimanual GRU, 195457 parameters',
      artifacts={name:sha(name) for name in paths},
      space=dict(target_mm=90,arrival_tolerance_mm=5,arrival='min(left,right) >=85 mm, both actual FK tips, one-sided tolerance. End advance at nominal target. Never increase force.',
        frame='fixed odometry frame. Freeze estimated visible curtain point p0 and unit normal n toward probing before ADVANCE. d_i=1000*n dot (own_pose*fk_i-p0). No scene or collision geometry.',
        max_declared_error_mm=15,quality='Provisional acceptance budget, not measured calibration. Verify combined plane, normal, extrinsic, odometry and tip FK bound at both tips. Unknown or larger bound invalidates deployment.',
        basis='Fit 95th percentile absolute per-tip peak residual 3.99 mm; configured depth noise sigma 1 mm. Historical 85 mm criterion. Peak discrepancy includes phase and tracking effects. No hardware bound inferred.',
        reserve='90-60-5-15=10 mm conditional, excluding unmeasured effects; wall distance used only for offline audit.',
        command='90 mm nominal per hand along estimated normal. Use unmodified COUPLED_V3 safety limits. Do not use q_cmd or commanded reach as actual arrival.'),
      decision=read(out/'locked.json'),rate_hz=dict(raw=200,control=50,decision=20),joint_names=joints,
      fixed_tip_offsets_m=p['fixed_tip_offsets_m'],feature_names=cp['feature_names'],groups=cp['feature_groups'],
      mean=cp['mean'].tolist(),std=cp['std'].tolist(),
      legal_200=['step','phase','own_pose','fk','q','qdot','q_cmd','upper_ref','effort','imu_ang_vel','gravity','own_velocity','own_height','base_command','planned_upper','candidate','valid'],
      preprocessing='Fresh Observer per probe. Actual 200 Hz executed action and proprioception, fixed known plans only. CausalFeatureStream starting at first ADVANCE; every tenth raw step. Replace 6 hand velocity scalars with (FK_world[t]-FK_world[t-4])/0.020, first zero. Model right-side reflection, checkpoint tied moments, clamp to [-10,10]. No future frame.',
      sequence='mm_policy.Binary.tick version 3 only. L=max(logit(s past up to 3))-logit(s); logit clips at 1e-6. D=score 3 samples ago >.97 and drop >.08. No startup wait. Previous mean speed >.020 and any of [L>=2 and s<.15 and (mean speed loss>=.005 or max hand loss>=.010 and max speed<=.055), L>=2 and s<.5 and mean loss>=.010, (D or (L>=2 and max prior>.97)) and (min speed<.012 or (min speed<.030 and hand loss>=.010 and max arm joint velocity change>=.10))] gives B. Also D and min speed<.012 and mean speed>.020 within preceding 3 ticks gives B. Else P at arrival if median of up to last five scores>.60, s>.15 and no current stall. Stall means previous mean speed>.020 and min speed<.012. No hold.',
      internal='no label before commitment. No uncommitted state emitted as a terminal classification.',
      labels=['PASSABLE','BLOCKED'],end='First commit immutable. Otherwise safe end, guard, nominal reach or 5.5 s from start => BLOCKED fallback, count P as false reject. Invalid stream/plane throws, record technical fault separately.',
      control='Independent protection always first, overrides any pending request. Active result requests STOP_ADVANCE_AND_RETRACT, no direct actuator. P passage only after recovery and original interlocks. Expire after 4 raw steps. No model credit on fallback, stale, simultaneous or later application.',
      clocks='Log observation, score, first label, command dispatch and apply step, physical arrest and actual retract separately. Never infer physical arrest from request.',
      split=dict(manifest=cp['manifest_sha256'],fit=95,rule_dev=24,validation=26,source='mm90/coverage.csv',validation_families=6,
        excluded='formal calibration, Test, Confirmation, V2 independent verification',selection='rule-family comparison with 20 ms velocity, then fewer P errors with equal post-evidence timely B; development only'),
      evaluation='episode and family. Accuracy includes all valid binary fallback errors. Schedule a=4*ceil((decision_step+1)/4); timely B requires active B, age<=4, a<guard. Evidence-backed additionally requires decision at or after offline physical onset. No Native claim.',
      digest_rule='sha256 of UTF-8 json.dumps(contract without algorithm_sha256,sort_keys=True,separators=(",",":"))')
    cfg['algorithm_sha256']=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write(ROOT/'R2M_90MM_DECISION_CONTRACT_V1.json',cfg)
    print(cfg['algorithm_sha256'])
if __name__=='__main__':freeze(OUT)
