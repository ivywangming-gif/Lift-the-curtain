"""Offline replay of legal yaw estimators; native root is evaluation only."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sim5090_falcon_foundation import ArmKinematics
from sim5090_ordinary_odometry import FootConstrainedOdometry
from run_sim5090_v1 import ROOT


def main():
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
    report=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
    kin=ArmKinematics(Path(json.loads((out/'foundation_reference_bank_v2.json').read_text())['urdf']))
    results=[]
    for name in ('ordinary_v5_T1_long_center_s7320','ordinary_v5_virtual_framefix_s7320','ordinary_v6_virtual_yaw20_s7330'):
        p=out/'ordinary_skills_queue'/name
        names=json.loads((p/'native_contract.json').read_text())['joint_names']
        chunks=json.loads((p/'proprio_200hz/index.json').read_text())['chunks']
        keys=('time','q','root','imu_ang_vel','gravity','base_command');a={k:[] for k in keys}
        for c in chunks:
            path=Path(c['path'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==c['sha256']
            with np.load(path) as z:
                for k in a:a[k].append(z[k][::4])
        a={k:np.concatenate(v) for k,v in a.items()}
        actual=np.unwrap(Rotation.from_quat(a['root'][:,0,[4,5,6,3]]).as_euler('xyz')[:,2]);actual-=actual[0]
        estimator=FootConstrainedOdometry();raw_gyro=0.;samples=[]
        for i,q in enumerate(a['q'][:,0]):
            foot=[kin.pose(s+'_ankle_roll_link',dict(zip(names,q))) for s in ('left','right')]
            estimator.update_proprioception(foot,a['imu_ang_vel'][i,0],a['gravity'][i,0],a['base_command'][i,0],.02)
            raw_gyro+=float(a['imu_ang_vel'][i,0,2])*.02
            yaw=float(np.arctan2(estimator.pose[1,0],estimator.pose[0,0]))
            samples.append(dict(time_s=float(a['time'][i]),native_yaw_change_rad=float(actual[i]),raw_gyro_integral_rad=raw_gyro,legal_replay_yaw_rad=yaw,quiet_foot=estimator.quiet_foot_constraint,bias_rad_s=estimator.yaw_bias))
        quiet=[s for s in samples if s['time_s']>=10 and s['quiet_foot']]
        rmse=lambda k:float(np.sqrt(np.mean([(s[k]-s['native_yaw_change_rad'])**2 for s in quiet]))) if quiet else None
        results.append(dict(id=name,stride=4,replay_dt_s=.02,raw_chunk_hashes_verified=True,quiet_samples=len(quiet),quiet_yaw_rmse_rad=dict(gyro=rmse('raw_gyro_integral_rad'),foot_constrained=rmse('legal_replay_yaw_rad')),samples=samples))
    result=dict(scope='Offline estimator replay on saved200Hz logs subsampled50Hz; does not prove physical closed-loop performance. Native root used only to evaluate yaw.',joint_order='Per-episode native_contract.joint_names, not official policy order',runs=results)
    (report/'ORDINARY_ODOMETRY_REPLAY.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps([{k:r[k] for k in ('id','quiet_samples','quiet_yaw_rmse_rad')} for r in results]))

if __name__=='__main__':main()
