"""Fit a small, versioned FALCON XYZ/orientation reference, without starting Kit.

Native motor caps are untouched. The common max-joint arc and finite ramp
coordinate joints under the original 0.15rad/s target slew. This is kinematic
feasibility; independent Native runs must establish physical performance.
"""
import argparse
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from sim5090_falcon_foundation import ArmKinematics
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER as N,JOINT_POS_LOWER,JOINT_POS_UPPER
from run_sim5090_v1 import write,sha
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--initial-forward-m',type=float,choices=(.30,.36),default=.36)
args=parser.parse_args()
if args.output.exists():raise FileExistsError('Reference artifacts are immutable: '+str(args.output))
p=Path('outputs/round4070_comprehensive_traversability/sim5090_skills_v1');s=json.load(open(p/'standing_native_tip_initial_v65.json'));b=json.load(open(p/'foundation_reference_bank_v2.json'));old=json.load(open(p/'standing_protocol_v8_aligned_native_tip.json'));kin=ArmKinematics(b['urdf']);full=dict(zip(s['joint_names'],s['q']));base=R.from_quat(np.array(s['root_state'])[[4,5,6,3]]).as_matrix();bias=np.array([full[n] for n in N[15:]])-s['upper_reference']
path=np.zeros((25,14));audit=[]
for h,side in enumerate(('left','right')):
 sl=slice(7*h,7*h+7);names=N[15+7*h:22+7*h];offset=np.array(old['fixed_tip_offsets_m'][h]);q=np.array(s['upper_reference'])[sl]
 low=np.maximum(JOINT_POS_LOWER[15+7*h:22+7*h]+.07,[-2.2,-.8,-1.1,-.45,-.85,-1.35,-.75]);high=np.minimum(JOINT_POS_UPPER[15+7*h:22+7*h]-.07,[-.05,.8,1.1,1.85,.85,1.35,.75])
 def fk(v):
  qq=full.copy();qq.update(zip(names,v+bias[sl]));t=kin.pose(side+'_rubber_hand',qq);return base@(t[:3,3]+t[:3,:3]@offset),base@t[:3,:3]
 for i,a in enumerate(np.linspace(0,1,len(path))):
  target=np.array([args.initial_forward_m+(.53-args.initial_forward_m)*a,.2 if h==0 else -.2,.34]);ori=R.from_euler('y',-1.1+.8*a).as_matrix();rest=np.array([-.8-.5*a,.3 if h==0 else -.3,0.,.4+.8*a,0.,-.8+.6*a,0.])
  fun=lambda v:np.r_[25*(fk(v)[0]-target),.35*R.from_matrix(ori.T@fk(v)[1]).as_rotvec(),.08*(v-rest),.03*(v-q)]
  opt=least_squares(fun,np.clip(q,low+1e-6,high-1e-6),bounds=(low,high),max_nfev=200)
  q=opt.x;path[i,sl]=q;pt,rr=fk(q);audit.append(dict(hand=h,a=float(a),xyz=pt.tolist(),position_error_m=float(np.linalg.norm(pt-target)),orientation_error_rad=float(np.linalg.norm(R.from_matrix(ori.T@rr).as_rotvec())),q=q.tolist()))
arc=np.r_[0.,np.cumsum(np.max(abs(np.diff(path,axis=0)),axis=1))];arc_length=float(arc[-1]);arc/=arc[-1]
coordinated=np.stack([np.interp(np.linspace(0,1,201),arc,path[:,j]) for j in range(14)],axis=1)
duration=max(14.,float(np.ceil(arc_length/.12/.85)))
protocol=dict(schema='SIM5090_ORDINARY_SKILLS_PROTOCOL_V1',owner_authorization='2026-11-30 owner ordinary free curtain foundational skills; 24 native +8 conditional repair; no classification model',initial_upper_reference=path[0].tolist(),extended_upper_reference=path[-1].tolist(),joint_reference_path=coordinated.tolist(),path_max_joint_arc_rad=arc_length,reference_timing='Common max-joint arc and acceleration ramps; bounded coordinated target before per-joint slew',fixed_tip_offsets_m=old['fixed_tip_offsets_m'],consistent_initial_height=True,controlled_load_release=False,isolated_stationary_contact=True,settle_s=14.,probe_extension_s=duration,hold_s=2.,probe_retract_s=duration,final_settle_s=4.,approach_speed_mps=.12,brake_tip_bound_m=.065,brake_gap_m=.18,nearfield_caps_unchanged=True,initialization_source=str(p/'standing_native_tip_initial_v65.json'),initialization_sha256=sha(p/'standing_native_tip_initial_v65.json'),offline_kinematic_audit=audit,position_orientation_are_jointly_constrained=True,full_return_required=True,no_PPO=True,no_traversability_model=True)
write(args.output,protocol)
print('pathmaxfit',max(r['position_error_m'] for r in audit),'init/final',[(r['hand'],r['a'],r['xyz'],r['orientation_error_rad']) for r in audit if r['a'] in (0.,1.)]);print(path[[0,-1]])
