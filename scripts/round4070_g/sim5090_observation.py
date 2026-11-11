"""Causal common bilateral observation window; no outcome or scene inputs."""
import sys
import numpy as np

from run_sim5090_v1 import ROOT
sys.path.insert(0,str(ROOT))

from if_else_baseline import _single_features, classify, feature_indices
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER


CONTRACT = dict(id='SIM5090_BI_OBSERVATION_V1',maximum_history_s=2.,
    decision_after_probe_onset_s=5.,
    cutoff='Last observed probe sample at min(onset + 5s, first coordinated STOP); STOP/retract samples excluded',
    history='At most 2s ending at cutoff, within actual probe; no interpolation or timestamp scaling',
    e1_adapter='Apply unchanged frozen E1 separately to left/right with train-only same-hand EMPTY references; '
        'overall RESPONSIVE if either RESPONSIVE, BLOCKED only if both BLOCKED, otherwise UNCERTAIN',
    other_models='Exactly the same observations, validity masks and cutoff as E1',
    training_admission='Not implied by successful export; outcome, physics and configuration split audits remain required',
    missing_imu_linear_acceleration='Zero placeholder with all-zero validity mask; not a measured zero')


def window_indices(times, phases):
    times = np.asarray(times,float)
    phases = np.asarray(phases)
    if len(times)!=len(phases) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('Actual strictly increasing synchronized timestamps required')
    active = np.flatnonzero(phases=='bilateral_bounded_probe')
    if not len(active):
        raise ValueError('No actual probe observations')
    start = active[0]
    stops = np.flatnonzero((np.arange(len(times))>start)&(phases!='bilateral_bounded_probe'))
    last = stops[0]-1 if len(stops) else active[-1]
    cutoff = min(times[start]+CONTRACT['decision_after_probe_onset_s'],times[last])
    selected = np.flatnonzero((times>=max(times[start],cutoff-2.)-1e-9)&(times<=cutoff+1e-9)
        &(np.arange(len(times))>=start)&(np.arange(len(times))<=last))
    if len(selected)<4 or times[selected[-1]]-times[selected[0]]>2.+1e-9:
        raise ValueError('Insufficient actual probe history')
    return selected,start


def observe(raw, phases):
    from collision_clearance import _rotations
    indices,entry = window_indices(raw['physics_time_s'],phases)
    rotation,_ = _rotations(raw['root'][entry:entry+1,3:],1e-4)
    rotation = rotation[0]
    values,names,groups,masks = [],[],[],[]
    def add(x,labels,group,valid=True):
        x = np.asarray(x,float)
        if x.ndim==1:
            x = x[:,None]
        if x.shape!=(len(indices),len(labels)) or not np.isfinite(x).all():
            raise ValueError('Invalid deployed observation: '+group)
        values.append(x); names.extend(labels); groups.extend([group]*len(labels))
        masks.append(np.full(x.shape,valid,bool))
    for field,prefix in [('q','q'),('qdot','qdot'),('q_cmd','q_cmd'),('pd_effort_proxy','effort')]:
        for lo,hi,group in [(0,15,'body'),(15,22,'left'),(22,29,'right')]:
            add(raw[field][indices,lo:hi],[prefix+'/'+n for n in OFFICIAL_POLICY_JOINT_ORDER[lo:hi]],group)
    for side,h in [('left',0),('right',1)]:
        hand = raw['hand_pos'][indices,h]
        add((hand-raw['root'][entry,:3])@rotation,[side+'_hand_position_initial_b/'+a for a in 'xyz'],side)
        add((hand-raw['hand_pos'][entry,h])@rotation,[side+'_hand_delta_initial_b/'+a for a in 'xyz'],side)
        add(raw['hand_vel'][indices,h]@rotation,[side+'_hand_velocity_initial_b/'+a for a in 'xyz'],side)
    add(raw['root'][indices,3:],['base_orientation/'+a for a in 'wxyz'],'body')
    for field in ('base_ang_vel_b','base_lin_vel_b','projected_gravity_b'):
        add(raw[field][indices],[field+'/'+a for a in 'xyz'],'body')
    add(np.zeros((len(indices),3)),['imu_linear_acceleration/'+a for a in 'xyz'],'body',False)
    return dict(observations=np.concatenate(values,axis=1),validity=np.concatenate(masks,axis=1),
        timestamps=raw['physics_time_s'][indices],source_indices=indices,
        feature_names=np.asarray(names),feature_groups=np.asarray(groups))


def e1_bilateral(observation, references, thresholds):
    indices = feature_indices(observation['feature_names'])
    decisions = {}
    for side in ('left','right'):
        features = _single_features(observation['observations'],observation['timestamps'],
            side,indices,thresholds,references[side])
        decisions[side] = classify(features,thresholds)
    decisions['overall'] = ('RESPONSIVE' if 'RESPONSIVE' in decisions.values() else
        'BLOCKED' if all(v=='BLOCKED' for v in decisions.values()) else 'UNCERTAIN')
    return decisions
