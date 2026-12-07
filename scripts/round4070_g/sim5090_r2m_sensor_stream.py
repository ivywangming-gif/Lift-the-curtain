"""Versioned causal sensor assumptions; same adapter for export and deployment.

No camera, labels, native root pose or contact state. Ranges are conservative
simulation assumptions, NOT a hardware-calibrated sensor specification.
"""
import copy
from collections import deque
import numpy as np

REVISION = 'R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1'


def specification(seed):
    rng = np.random.default_rng(seed)
    return dict(revision=REVISION, seed=int(seed), hardware_calibrated=False,
        encoder_bias_rad=.001, encoder_ar_std_rad=.0003,
        velocity_ar_std_rad_s=.004, effort_gain=float(rng.uniform(.98,1.02)),
        effort_bias_nm=.05, effort_ar_std_nm=.03,
        imu_bias_rad_s=.001, imu_ar_std_rad_s=.001,
        gravity_ar_std=.0003, ar_time_constant_s=.10,
        observation_delay_steps=int(rng.integers(0,3)), physics_dt_s=.005,
        max_valid_age_s=.05, effort_source='clipped_command_PD_proxy_not_contact_force')


class SensorStream:
    def __init__(self, spec, joint_names, kinematics, protocol):
        from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER, JOINT_KP, JOINT_KD, JOINT_EFFORT_LIMIT
        self.spec=spec; self.names=joint_names; self.kin=kinematics; self.protocol=protocol
        at=[list(OFFICIAL_POLICY_JOINT_ORDER).index(n) for n in joint_names]
        self.kp=np.asarray(JOINT_KP)[at];self.kd=np.asarray(JOINT_KD)[at];self.limits=np.asarray(JOINT_EFFORT_LIMIT)[at]
        self.rng=np.random.default_rng(spec['seed']);self.rows=deque(maxlen=16);self.noise={}
        self.biasq=self.rng.uniform(-spec['encoder_bias_rad'],spec['encoder_bias_rad'],len(joint_names))
        self.biase=self.rng.uniform(-spec['effort_bias_nm'],spec['effort_bias_nm'],len(joint_names))
        self.biasimu=self.rng.uniform(-spec['imu_bias_rad_s'],spec['imu_bias_rad_s'],3)
        self.previous_step=None

    def ar(self,key,shape,std):
        alpha=np.exp(-.005/self.spec['ar_time_constant_s'])
        old=self.noise.get(key,np.zeros(shape))
        value=alpha*old+self.rng.normal(0,std*np.sqrt(1-alpha**2),shape)
        self.noise[key]=value
        return value

    def observe(self,row):
        if self.previous_step is not None and int(row['step']) != self.previous_step+1:
            raise ValueError('R2M_SENSOR_PHYSICS_TIME_GAP')
        self.previous_step=int(row['step'])
        if not bool(row['valid']):raise ValueError('R2M_INVALID_PROPRIO_INPUT')
        # Buffer only already available observations. Commands are paired with
        # feedback at the original sensor timestamp, not independently shifted.
        self.rows.append(copy.deepcopy(row))
        old=self.rows[max(0,len(self.rows)-1-self.spec['observation_delay_steps'])]
        out=copy.deepcopy(old);out['step']=row['step'];out['time']=row['time'];out['phase']=row['phase']
        age=float(row['time']-old['time'])
        if age<0 or age>self.spec['max_valid_age_s']:raise ValueError('R2M_STALE_PROPRIO_INPUT')
        q=np.asarray(old['q'],dtype=float)+self.biasq+self.ar('q',np.shape(old['q']),self.spec['encoder_ar_std_rad'])
        dq=np.asarray(old['qdot'],dtype=float)+self.ar('dq',np.shape(old['qdot']),self.spec['velocity_ar_std_rad_s'])
        out['q']=q;out['qdot']=dq
        # A computable motor-command proxy avoids equating PhysX applied torque
        # with G1 tau_est. The raw actual torque remains preserved for auditing.
        out['effort']=np.clip(self.kp*(np.asarray(old['q_cmd'])-q)-self.kd*dq,-self.limits,self.limits)*self.spec['effort_gain']+self.biase+self.ar('effort',q.shape,self.spec['effort_ar_std_nm'])
        out['imu_ang_vel']=np.asarray(old['imu_ang_vel'])+self.biasimu+self.ar('imu',(3,),self.spec['imu_ar_std_rad_s'])
        gravity=np.asarray(old['gravity'])+self.ar('gravity',(3,),self.spec['gravity_ar_std'])
        out['gravity']=gravity/np.linalg.norm(gravity)
        qm=dict(zip(self.names,q));points=[]
        for h,side in enumerate(('left','right')):
            pose=self.kin.pose(side+'_rubber_hand',qm)
            points.append(pose[:3,3]+pose[:3,:3]@np.asarray(self.protocol['fixed_tip_offsets_m'][h]))
        out['fk']=np.asarray(points)
        # The odometry pose already comes solely from feet/IMU, not simulator
        # root truth. This version retains its existing estimator uncertainty.
        out['sensor_age_s']=age
        return out


class FeatureStream:
    def __init__(self,encoder,spec,joint_names,kinematics,protocol):
        self.encoder=encoder;self.sensor=SensorStream(spec,joint_names,kinematics,protocol)
    def observe(self,row):
        if str(row['phase']) not in ('ADVANCE','HOLD'):
            return self.encoder.observe(row)
        return self.encoder.observe(self.sensor.observe(row))
