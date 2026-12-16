"""200 Hz legal stream -> 20 Hz policy -> pending retract-only request. Never writes a target."""
from mm_native import (ROOT, contract, projection, CoreV4Memory, CausalFeatureStream,
                       ArmKinematics, torch, np, json, hashlib, deque)
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
from scipy.spatial.transform import Rotation
from ac_policy import Response,Lifecycle,V
import time

def tip(fk,cfg,q,upper):
    joints=dict(zip(cfg['joint_names'],q))
    joints.update(zip(OFFICIAL_POLICY_JOINT_ORDER[15:],upper))
    v=[]
    for i,key in enumerate(['left','right']):
        tr=fk.pose(key+'_rubber_hand',joints)
        v.append(tr[:3,3]+tr[:3,:3]@cfg['fixed_tip_offsets_m'][i])
    return np.array(v)

def verify():
    spec=json.loads((ROOT/'R2M_ACTION_CONDITIONED_DECISION_CONTRACT_V2.json').read_bytes())
    digest=spec.pop('sha256')
    if hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=digest:
        raise ValueError('invalid contract')
    for f,h in spec['artifacts'].items():
        if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=h:raise ValueError(f)
    return spec

class Observer:
    def __init__(self,point,normal,error_bound_mm,*,phase=0,method=None):
        self.spec=verify();self.cfg=cfg=contract()
        self.method=method or self.spec['candidate']
        if self.method not in ('D1','D2','G','H','C') or phase not in range(10):raise ValueError('configuration')
        self.point=np.array(point,float);self.n=np.array(normal,float)
        projection(self.point,self.n,np.zeros((2,3)))
        if not 0<=error_bound_mm<=15:raise ValueError('unqualified error bound')
        self.phase=phase;self.fk=ArmKinematics(ROOT/'source/g1.urdf')
        self.encoder=CausalFeatureStream(cfg['feature_names'],cfg['groups'],cfg['joint_names'],
                                        self.fk,cfg,1 if phase else 10)
        self.life=Lifecycle(self.method);self.rule=Response(self.method,self.spec['policy'])
        self.net=self.state=self.prev=self.last=None
        if self.method not in ('G','H'):
            ck='action/D2.pt' if self.method=='D2' else cfg['candidate']
            cp=torch.load(ROOT/ck,map_location='cpu',weights_only=True)
            if cp['feature_names']!=cfg['feature_names'] or cp['sample_dt']!=.05:raise ValueError('invalid schema')
            self.net=CoreV4Memory(cp['feature_names'],cp['feature_groups'],cp['mean'],cp['std'],
                                 memory=True,prediction=False,sample_dt=.05)
            self.net.load_state_dict(cp['model'],strict=True);self.net.eval()
        self.tips=deque(maxlen=5)
    @torch.inference_mode()
    def observe(self,row,*,protected=False,terminal=False):
        if self.life.final:return self.life.final
        t=int(row['step'])
        if self.last is not None and t!=self.last+1:raise ValueError('200 Hz gap')
        if protected:return self.life.boundary(t,guard=True)
        if not row['valid'] or str(row['phase'])!='ADVANCE':raise ValueError('invalid sensor sample')
        if self.last is None:self.life.start=t
        self.last=t
        pose=row['own_pose'];R=pose[:3,:3];g=row['gravity']
        tilt=Rotation.from_euler('xyz',[np.arctan2(-g[1],-g[2]),np.arcsin(np.clip(g[0],-1,1)),0.]).as_matrix()
        self.tips.append(row['fk']@R.T+pose[:3,3])
        d=projection(self.point,self.n,row['fk']@(R@tilt).T+pose[:3,3])
        if d.shape!=(2,) or not np.isfinite(d).all():raise ValueError('invalid depths')
        qualified=bool(min(d)>=85)
        if self.life.boundary(t,terminal='SPATIAL_END' if terminal else None,
                              qualified=qualified and self.method!='C'):return self.life.final
        x=self.encoder.observe(row)
        if (t-self.life.start)%10!=self.phase:return None
        x=np.asarray(x,np.float32).copy();x[V]=(self.tips[-1]-self.tips[0])/.020
        if x.shape!=(241,) or not np.isfinite(x).all() or x[234]!=1 or x[-1]!=1:raise ValueError('invalid features')
        upper=np.asarray(row['upper_ref'])
        def fk(a):return tip(self.fk,self.cfg,row['q'],a)
        u=np.zeros(2) if self.prev is None else (fk(upper)-fk(self.prev))@R.T@self.n*20000
        self.prev=upper.copy()
        score=None
        if self.net is not None:
            out,self.state=self.net.step(torch.from_numpy(x).reshape(1,1,241),self.state)
            score=float(out['p_trav'][0,0])
            if not 0<=score<=1:raise ValueError('invalid score')
        y=self.rule.tick(t,x,d,self.n,u,score)
        token=self.life.propose(t,y,qualified,time.perf_counter_ns())
        return dict(step=t,token=token,request=y,score=score,depth_mm=d.tolist(),u=u.tolist(),authority=False)
