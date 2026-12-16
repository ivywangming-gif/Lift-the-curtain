"""Write the independent release contract. Run once after reviewing development results."""
from pathlib import Path
import hashlib,json
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
old='R2M_90MM_DECISION_CONTRACT_V1.json'
cfg=read(old)
sources={'plane90':'de5b3492c45f6653df0383a42d49e1e8c16a7bca','cd08':'89c709abed07d45fc29d4600e741f55b5467b9dc'}
spec=dict(version='R2M_ACTION_CONDITIONED_DECISION_CONTRACT_V2',candidate='D1',
          authority=False,scope='DEVELOPMENT_SHADOW_ONLY',passage=False,
          parent='73c24c4661569d7713fdcc429ac9a1b490dea25f',weights=cfg['candidate'],
          inputs='Inherit ordered 241 names, groups, mean, std, legal_200 and joint_names from '+old,
          clock=dict(physics_hz=200,command_hz=50,observer_hz=20,phase='0..9 fixed prior to ADVANCE',
                     velocity='odometry FK difference t - max(start,t-4), divided by .020 s',
                     filter='position delta over last two observation ticks, divided by .050 s'),
          space=dict(target_mm=90,tolerance_mm=5,max_declared_error_mm=15,
                     depth='1000*n dot (R_odom*tilt(gravity)*fk + translation - p0), frozen visible plane',
                     qualification='both measured estimated depths >=85 simultaneously, no additional hold',
                     declaration='uncertified simulation only. Reject invalid bound. Keep Native independent guard and limits.'),
          policy=read('action/policy.json'),
          same_hand=dict(reference='FK difference in current body pose between executed upper refs at t and t-10, mm/s',
             drive='u and previous u >=20, avg>=30, u-v20>=10, avg-v50>=10, estimated depth >=-15',
             impulse='max abs delta qdot >=.08 or max abs delta effort >=.20 or delta norm tracking >=.002',
             strong='drive and avg-v20>=k and (impulse or prior residual>=10 or residual>=25)',
             weak='drive and residual>=0.5*k and previous v20-v20>=6 and impulse',
             H='any strong',D1='any strong or weak on same hand, AND peak previous <=150ms logit minus current logit >=2',
             D2='D1 rule, alternative weights for diagnostic only',G='no active block',C='frozen V1 contract sequence_3'),
          decision=['independent guard overrides unwritten requests, BLOCKED',
                    'at external end or start +1100 steps: PASSABLE iff qualified else BLOCKED (frozen C uses original fallback)',
                    'active BLOCKED first, else PASSABLE if qualified, else internal CONTINUE'],
          lifecycle=dict(permission='RETRACT_ONLY',callback='ac_native.Observer.observe; life.consume; life.acknowledge',
             valid='only 4*(floor(request_step/4)+1), never same step, available_step<=boundary',
             commit='matching accepted dispatch, target set and write at that boundary. No delayed replay. Retry on fresh input for D/H/G.',
             invalid='technical exclusion and independent safety takeover; no model action'),
          evaluation='first requests retained. Timely B requires proof<=request and hypothetical write strictly before guard. 5 ms compute, zero extra effect by default. No Native benefit claimed.',
          split=read('action/training.json'),selection='held families revisited after contact-free failures, diagnostic only',
          inputs_git=sources,input_manifest={k:digest('data/'+k+'/index.json') for k in sources},
          artifacts={k:digest(k) for k in [old,*cfg['artifacts'],'action/policy.json','ac_native.py','ac_policy.py','action/D2.pt']})
spec['sha256']=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()
Path(spec['version']+'.json').write_bytes((json.dumps(spec,indent=2)+'\n').encode())
print(spec['sha256'])
