"""Sequential policy shared by frozen calibration replay and online A2."""
import math


class Decision:
    def __init__(self, rule):
        self.rule=rule
        self.count=0
        self.high=0
        self.last_step=None
        self.commit=None

    def tick(self,step,score):
        if self.commit:return self.commit
        if not math.isfinite(score) or not 0<=score<=1:
            raise ValueError('INVALID_R2M_PROBABILITY')
        if self.last_step is not None and step-self.last_step!=10:
            raise ValueError('NONCONTIGUOUS_20HZ_MONITOR')
        self.last_step=step
        self.count+=1
        p=self.rule
        self.high=(self.high+1 if p['pass_above'] is not None and self.count>=p['first_pass_frame']
                   and score>p['pass_above'] else 0)
        if p['block_below'] is not None and self.count>=p['first_block_frame'] and score<p['block_below']:
            decision='BLOCKED'
        elif self.high>=p['consecutive_pass_frames']:
            decision='PASSABLE'
        else:return None
        self.commit=dict(decision=decision,step=step,frame=self.count,score_P=score)
        return self.commit


def simulate(rows,rule):
    policy=Decision(rule)
    for item in rows:
        if policy.tick(item['step'],item['score_P']):return policy.commit
    return dict(decision='UNDECIDED')


def select_rule(plan,episodes):
    p=plan['policy']
    valid=[]
    for high in [None,*p['pass_above']]:
        for low in [None,*p['block_below']]:
            rule={key:p[key] for key in ('first_pass_frame','first_block_frame','consecutive_pass_frames')}
            rule.update(pass_above=high,block_below=low)
            outcomes={key:simulate(e['scores'],rule) for key,e in episodes.items()}
            if any(x['decision'] not in ('UNDECIDED',episodes[k]['label']) for k,x in outcomes.items()):continue
            pas=sum(x['decision']=='PASSABLE' for x in outcomes.values())
            block=sum(x['decision']=='BLOCKED' for x in outcomes.values())
            if (not pas and high is not None) or (not block and low is not None):continue
            valid.append(((pas+block,high or 0,-(low or 0)),rule,outcomes))
    _,rule,outcomes=max(valid,key=lambda item:item[0])
    return rule,outcomes


class CalibratedObserver:
    def __init__(self,spec,joints,kinematics,protocol):
        from pathlib import Path
        from sim5090_core_v4_online import read, sha
        from v3_shadow import ShadowObserver,STATUS
        path=Path(spec['policy'])
        cert=read(path)
        if (sha(path)!=protocol['experiment_b_v1']['policy_sha256'] or
                cert['schema']!='POINTGOAL_A2_POLICY_V1' or cert['policy_code_sha256']!=sha(Path(__file__))
                or cert['checkpoint_sha256']!=sha(Path(spec['checkpoint']))):
            raise ValueError('UNVERIFIED_CALIBRATION')
        self.stream=ShadowObserver(dict(status=STATUS,checkpoint=spec['checkpoint'],
            checkpoint_sha256=cert['checkpoint_sha256']),joints,kinematics,protocol)
        self.policy=Decision(cert['rule'])
        self.applied=None
        self.certificate=sha(path)

    def observe(self,row):
        before=len(self.stream.rows)
        self.stream.observe(row)
        if len(self.stream.rows)>before:
            record=self.stream.rows[-1]
            self.policy.tick(record['step'],record['score_P'])

    def apply(self,step):
        if self.applied or not self.policy.commit:return False
        delay=step-self.policy.commit['step']
        if not 0<=delay<=4:raise ValueError('STALE_MODEL_COMMAND')
        self.applied=dict(self.policy.commit,command_step=step,delay_ms=5*delay)
        return True

    def evidence(self):
        return dict(status='INDEPENDENT_ENGINEERING_CALIBRATION_ONLY',method='R2-M',
            checkpoint_sha256=self.stream.spec['checkpoint_sha256'],policy_sha256=self.certificate,
            rows=self.stream.rows,first_threshold=self.policy.commit,applied=self.applied,
            model_commands_applied=int(bool(self.applied)),formal=False)
