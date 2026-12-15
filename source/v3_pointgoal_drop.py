"""Causal 150 ms change test for a separately registered A2 policy."""
from collections import deque
from pathlib import Path

from v3_pointgoal_policy import CalibratedObserver, Decision


class DropDecision(Decision):
    def __init__(self, rule):
        super().__init__(rule)
        self.window = deque(maxlen=rule['lag_frames'])

    def tick(self, step, score):
        if super().tick(step, score):
            return self.commit
        if len(self.window) == self.window.maxlen and self.count >= self.rule['first_block_frame']:
            previous = self.window[0]
            if previous > self.rule['prior_above'] and previous - score > self.rule['drop_above']:
                self.commit = dict(decision='BLOCKED', step=step, frame=self.count, score_P=score,
                                   prior_score_P=previous, reason='CAUSAL_SCORE_DROP')
        self.window.append(score)
        return self.commit


def simulate_drop(rows, rule):
    policy = DropDecision(rule)
    for row in rows:
        if policy.tick(row['step'], row['score_P']):
            return policy.commit
    return dict(decision='UNDECIDED')


class DropObserver(CalibratedObserver):
    def __init__(self, spec, joints, kinematics, protocol):
        from sim5090_core_v4_online import read, sha
        super().__init__(spec, joints, kinematics, protocol)
        cert = read(Path(spec['policy']))
        if cert.get('drop_code_sha256') != sha(Path(__file__)) or not cert.get('release_gate_passed'):
            raise ValueError('UNVERIFIED_DROP_POLICY')
        self.policy = DropDecision(cert['rule'])
