"""Read-only R2-M streaming observer. This module has no command interface."""
import time
from pathlib import Path

from sim5090_core_v4_online import CausalFeatureStream, read, sha
from sim5090_expa_r5_models import make_model

STATUS = 'DEVELOPMENT_ONLINE_UNCALIBRATED'


def load_network(checkpoint):
    import torch

    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['method'] != 'R2-M' or saved['scope'] != 'DEVELOPMENT_ONLY_NO_POLICY':
        raise ValueError('Requires a development R2-M checkpoint')
    net = make_model('R2-M', saved['feature_names'], saved['feature_groups'], saved['mean'], saved['std'])
    net.load_state_dict(saved['model'])
    return net.eval(), saved


class ShadowObserver:
    def __init__(self, spec, joint_names, kinematics, protocol):
        import torch

        path = Path(spec['checkpoint'])
        if spec['status'] != STATUS or sha(path) != spec['checkpoint_sha256']:
            raise ValueError('Shadow checkpoint identity mismatch')
        self.net, saved = load_network(path)
        self.encoder = CausalFeatureStream(saved['feature_names'], saved['feature_groups'],
                                           joint_names, kinematics, protocol)
        self.context = torch.inference_mode
        self.tensor = torch.from_numpy
        self.rows = []
        self.state = None
        self.spec = spec

    def observe(self, row):
        started = time.perf_counter()
        vector = self.encoder.observe(row)
        if vector is None:
            return
        encoded = time.perf_counter()
        with self.context():
            out, self.state = self.net.step(self.tensor(vector).reshape(1, 1, -1), self.state)
            probability = float(out['p_trav'][0, -1])
        self.rows.append(dict(step=int(row['step']), time_s=float(row['time']), score_P=probability,
                              encode_ms=1000 * (encoded - started),
                              inference_ms=1000 * (time.perf_counter() - encoded)))

    def evidence(self):
        return dict(status=STATUS, checkpoint=self.spec, rows=self.rows,
                    model_commands_applied=0, permission_to_pass=False, reference_label='U')
