"""Two-candidate causal decisions: early B in ADVANCE/HOLD, never early P."""
import numpy as np
from sim5090_core_v4_online import CoreV4OnlineRuntime

class R5OnlineRuntime(CoreV4OnlineRuntime):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.method not in ('Causal-TCN','R2-M') or self.spec.get('sequential_policy_revision'):
            raise ValueError('R5_FROZEN_TWO_METHOD_SCOPE')
        self.control_contract.update(schema='EXPA_R5_ONE_WAY_EARLY_B_V1',early_pass_enabled=False,
            early_block_phases=['ADVANCE','HOLD'],history_max_frames=127,input_channels=len(self.names))
        self.minimum_decision_s=float(self.spec.get('minimum_decision_s',.5))
        self.input_records=[]
        if self.spec.get('sensor_stream'):
            from pathlib import Path
            from sim5090_core_v4_online import sha
            if self.spec.get('input_adapter_sha256') and sha(Path(__file__).with_name('sim5090_r2m_sensor_stream.py')) != self.spec['input_adapter_sha256']:
                raise ValueError('R2M_FROZEN_INPUT_ADAPTER_CHANGED')
            from sim5090_r2m_sensor_stream import FeatureStream
            self.encoder=FeatureStream(self.encoder,self.spec['sensor_stream'],
                self.encoder.joint_names,self.encoder.kinematics,self.encoder.protocol)
            self.control_contract['input_revision']=self.spec['sensor_stream']['revision']
            self.control_contract['sensor_assumptions']=self.spec['sensor_stream']

    def observe(self,row):
        import time
        x=self.encoder.observe(row)
        if x is None:return
        t=float(row['time']);phase=str(row['phase'])
        if self.phase_start_s is None:self.phase_start_s=t
        if len(self.input_records)>=127:raise ValueError('R5_COMMON_MAXIMUM_HISTORY_EXCEEDED')
        self.input_records.append(x.copy())
        started=time.perf_counter_ns()
        with self.torch.inference_mode():
            out,self.hidden=self.model.step(self.torch.from_numpy(x).reshape(1,1,-1),self.hidden)
            p=float(out['p_trav'][0,-1])
        ms=(time.perf_counter_ns()-started)/1e6;self.timings_ms.append(ms)
        allowed=self.early_block_enabled and phase in ('ADVANCE','HOLD') and t-self.phase_start_s>=self.minimum_decision_s
        self.block_run=self.block_run+1 if allowed and p<=self.block_threshold else 0
        prior=self.committed
        if self.block_run>=self.persistence_updates:self._commit('BLOCKED','EARLY_BLOCKED_THRESHOLD',t,dict(p_block=1-p))
        result=dict(update_index=len(self.records),physics_step=int(row['step']),simulation_time_s=t,
            elapsed_probe_s=t-self.phase_start_s,phase=phase,p_trav=p,p_block=1-p,method=self.display_name,
            block_persistence=self.block_run,committed_decision=self.committed,
            decision_event=dict(self.committed) if prior is None and self.committed else None,
            inference_time_ms=ms,action='CONTINUE' if self.committed is None else self.committed['decision'])
        self.records.append(result)
        return result

    def metadata(self):
        meta=super().metadata()
        if self.spec.get('status')=='R5_CALIBRATED_DEVELOPMENT_NOT_RISK_CERTIFIED':
            # The base runtime's legacy UNCALIBRATED literal is inappropriate
            # for R5 jobs bound to a saved, actually searched policy.
            meta['scope']=self.spec['status']
        if self.input_records:
            path=self.run_dir/'r5_actual_online_inputs.npz'
            with path.open('wb') as f:
                np.savez_compressed(f,observations=np.stack(self.input_records),feature_names=np.array(self.names),
                    feature_groups=np.array(self.groups),timestamps=np.array([r['simulation_time_s'] for r in self.records]))
            from sim5090_core_v4_online import sha
            meta['actual_input_history']=dict(path=str(path),sha256=sha(path))
        return meta
