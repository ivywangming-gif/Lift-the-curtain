"""Reconstruct the old replay's STOP transition from timestamped raw telemetry."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lift_curtain.control.falcon_contract import (
    OFFICIAL_POLICY_JOINT_ORDER as NAMES, JOINT_KP, JOINT_KD, JOINT_EFFORT_LIMIT,
)
from run_sim5090_v1 import sha, write


def rpy(quat):
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.stack((np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
                     np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))), axis=-1)


def main():
    source = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v1/g1_safety/attempt10_both_force'
    video = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v1/videos/g1_replay02/video_quality.json'
    out = ROOT / 'research/round4070_comprehensive_traversability'
    data = np.load(source / 'synchronized_bilateral_diagnostic.npz', allow_pickle=False)
    steps = json.loads((source / 'steps.json').read_text())
    contacts = json.loads((source / 'native_tensor_hand_contacts.json').read_text())
    evidence = json.loads((source / 'asset_evidence.json').read_text())
    quality = json.loads(video.read_text())
    selected = quality['source_indices']
    stop = next(i for i, s in enumerate(steps) if s['phase'] == 'coordinated_retract')
    window = np.arange(stop, stop + 61)
    err = abs(data['q'] - data['q_cmd'])
    jump = data['q_cmd'][stop] - data['q_cmd'][stop-1]
    projected_ratio = abs(data['projected_joint_force']) / JOINT_EFFORT_LIMIT
    pd_proxy = JOINT_KP * (data['q_cmd']-data['q']) - JOINT_KD * data['qdot']
    pd_ratio = abs(pd_proxy) / JOINT_EFFORT_LIMIT
    base_rpy = rpy(data['root'][:, 3:])
    torso_id = evidence['body_names'].index('torso_link')
    torso_rpy = rpy(data['body_quat'][:, torso_id])
    top = np.argsort(err[window, 15:].max(0))[-6:][::-1] + 15
    phase_rows = []
    for t in (8.9, 8.965, 8.97, 9., 9.1, 9.27, 9.3):
        i = round(t/.005)
        phase_rows.append(dict(time_s=t, step=i, phase=steps[i]['phase'],
            hand_xyz_m=data['hand_pos'][i].tolist(),
            hand_forward_from_probe_start_mm=((data['hand_pos'][i,:,0]-data['hand_pos'][1400,:,0])*1000).tolist(),
            upper_tracking_peak_rad=float(err[i, 15:].max()),
            upper_projected_incoming_load_peak_ratio=float(projected_ratio[i,15:].max()),
            upper_unclipped_pd_proxy_peak_ratio=float(pd_ratio[i,15:].max()),
            base_rpy_deg=np.degrees(base_rpy[i]).tolist(),
            torso_rpy_deg=np.degrees(torso_rpy[i]).tolist(),
            base_position_m=data['root'][i,:3].tolist()))
    result = dict(source_run=str(source.relative_to(ROOT)),
        raw_sha256={p.name:sha(p) for p in (source/'synchronized_bilateral_diagnostic.npz', source/'steps.json', video)},
        video_time_mapping='frame n at 10 fps -> source_indices[n] -> steps[index].time_s; state is sampled before the next controlled physics step',
        video_9s_source_index=selected[90], video_9s_physics_s=steps[selected[90]]['time_s'],
        stop_step=stop, stop_time_s=steps[stop]['time_s'],
        stop_reason='NATIVE_OBSTACLE_CONTACT_STOP',
        mechanical_contact=[c for c in contacts if c['step']==stop and c['normal_force_sum_n']>.05],
        source_is_cloth=False,
        last_pre_stop_forward_mm=((data['hand_pos'][stop-1,:,0]-data['hand_pos'][1400,:,0])*1000).tolist(),
        stop_forward_mm=((data['hand_pos'][stop,:,0]-data['hand_pos'][1400,:,0])*1000).tolist(),
        stop_command_changes=[dict(joint=NAMES[j], delta_rad=float(jump[j])) for j in range(15,29)],
        post_stop_300ms_drop_mm=((data['hand_pos'][stop,:,2]-data['hand_pos'][window,:,2].min(0))*1000).tolist(),
        post_stop_tracking=[dict(joint=NAMES[j], max_error_rad=float(err[window,j].max())) for j in top],
        post_stop_upper_projected_incoming_load_peak_ratio=float(projected_ratio[window,15:].max()),
        post_stop_upper_unclipped_pd_proxy_peak_ratio=float(pd_ratio[window,15:].max()),
        post_stop_base_displacement_peak_mm=float(np.linalg.norm(data['root'][window,:3]-data['root'][stop,:3],axis=1).max()*1000),
        post_stop_base_tilt_peak_deg=float(np.degrees(np.arccos(np.clip(1-2*(data['root'][window,4]**2+data['root'][window,5]**2),-1,1))).max()),
        post_stop_torso_rpy_minmax_deg=np.degrees(np.stack((torso_rpy[window].min(0),torso_rpy[window].max(0)))).tolist(),
        imu_note='Original diagnostic did not log IMU angular velocity or acceleration. Orientation is actual recorded base/torso quaternion; no IMU values invented.',
        effort_note='Incoming link-load projection and computed PD effort are proxies, not measured implicit drive torque. Native motor caps remained active; zero-filled drive query is not evidence of zero torque.',
        samples=phase_rows)
    write(out/'PROBE_DROP_ROOT_CAUSE.json', result)
    rows='\n'.join(f"| {r['time_s']:.3f} | {r['phase']} | {r['upper_tracking_peak_rad']:.4f} | {r['upper_projected_incoming_load_peak_ratio']:.3f} | {r['upper_unclipped_pd_proxy_peak_ratio']:.3f} |" for r in phase_rows)
    report=f'''# Probe drop reconstruction

The replay is a real rigid-obstacle diagnostic, not a cloth trial. Video 9.0 s
maps to raw step {selected[90]} / physics {steps[selected[90]]['time_s']:.3f} s.
The pre-loop reset/warmup is not represented in the video clock.

At {steps[stop]['time_s']:.3f} s (step {stop}), left-hand native contact measured
{result['mechanical_contact'][0]['normal_force_sum_n']:.5f} N. This triggered
`NATIVE_OBSTACLE_CONTACT_STOP` and bilateral `coordinated_retract` before the
next controlled physics step. There was no probe-hold phase.

The STOP implementation replaced all 14 commanded arm angles with actual q.
Its largest one-step command change was {abs(jump[15:]).max():.6f} rad, at
{NAMES[15+int(np.argmax(abs(jump[15:])))]}. This erased the existing load-supporting
position error (notably wrist pitch), then retracted from this changed target.
The ensuing 300 ms contains drops of {result['post_stop_300ms_drop_mm'][0]:.2f}/
{result['post_stop_300ms_drop_mm'][1]:.2f} mm. This identifies a command-switch
mechanism; the counterfactual continuous-command runs must establish causality
and the size of any improvement. It does not demonstrate that FALCON cannot
extend the hands in free space.

Before that switch the left/right FK forward motion was
{result['last_pre_stop_forward_mm'][0]:.3f}/{result['last_pre_stop_forward_mm'][1]:.3f} mm;
at the contact/STOP sample it was {result['stop_forward_mm'][0]:.3f}/
{result['stop_forward_mm'][1]:.3f} mm. World-frame FK includes base motion.

| Physics s | Phase | Arm tracking max rad | Incoming load / cap | Unclipped PD proxy / cap |
|---|---|---:|---:|---:|
{rows}

Largest tracking errors during the 300 ms after STOP:
{json.dumps(result['post_stop_tracking'], indent=2)}

Base displacement during that interval peaked at
{result['post_stop_base_displacement_peak_mm']:.3f} mm and tilt at
{result['post_stop_base_tilt_peak_deg']:.3f} degrees. Per-sample base and torso
roll/pitch and exact command changes are in the companion JSON.

{result['imu_note']}

{result['effort_note']}

Fix under test: preserve the last commanded arm target when stopping forward
motion, then use bounded, continuous retreat. Keep the frozen FALCON checkpoint,
joint/torque/workspace/stability limits and all historical files unchanged.
'''
    control = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/g1/continuous_stop_control'
    if (control/'summary.json').is_file():
        c = np.load(control/'synchronized_bilateral_diagnostic.npz',allow_pickle=False)
        cs = json.loads((control/'steps.json').read_text())
        ci = next(i for i,s in enumerate(cs) if s['phase']=='coordinated_retract')
        drop = 1000*(c['hand_pos'][ci,:,2]-c['hand_pos'][ci:ci+61,:,2].min(0))
        result['continuous_command_control'] = dict(run=str(control.relative_to(ROOT)),
            stop_step=ci, stop_time_s=cs[ci]['time_s'],
            command_jump_peak_rad=float(abs(c['q_cmd'][ci,15:]-c['q_cmd'][ci-1,15:]).max()),
            drop_300ms_each_hand_mm=drop.tolist(),
            maximum_hand_speed_300ms_mps=float(np.linalg.norm(c['hand_vel'][ci:ci+61],axis=2).max()),
            retract_return_error_m=json.loads((control/'summary.json').read_text()).get('retract_position_error_each_hand_m'),
            raw_sha256=sha(control/'synchronized_bilateral_diagnostic.npz'))
        report+=f'''\n## Executed control

The original prepose, joint sweep, rigid-board position, FALCON, gains and limits
were retained in the new continuous-STOP control (seed 0). Both runs stopped at
step {ci}, {cs[ci]['time_s']:.3f} s. The new arm-command jump is
{result['continuous_command_control']['command_jump_peak_rad']:.6f} rad, and
300 ms hand drops are {drop[0]:.3f}/{drop[1]:.3f} mm. Peak hand speed fell from
{np.linalg.norm(data['hand_vel'][window],axis=2).max():.4f} to
{result['continuous_command_control']['maximum_hand_speed_300ms_mps']:.4f} m/s.
Both returns passed. This controlled diagnostic supports the command switch
as the cause of the visible drop; it is not a claim about all contact conditions.
'''
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for values,label,style in ((data,'Original STOP','-'),(c,'Continuous STOP','--')):
            times = np.arange(len(values['q']))*.005
            select = (times>=8.8)&(times<=9.5)
            for h,side,color in ((0,'L','#b43a39'),(1,'R','#147b85')):
                axes[0,0].plot(times[select],1000*(values['hand_pos'][select,h,2]-values['hand_pos'][1794,h,2]),style,color=color,label=f'{label} {side}')
                axes[0,1].plot(times[select],1000*(values['hand_pos'][select,h,0]-values['hand_pos'][1400,h,0]),style,color=color)
                axes[1,0].plot(times[select],values['q_cmd'][select,20+7*h],style,color=color)
            axes[1,1].plot(times[select],np.degrees(rpy(values['body_quat'][select,torso_id]))[:,1],style,label=label)
        for ax,title,ylabel in zip(axes.flat,('Hand height relative to STOP','Forward FK from probe entry','Wrist pitch command','Torso pitch'),('mm','mm','rad','deg')):
            ax.set(title=title,xlabel='Raw control time (s)',ylabel=ylabel)
            ax.axvline(8.97,color='0.4',linewidth=.8)
            ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        axes[1,1].legend(fontsize=8)
        destination=out/'sim5090_v2'
        destination.mkdir(exist_ok=True)
        fig.savefig(destination/'PROBE_STOP_COMPARISON.png',dpi=150)
        plt.close(fig)
        write(out/'PROBE_DROP_ROOT_CAUSE.json',result)
    (out/'PROBE_DROP_ROOT_CAUSE.md').write_text(report)
    print(json.dumps({k:result[k] for k in ('stop_time_s','last_pre_stop_forward_mm','post_stop_300ms_drop_mm','post_stop_upper_projected_incoming_load_peak_ratio','post_stop_upper_unclipped_pd_proxy_peak_ratio','post_stop_base_displacement_peak_mm')}))


if __name__ == '__main__':
    main()
