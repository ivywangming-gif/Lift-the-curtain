"""Portable integrity, clock and label checks. Never extract producer paths."""
from pathlib import Path
from hashlib import sha256
import io
import json
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent


def digest(b):
    return sha256(b).hexdigest()


def check(row, plan):
    path = ROOT / row['file']
    assert digest(path.read_bytes()) == row['sha256']
    with zipfile.ZipFile(path) as z:
        def doc(key): return json.loads(z.read(key))
        def data(key): return np.load(io.BytesIO(z.read(key)), allow_pickle=False)
        assert len(set(z.namelist())) == len(z.namelist())
        hashes = doc('files.json')
        assert set(z.namelist()) == set(hashes) | {'files.json'}
        for k, h in hashes.items(): assert digest(z.read(k)) == h, k
        audit = doc('offline/audit.json')
        v = doc('offline/verified.json')
        allocation = doc('offline/allocation.json')
        assert allocation == plan['jobs'][row['id']] and not allocation['passage']
        assert row['family'] == allocation['family'] == audit['family']
        assert v['eligible'] and v['split'] == allocation['split'] == 'DEVELOPMENT_ONLY'
        assert v['audit_sha256'] == hashes['offline/audit.json'] and audit['clean']
        assert v['sha256_plan'] == digest((ROOT/'registration.json').read_bytes())
        assert audit['protocol'] == hashes['offline/protocol.json']
        assert audit['physical_id'] == allocation['physical_id'] == row['physical_id']
        assert v['label'] == row['label'] == audit['label'] and not audit['model_applied']
        assert audit['seal']['scene_usd_sha256'] == hashes['offline/scene.usd']
        if row['label'] == 'P':
            w = doc('offline/witness/audit.json')
            assert audit['witness'] == hashes['offline/witness/audit.json'] and w['id'] == allocation['ref']
            assert w['reference'] and w['clean'] and w['passage_proven'] and w['direct_full_body_step']
            assert not w['seal']['exists'] and not audit['seal']['exists']
            assert all(w[k] == audit[k] for k in ('physical_id', 'layers', 'stance'))
            records = doc('offline/witness/ordinary_skill_result.json')['full_body_passage_records']
            assert any(s['step']==w['direct_full_body_step'] and s['full_body'] and s['inside_original_width'] for s in records)
            assert doc('offline/witness/feedback_navigation.json')['stop_window_records'][-1]['settled']
        else:
            assert row['label'] == 'B' and audit['seal']['sealed'] and v['scene']['valid_gap']
            xyz = data('offline/cloth_initial_state.npz')['positions'].astype(float)
            s = audit['seal']; dx = (s['oriented_front_m'] - xyz[:,0] - np.tan(s['skew_rad'])*xyz[:,1])*1000
            assert dx.min()*np.cos(s['skew_rad']) >= 20 and dx.max() <= 60
            np.testing.assert_allclose([dx.min(),dx.max()], v['scene']['gap_x_mm'])
        assert hashes['legal/index.json'] == audit['legal_sha256']
        idx = doc('legal/index.json'); parts = []
        for c in idx['chunks']:
            name = 'legal/' + Path(c['path']).name
            assert hashes[name] == c['sha256']
            with data(name) as chunk:
                assert len(chunk['step']) == c['samples']
                parts.append({k:chunk[k] for k in ('step','time','phase','valid','upper_ref','q_cmd','q')})
        y = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        t = y['step']; assert np.array_equal(t,np.arange(1,len(t)+1)) and np.allclose(y['time'],t*.005)
        a = np.flatnonzero(y['phase']=='ADVANCE'); assert y['valid'][a].all()
        assert np.array_equal(t[a],np.arange(audit['start'],audit['cutoff']+1))
        raw = doc('offline/mm90.json'); f = data('features.npz'); act = data('actions.npz')
        assert not raw['authority'] and not raw['model_applied'] and raw['model']==plan['weights']
        assert hashes['features.npz']==raw['stream_sha256'] and hashes['actions.npz']==v['actions_sha256']
        assert np.array_equal(f['steps'],t[a][raw.get('phase',0)::10])
        assert f['features'].shape==(len(f['steps']),241) and np.isfinite(f['features']).all()
        assert np.array_equal(act['step'],t[a]) and np.array_equal(act['applied_update_step'],4*(a//4))
        assert np.array_equal(act['upper_ref'],y['upper_ref'][a])
        assert np.array_equal(act['depth_mm'],f['depth'][:,1:])
        assert np.array_equal(act['previous_upper_ref'],y['upper_ref'][a-4])
        arm = [idx['joint_names'].index(n) for n in act['arm_names']]
        assert np.array_equal(act['arm_cmd'],y['q_cmd'][a][:,arm])
        q = y['q'][a]
        if 'observed.npz' in hashes:
            assert hashes['observed.npz']==raw['measured_sha256']
            obs=data('observed.npz'); assert np.array_equal(obs['step'],t[a]); q=obs['q']
        np.testing.assert_allclose(act['tracking_error_rad'],act['arm_cmd']-q[:,arm])
        assert doc('plane.json')['exposure_step']==t[a[0]]-1
        return len(a),len(f['steps'])


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        h, name = line.split('  ',1)
        assert digest((ROOT/name).read_bytes())==h, name
    plan=json.loads((ROOT/'registration.json').read_bytes()); doc=json.loads((ROOT/'index.json').read_bytes())
    assert not plan['authority'] and doc['split']=='DEVELOPMENT_ONLY'
    rows=doc['episodes']; assert len({r['id'] for r in rows})==len(rows)==len({r['physical_id'] for r in rows})
    assert {r['id'] for r in rows}=={r['id'] for r in doc['attempts'] if r['eligible']}
    assert {r['file'] for r in rows}=={p.relative_to(ROOT).as_posix() for p in (ROOT/'development').glob('*.zip')}
    counts=[check(row,plan) for row in rows]
    print('Verified',len(rows),'probes,',len(set(row['family'] for row in rows)),'families. ADVANCE and ticks',np.sum(counts,axis=0))
