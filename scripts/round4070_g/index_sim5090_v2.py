"""Snapshot and reverify immutable run evidence without rewriting the V1 index."""
import argparse
from pathlib import Path

from run_sim5090_v1 import ROOT,read,write,sha

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    if Path(args.name).name!=args.name:
        raise ValueError('Index name must be a basename')
    dest = OUT/(args.name+'.json')
    report = ROOT/'research/round4070_comprehensive_traversability/sim5090_v2'/(args.name+'_SUMMARY.json')
    if dest.exists() or report.exists():
        raise FileExistsError('Evidence index snapshots are append-only')
    paths = [p for folder in ('g1','native_calibration01','videos','dataset_pilots_v1','paired_dataset_v1','queue_sources','screening')
        for p in (OUT/folder).rglob('*') if p.is_file()]
    paths += list((OUT/'logs').glob('*_launch.json'))
    paths += list(OUT.glob('e1_adapter_diagnostic*.json'))
    paths += list(OUT.glob('candidate_supervision_index*.json'))
    paths += list(OUT.glob('*_cohort*.json'))
    paths += list(OUT.glob('native_parameter_reopen*.json'))
    for pattern in ('recovery400_manifest_v*.json','recovery_native_reopen*.json',
            'recovery400_service_exit_*.json','*observability*.json'):
        paths += list(OUT.glob(pattern))
    rows = [dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
        for p in sorted(set(paths))]
    write(dest,rows)
    bad = [r['path'] for r in read(dest) if sha(ROOT/r['path'])!=r['sha256']]
    if bad:
        raise RuntimeError('Evidence changed during indexing: '+str(bad[:10]))
    old = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v1/raw_evidence_sha256.json'
    if sha(old)!='76f85d1f6b2f525b0e8dd191f7dffda78c4e05643f806a7965c22b4a4a918df1':
        raise ValueError('Historical V1 index changed')
    old_bad = [r['path'] for r in read(old) if sha(ROOT/r['path'])!=r['sha256']]
    if old_bad:
        raise RuntimeError('Historical V1 evidence changed: '+str(old_bad[:10]))
    result = dict(schema='round4070-g.sim5090.raw-index.v2',path=str(dest.relative_to(ROOT)),
        indexer_sha256=sha(__file__),
        sha256=sha(dest),files=len(rows),bytes=sum(r['bytes'] for r in rows),reverified_all=True,
        historical_v1_index_sha256=sha(old),historical_v1_files_verified=len(read(old)),historical_v1_changed=0,
        scope='Immutable run folders and launch records at this checkpoint; mutable queue state and aggregate logs excluded. '
            'Large raw trials, ONNX, NPZ and MP4 stay outside Git; no historical file recreated.')
    write(report,result)
    print(result)


if __name__=='__main__':
    main()
