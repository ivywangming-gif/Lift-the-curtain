from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/round4070_g'))
from sim5090_standing_preflight import validate_standing_arguments
import pytest


def test_literal_none_checkpoint_rejected_before_native_run_directory(tmp_path):
    run=tmp_path/'must_not_be_created'
    cmd=[sys.executable,str(ROOT/'scripts/round4070_g/sim5090_falcon_skills.py'),
        '--mode','eval','--run-root',str(run),'--task','standing_probe',
        '--checkpoint','None','--preflight-only']
    result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode!=0 and 'NO_CHECKPOINT' in result.stderr
    assert not run.exists()
    assert 'Simulation App' not in result.stdout


def test_missing_protocol_prevents_native_import_or_startup():
    args=SimpleNamespace(mode='eval',checkpoint=None,standing_protocol=None)
    with pytest.raises(ValueError,match='MISSING_STANDING_INPUT:standing_protocol'):
        validate_standing_arguments(args)
