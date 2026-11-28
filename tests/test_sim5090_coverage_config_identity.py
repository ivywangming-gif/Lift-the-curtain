"""Physical-equivalence grouping must not erase the executed Scene ID."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
from checkpoint_sim5090_natural_coverage_data import registered_config


def test_scene_aliases_share_split_but_keep_both_execution_identities():
    configs = {scene: dict(physical_config_id=scene, scene_id=scene,
        physical_configuration_group_sha256='same-real-physics', frozen_split='train')
        for scene in ('BI_A01_BASIC_CLOTH', 'BI_B_WALL_NOWALL')}
    row = dict(physical_configuration_group_sha256='same-real-physics')
    for scene, job in configs.items():
        assert registered_config(configs, job, row)['scene_id'] == scene


def test_mismatched_execution_group_is_rejected():
    job = dict(physical_config_id='one', scene_id='actual',
        physical_configuration_group_sha256='physics-one')
    with pytest.raises(ValueError):
        registered_config({'one': job}, job, dict(physical_configuration_group_sha256='other'))
