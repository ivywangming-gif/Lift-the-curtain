"""Physical, file and matching-family identities; no Kit or queue mutations.

Frozen legacy IDs remain aliases. Semantic physical fingerprints exclude source
names. Family fingerprints also exclude wall presence/distance and placement,
so matching conditions, source aliases and repeated seeds cannot cross splits.
"""
import copy
import hashlib
import json
from pathlib import Path

REVISION = 'EXPA_PHYSICAL_FILE_FAMILY_REGISTRY_V2'
PHYSICAL_FIELDS = ('geometry', 'physics', 'topology', 'sheets', 'wall', 'door')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def identities(scene):
    physical = {k: copy.deepcopy(scene[k]) for k in PHYSICAL_FIELDS if k in scene}
    outer = copy.deepcopy(physical)
    outer.pop('wall', None)
    for g in [outer.get('geometry', {})] + [s.get('geometry', {}) for s in outer.get('sheets', [])]:
        for key in ('center_x_m', 'center_y_m'):
            g.pop(key, None)
    return dict(physical_fingerprint=digest(physical), outer_physical_fingerprint=digest(outer))


def changed_scene(scene, overrides=None):
    result = copy.deepcopy(scene)
    for section, values in (overrides or {}).items():
        if section not in PHYSICAL_FIELDS or not isinstance(values, dict):
            raise ValueError('UNSUPPORTED_EXPA_PHYSICAL_OVERRIDE:' + section)
        result.setdefault(section, {}).update(copy.deepcopy(values))
    result.pop('physical_config_id', None)
    return result


def asset_path(directory, family, config_id, asset, read):
    """Retain the legacy path if identical; never overwrite different bytes."""
    legacy = Path(directory) / f'{family}_{config_id}.json'
    if not legacy.exists() or read(legacy) == asset:
        return legacy
    # Source/family annotations affect full-file identity, never physical ID.
    return Path(directory) / f'{family}_{config_id}_file_{digest(asset)[:16]}.json'


def validate_partitions(items, read):
    physical, outer = {}, {}
    for item in items:
        scene = read(Path(item['scene_config']))['scene_config']
        ids = identities(scene)
        for table, key in ((physical, ids['physical_fingerprint']),
                           (outer, ids['outer_physical_fingerprint'])):
            previous = table.get(key)
            if previous is not None and previous != item['split']:
                raise ValueError('EXPA_PHYSICAL_OR_MATCHED_OUTER_SPLIT_LEAKAGE:' + item['id'])
            table[key] = item['split']
    return dict(physical_conditions=len(physical), outer_families=len(outer),
                metadata_names_are_not_independent_physics=True)
