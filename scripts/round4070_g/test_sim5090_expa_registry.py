"""Registration invariants that previously stopped real physics expansion."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from sim5090_expa_registry import asset_path, changed_scene, digest, identities, validate_partitions


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.scene=dict(scene_id='A',name='source name',geometry=dict(kind='surface',center_x_m=.72,width_m=1.4),
                        physics=dict(density=126.),topology=dict(kind='TOP_EDGE'),wall=None)

    def test_physical_change_precedes_digest_without_source_mutation(self):
        old=copy.deepcopy(self.scene);far=changed_scene(old,{'geometry':{'center_x_m':1.35}})
        self.assertEqual(old,self.scene)
        self.assertNotEqual(identities(old)['physical_fingerprint'],identities(far)['physical_fingerprint'])
        self.assertEqual(identities(old)['outer_physical_fingerprint'],identities(far)['outer_physical_fingerprint'])

    def test_metadata_alias_does_not_create_independent_physics(self):
        alias=dict(self.scene,scene_id='B',name='other legal source')
        self.assertEqual(identities(self.scene),identities(alias))

    def test_walls_share_outer_family_but_not_physical_condition(self):
        wall=dict(self.scene,wall=dict(initial_gap_m=.06,thickness_m=.04))
        self.assertEqual(identities(wall)['outer_physical_fingerprint'],identities(self.scene)['outer_physical_fingerprint'])
        self.assertNotEqual(identities(wall)['physical_fingerprint'],identities(self.scene)['physical_fingerprint'])

    def test_full_file_identity_preserves_frozen_origin(self):
        with tempfile.TemporaryDirectory()as tmp:
            read=lambda p:json.loads(Path(p).read_text())
            original=dict(scene_config=self.scene,core_provenance={'family':'first'})
            p=Path(tmp)/'S1_same.json';p.write_text(json.dumps(original));before=p.read_bytes()
            revised=dict(original,core_provenance={'family':'second'})
            target=asset_path(tmp,'S1','same',revised,read)
            self.assertNotEqual(p,target);self.assertEqual(p.read_bytes(),before)
            target.write_text(json.dumps(revised))
            self.assertEqual(target,asset_path(tmp,'S1','same',revised,read))

    def test_matching_wall_cannot_cross_split_under_different_name(self):
        scenes={'a':dict(scene_config=self.scene),'b':dict(scene_config=dict(self.scene,wall={'initial_gap_m':.02}))}
        items=[dict(id='A',scene_config='a',split='train'),dict(id='B',scene_config='b',split='test')]
        with self.assertRaisesRegex(ValueError,'SPLIT_LEAKAGE'):validate_partitions(items,lambda p:scenes[str(p)])
        items[1]['split']='train';self.assertEqual(validate_partitions(items,lambda p:scenes[str(p)])['outer_families'],1)


if __name__=='__main__':unittest.main()
