import hashlib
import json
from pathlib import Path
import zipfile

root=Path(__file__).resolve().parent
items=json.loads((root/'index.json').read_bytes())['episodes']
assert len(items)==len({e['id'] for e in items})==48
digest=lambda b:hashlib.sha256(b).hexdigest()
for item in items:
    path=root/item['file']
    assert digest(path.read_bytes())==item['sha256'] and item['split']=='DEVELOPMENT_ONLY'
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and digest(z.read('audit.json'))==item['audit_sha256']
        info=json.loads(z.read('decisions.json'))
        assert digest(z.read('features.npz'))==info['stream_sha256']
        assert digest(z.read('legal/index.json'))==item['legal_sha256']
        for c in json.loads(z.read('legal/index.json'))['chunks']:
            assert digest(z.read('legal/'+Path(c['path']).name))==c['sha256']
        r=json.loads(z.read('audit.json'))
        assert r['label']==item['label'] and r['cpu']['agreement']
        if r['label']=='P':
            assert digest(z.read('witness.json'))==r['witness'] and json.loads(z.read('witness.json'))['passage_proven']
        else:assert r['label']=='B' and r['seal']['sealed']
print('Verified 48 development episodes, 16 configurations, 2 families.')
