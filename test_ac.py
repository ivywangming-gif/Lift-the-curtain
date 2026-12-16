import unittest,io,zipfile,json
from ac_policy import *
from ac_native import Observer,ROOT,torch,verify

class Requests(unittest.TestCase):
    def setUp(self):
        self.l=Lifecycle('D1')
        self.i=self.l.propose(100,B,False,1)
    def consume(self,t,**kw):
        return self.l.consume(t,protected=False,terminal=False,**kw)
    def test_same_and_duplicate(self):
        self.assertIsNone(self.consume(100))
        self.assertFalse(self.l.accept(100,self.i))
        self.assertIsNone(self.l.propose(100,P,True))
        self.assertEqual(self.consume(104),'D1_BLOCKED')
        self.assertIsNone(self.consume(104))
        self.assertIsNone(self.l.final)
        e=dict(cause='D1_BLOCKED',dispatch_step=104,target_set_step=104,write_step=104,dispatch_ns=2,target_set_ns=3,write_ns=4)
        with self.assertRaises(ValueError):self.l.acknowledge(dict(e,write_ns=0),self.i)
        self.assertTrue(self.l.acknowledge(e,self.i))
        self.assertFalse(self.l.acknowledge(e,self.i))
        self.assertEqual(self.l.final['label'],B)
    def test_late(self):
        self.assertIsNone(self.consume(108))
        self.assertEqual(self.l.events[0]['resolution']['status'],'EXPIRED_OR_OFF_CLOCK')
        j=self.l.propose(110,P,True,9)
        self.assertFalse(self.l.accept(112,self.i))
        self.assertTrue(self.l.accept(112,j));self.assertTrue(self.l.written(112,j))
        self.assertEqual([p['request']['label'] for p in self.l.events],[B,P])
    def test_delayed(self):
        l=Lifecycle('H');l.propose(103,B,False)
        self.assertIsNone(l.consume(104,protected=False,terminal=False,delay_steps=2))
        self.assertIsNone(l.final);self.assertIsNone(l.pending)
    def test_guard(self):
        self.consume(104)
        self.assertFalse(self.l.written(104,self.i,guard=True))
        self.assertEqual(self.l.final['cause'],'GUARD')
        self.assertFalse(self.l.final['applied'])
    def test_terminal(self):
        self.assertIsNone(self.l.consume(104,protected=False,terminal=True,qualified=True))
        self.assertEqual(self.l.final['label'],P)
        self.assertFalse(self.l.final['applied'])
        l=Lifecycle('G');l.start=100
        self.assertEqual(l.boundary(1200)['label'],B)
    def test_precedence(self):
        self.assertIsNone(self.l.consume(104,protected=True,terminal=True,qualified=True))
        self.assertEqual(self.l.final['cause'],'GUARD')
    def test_deceleration(self):
        for method in ('D1','D2','H'):
            r=Response(method,verify()['policy']);x=np.zeros(241);x[V]=[[.05,0,0],[.05,0,0]]
            self.assertIsNone(r.tick(1,x,np.array([80,77]),np.array([1.,0,0]),np.array([50,50]),.999))
            x[V]=0
            self.assertEqual(r.tick(11,x,np.array([90,85]),np.array([1.,0,0]),np.array([0,10]),.924),P)
    def test_invalid(self):
        with self.assertRaises(ValueError):self.l.propose(110,P,False)
        with self.assertRaises(ValueError):self.l.boundary(90)
    def test_clock(self):
        with self.assertRaises(ValueError):self.l.propose(112,B,False)
    def test_accepted_missing_write(self):
        self.consume(104)
        self.assertFalse(self.l.written(108,self.i))
        self.assertIsNone(self.l.final)

class Raw(unittest.TestCase):
    def test_producer_phase_and_shadow(self):
        torch.set_num_threads(1)
        folder=ROOT/'data/cd08'
        ids=json.loads((folder/'index.json').read_bytes())['episodes']
        runs=json.loads((ROOT/'action/events.json').read_bytes())
        cache=np.load(ROOT/'action/cd08/verified.npz')
        for phase in (0,1,4,7,9):
            e=next(r for r in ids if r['phase']==phase)
            ref=next(r for r in runs if r['id']==e['id'] and r['method']=='D1')
            with zipfile.ZipFile(folder/e['file']) as z:
                doc=lambda k:json.loads(z.read(k+'.json'))
                data=lambda k:np.load(io.BytesIO(z.read(k)))
                plane=doc('plane');o=Observer(plane['point'],plane['normal'],15,phase=phase)
                a=cache[e['id']+'__signals'];d=cache[e['id']+'__depth']
                obs=data('observed.npz') if 'observed.npz' in z.namelist() else {}
                obs={k:obs[k] for k in obs};j=0
                for c in doc('legal/index')['chunks']:
                    raw=data('legal/'+c['path'].split('/')[-1])
                    ix=np.flatnonzero((raw['step']>=e['start'])&(raw['step']<e['cutoff']))
                    if not len(ix):continue
                    vals={k:raw[k] for k in o.cfg['legal_200']}
                    for i in ix:
                        t=int(raw['step'][i]);b=t-e['start']
                        row={k:v[i] for k,v in vals.items()};row.update({k:v[b] for k,v in obs.items()})
                        out=o.observe(row)
                        if not out:continue
                        self.assertEqual(t,a[j,0]);self.assertAlmostEqual(out['score'],a[j,1],places=5)
                        np.testing.assert_allclose(out['depth_mm'],d[b,1:],atol=1e-5)
                        np.testing.assert_allclose(out['u'],a[j,6:8],atol=1e-5)
                        j+=1
                self.assertEqual(j,sum(a[:,0]<e['cutoff']))
                self.assertEqual(o.life.events[0]['request']['step'] if o.life.events else None,ref['first_step'])

if __name__=='__main__':unittest.main(verbosity=2)
