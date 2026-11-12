"""Check that V2 retains legal samples without CNN padding or loss contamination."""
import unittest

import numpy as np
import torch

from run_gru_ts2vec_exploratory import DilatedCNNEncoder,hierarchical_contrastive_loss
from train_sim5090_screening_v2 import LengthAwareCNN,variable_hierarchical_loss,selected_inputs


class VariableHistories(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_cnn_matches_unpadded_original_and_ignores_padding(self):
        original,adapter = DilatedCNNEncoder(3,8),LengthAwareCNN(3,8)
        adapter.load_state_dict(original.state_dict())
        x = torch.randn(2,9,3,requires_grad=True)
        lengths = torch.tensor([8,9])
        actual = adapter(x,lengths)
        for i,n in enumerate(lengths.tolist()):
            torch.testing.assert_close(actual[i,:n],original(x[i:i+1,:n],lengths[i:i+1])[0])
        changed = x.detach().clone()
        changed[0,8] = 10000.
        torch.testing.assert_close(actual,adapter(changed,lengths))
        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.equal(x.grad[0,8],torch.zeros(3)))

    def test_hierarchical_loss_retains_equal_length_algorithm(self):
        a,b = torch.randn(3,8,4),torch.randn(3,8,4)
        lengths = torch.tensor([8,8,8])
        torch.testing.assert_close(variable_hierarchical_loss(a,b,lengths),
            hierarchical_contrastive_loss(a,b,lengths))

    def test_hierarchical_loss_excludes_variable_padding(self):
        a,b = torch.randn(3,9,4,requires_grad=True),torch.randn(3,9,4,requires_grad=True)
        lengths = torch.tensor([7,8,9])
        loss = variable_hierarchical_loss(a,b,lengths)
        changed_a,changed_b = a.detach().clone(),b.detach().clone()
        for i,n in enumerate(lengths.tolist()):
            changed_a[i,n:],changed_b[i,n:] = 9000.,-8000.
        torch.testing.assert_close(loss,variable_hierarchical_loss(changed_a,changed_b,lengths))
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue(torch.isfinite(b.grad).all())

    def test_permutation_keeps_every_real_sample_and_padding_outside_history(self):
        z = np.arange(2*5*2,dtype=np.float32).reshape(2,5,2)
        z[0,4] = 0
        valid = np.ones(z.shape,bool)
        valid[0,4] = False
        episodes = [{'observations_sha256':'00000001'},{'observations_sha256':'00000002'}]
        x = selected_inputs(z,valid,np.array(['left','body']),'Time-order permutation',episodes,np.array([4,5]))
        for i,n in enumerate([4,5]):
            self.assertEqual(sorted(x[i,:n,0]),sorted(z[i,:n,0]))
        self.assertTrue(np.array_equal(x[0,4],np.zeros(4)))


if __name__=='__main__':
    unittest.main()
