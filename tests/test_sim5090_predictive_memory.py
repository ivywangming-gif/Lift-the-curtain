"""Mechanism tests: actual time axis, streaming equivalence, no future access."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
import pytest
import torch
from sim5090_natural_gru import InputLayout, ActionConditionedBimanualGRU
from sim5090_predictive_memory import (PredictiveMemoryNetwork, marginal_loss,
    joint_probabilities, response_targets, reflection_signs, choose_cost_action)
from train_sim5090_history_controls_smoke import Control

torch.set_num_threads(1)
NAMES=['q/left_elbow_joint','q/left_shoulder_roll_joint','left/hand_vel/y',
    'q/right_elbow_joint','q/right_shoulder_roll_joint','right/hand_vel/y',
    'base_lin_vel_b/x','executed_base_command/vx']
GROUPS=['left']*3+['right']*3+['body','action']


@pytest.mark.parametrize('memory,prediction',[(False,False),(True,False),(False,True),(True,True)])
def test_causal_stream_padding_and_future(memory,prediction):
    torch.manual_seed(4)
    m=PredictiveMemoryNetwork(NAMES,GROUPS,memory=memory,prediction=prediction,response_indices=(0,3)).eval()
    x=torch.randn(2,47,len(NAMES));lengths=torch.tensor([47,21])
    with torch.no_grad():
        full=m(x,lengths)
        changed=x.clone();changed[:,18:]=torch.randn_like(changed[:,18:])*9
        before=m(changed,lengths)
        torch.testing.assert_close(full['probabilities'][:,:18],before['probabilities'][:,:18],atol=1e-6,rtol=1e-5)
        isolated=m(x[1:2,:21],torch.tensor([21]))
        torch.testing.assert_close(full['final_probabilities'][1],isolated['final_probabilities'][0],atol=1e-6,rtol=1e-5)
        state=None;online=[]
        for t in range(47):
            out,state=m.step(x[:,t],state);online.append(out['probabilities'])
        # Streaming callers submit only valid frames. Compare the valid region;
        # padding is not a physical observation and has no streaming meaning.
        torch.testing.assert_close(full['probabilities'][full['valid']],torch.cat(online,1)[full['valid']],atol=1e-6,rtol=1e-5)
        if memory:
            assert state['memory']['index']==47
            assert len(state['memory']['cache'])==5
        # Per-frame reset is deliberately different; the diagnostic can detect it.
        resets=torch.cat([m.step(x[:,t],None)[0]['probabilities'] for t in range(47)],1)
        assert (full['probabilities']-resets).abs().max()>1e-4


def test_existing_m1_recurrent_path_is_not_reset_per_frame():
    layout=InputLayout.from_features(NAMES,GROUPS)
    torch.manual_seed(11);m=ActionConditionedBimanualGRU(layout).eval()
    x=torch.randn(2,23,8);lengths=torch.tensor([23,11])
    with torch.no_grad():
        full=m(x,lengths,True);a_s=h_s=b_s=None;rows=[]
        for t in range(23):
            frame=x[:,t:t+1]
            action,a_s=m.action_encoder(frame.index_select(-1,m.action_indices),a_s)
            left=torch.cat((frame.index_select(-1,m.left_indices),action),-1)
            right=torch.cat((frame.index_select(-1,m.right_indices),action),-1)
            hands,h_s=m.hand_encoder(torch.cat((left,right),0),h_s);l,r=hands.chunk(2,0)
            body,b_s=m.body_encoder(torch.cat((frame.index_select(-1,m.body_indices),action),-1),b_s)
            l=m.side_head(torch.cat((l,r,body,action),-1)).squeeze(-1)
            # Use the recurrent hand states again for the mirrored order.
            lh,rh=hands.chunk(2,0)
            r=m.side_head(torch.cat((rh,lh,body,action),-1)).squeeze(-1)
            rows.append(torch.stack((l,r,torch.maximum(l,r)),-1))
        torch.testing.assert_close(full,torch.cat(rows,1),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(m(x,lengths)[1],m(x[1:2,:11],torch.tensor([11]))[0])


def test_partial_labels_and_end_mask():
    logits=torch.zeros(3,4)
    y=torch.tensor([[1,-1],[-1,-1],[0,0]])
    torch.testing.assert_close(marginal_loss(logits,y),torch.tensor((.69314718+1.38629436)/2))
    p=joint_probabilities(logits)
    torch.testing.assert_close(p,torch.tensor([[.5,.5,.75]]*3))
    x=torch.arange(600.).reshape(200,3);times=torch.arange(200)*.005
    target,mask=response_targets(x,times,[0,2])
    assert mask.sum(0).tolist()==[180,150,100]
    assert not mask[-1].any()
    torch.testing.assert_close(target[0,0],torch.tensor([60.,60.]))
    assert reflection_signs(NAMES,GROUPS).tolist()==[1,1,1,1,-1,-1,1,1]
    assert choose_cost_action(p,torch.ones(3),torch.tensor([True,False,True]),torch.zeros(3,3,dtype=torch.bool)).tolist()==[3,4,3]


def test_invalid_lengths_rejected():
    m=PredictiveMemoryNetwork(NAMES,GROUPS)
    with pytest.raises(ValueError):m(torch.zeros(1,2,8),torch.tensor([0]))


def test_memory_cache_is_bounded_and_backward_is_finite():
    torch.manual_seed(7)
    m=PredictiveMemoryNetwork(NAMES,GROUPS,memory=True,prediction=True,response_indices=(0,3))
    m.memory.window_steps=20
    x=torch.randn(1,61,8,requires_grad=True)
    out=m(x,torch.tensor([61]));loss=out['joint_logits'].square().mean()+out['response'].square().mean()
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(m.memory.q.weight.grad).all()
    m.eval();state=None;stream=[]
    with torch.no_grad():
        for t in range(61):
            y,state=m.step(x[:,t],state);stream.append(y['probabilities'])
            assert len(state['memory']['cache'])<=2
        torch.testing.assert_close(out['probabilities'],torch.cat(stream,1),atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize('method',['SINGLE_FRAME','CAUSAL_MEAN_STD_TREND','CONCAT_GRU','PER_FRAME_RESET_GRU','LEFT_ONLY','RIGHT_ONLY','BOTH_NO_BODY'])
def test_retrained_controls_use_no_future(method):
    torch.manual_seed(2)
    m=Control(method,NAMES,GROUPS,torch.zeros(8),torch.ones(8)).eval()
    x=torch.randn(37,8);changed=x.clone();changed[20:]=torch.randn_like(changed[20:])*100
    ids=torch.tensor([0,4,12,19])
    with torch.no_grad():
        torch.testing.assert_close(m(x,ids),m(changed,ids),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(m(x,ids),m(x[:20],ids),atol=1e-6,rtol=1e-5)
