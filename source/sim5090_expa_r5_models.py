"""R5 final two candidates. Extend only the TCN's insufficient time coverage.

Old implementations and weights remain unchanged. 127 frames cover the full
6.0 s ADVANCE +0.3 s HOLD budget at 20 Hz (127 samples including time zero).
"""
import torch
from torch import nn
from sim5090_expa_v2_models import BinarySequenceControl, CoreV4Memory

METHODS=('Causal-TCN','R2-M')
MAX_FRAMES=127

class FullBudgetTCN(BinarySequenceControl):
    def __init__(self,names,groups,mean,std):
        super().__init__('Causal-TCN',names,groups,mean,std)
        # Same width, kernel, residual form and classifier; two extra causal
        # dilation levels are necessary to cover the registered common budget.
        self.blocks=nn.ModuleList([nn.Conv1d(128,128,3,dilation=d) for d in (1,2,4,8,16,32)])

    def step(self,x,state=None,residual=None):
        if x.ndim==2:x=x[:,None]
        if x.shape[1]!=1:raise ValueError('R5_ONE_FRAME_PER_STEP')
        old=(state or {}).get('window')
        hist=x if old is None else torch.cat((old,x),1)
        hist=hist[:,-MAX_FRAMES:]
        out=self(hist,torch.full((len(hist),),hist.shape[1],device=hist.device,dtype=torch.long))
        return out,dict(window=hist)

def make_model(method,names,groups,mean,std,response=None):
    if response:raise ValueError('R5_NO_RESPONSE_AUXILIARY_LOSS')
    if method=='Causal-TCN':return FullBudgetTCN(names,groups,mean,std)
    if method=='R2-M':return CoreV4Memory(names,groups,mean,std,memory=True,prediction=False)
    raise ValueError('R5_ONLY_TCN_AND_R2_M')
