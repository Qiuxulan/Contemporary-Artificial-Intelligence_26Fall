"""Autoregressive greedy/beam generation, with no reference tokens as inputs."""
import torch
from torch.nn import functional as F
from data import PAD,BOS,EOS


def gather_state(state,index):
    if state is None:return None
    if isinstance(state,tuple):return tuple(s.index_select(1,index) for s in state)
    return state.index_select(1,index)


@torch.inference_mode()
def generate(model,src,beam=1,alpha=.6,max_len=80):
    model.eval();original=model.encode(src);enc=original;b=src.size(0);device=src.device
    enc={k:v.repeat_interleave(beam,dim=0) for k,v in enc.items() if k!='state' and v is not None}
    if model.kind=='rnn':
        # encode once; initial hidden states need repetition on the batch axis.
        # The original states are obtained alongside the original source memory.
        state=original['state']
        state=tuple(s.repeat_interleave(beam,dim=1) for s in state) if isinstance(state,tuple) else state.repeat_interleave(beam,dim=1)
    else:state=None
    seq=torch.full((b*beam,1),BOS,device=device,dtype=torch.long)
    scores=torch.full((b,beam),float('-inf'),device=device);scores[:,0]=0
    finished=torch.zeros(b,beam,device=device,dtype=torch.bool)
    lengths=torch.zeros(b,beam,device=device,dtype=torch.long)
    for _ in range(max_len):
        if model.kind=='rnn':logits,new_state,_=model.step(seq[:,-1],enc,state)
        else:logits=model.decode(seq,enc)[:,-1];new_state=None
        logp=F.log_softmax(logits.float(),dim=-1).view(b,beam,-1)
        logp[:,:,PAD]=float('-inf');logp[:,:,BOS]=float('-inf')
        # Completed hypotheses remain frozen and emit only EOS with zero extra score.
        logp=logp.masked_fill(finished.unsqueeze(-1),float('-inf'))
        logp[:,:,EOS]=torch.where(finished,torch.zeros_like(scores),logp[:,:,EOS])
        candidates=scores.unsqueeze(-1)+logp
        cand_lengths=lengths+(~finished).long()
        norm=((5+cand_lengths.float())/6).pow(alpha)
        rank=candidates/norm.unsqueeze(-1)
        _,chosen=rank.flatten(1).topk(beam,dim=1)
        vocab=logp.size(-1);parent=chosen//vocab;token=chosen%vocab
        scores=candidates.flatten(1).gather(1,chosen)
        lengths=cand_lengths.gather(1,parent)
        finished=finished.gather(1,parent)|token.eq(EOS)
        index=(parent+torch.arange(b,device=device).unsqueeze(1)*beam).flatten()
        seq=torch.cat([seq.index_select(0,index),token.flatten().unsqueeze(1)],dim=1)
        state=gather_state(new_state,index)
        if finished.all():break
    rank=scores/((5+lengths.float())/6).pow(alpha)
    best=rank.argmax(1)+torch.arange(b,device=device)*beam
    return seq.index_select(0,best).cpu().tolist()
