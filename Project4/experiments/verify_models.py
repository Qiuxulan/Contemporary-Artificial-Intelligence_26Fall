"""Meaningful preflight: causal and padding invariance, trainability, stock/custom parity."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import torch
from models import build_model
from generation import generate

torch.set_num_threads(2);torch.manual_seed(42)
src=torch.tensor([[1,4,5,2,0],[1,6,2,0,0]])
tgt=torch.tensor([[1,7,8,2],[1,9,2,0]])
configs=[{'model':'rnn','cell':c,'attention':a,'bidirectional':b,'embedding':16,'hidden':24,'layers':2,'dropout':0.}
         for c,a,b in [('gru','none',False),('lstm','none',False),('gru','additive',False),('gru','general',False),('gru','additive',True)]]
configs += [{'model':'transformer','dim':16,'heads':2,'ff':32,'layers':2,'dropout':0.,'implementation':impl,'pre_ln':pre}
            for impl in ['torch','custom'] for pre in [False,True]]
for c in configs:
    m=build_model(c,[16,16]);m.eval()
    y=m(src,tgt)
    changed=tgt.clone();changed[:,2:]=torch.tensor([[10,11],[12,13]])
    torch.testing.assert_close(y[:,:2],m(src,changed)[:,:2],atol=2e-5,rtol=2e-5)
    padded=torch.nn.functional.pad(src,(0,3),value=0)
    torch.testing.assert_close(y,m(padded,tgt),atol=2e-5,rtol=2e-5)
    # Optimize a small real next-token objective; ensure gradients and loss respond.
    opt=torch.optim.Adam(m.parameters(),lr=.015)
    losses=[]
    for step in range(30):
        opt.zero_grad();pred=m(src,tgt[:,:-1]);loss=torch.nn.functional.cross_entropy(pred.reshape(-1,16),tgt[:,1:].reshape(-1),ignore_index=0)
        loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        opt.step();losses.append(float(loss.detach()))
    assert losses[-1]<losses[0]*.4,(c,losses[0],losses[-1])
    for beam in [1,4]:
        result=generate(m,src,beam=beam,max_len=8)
        assert len(result)==2 and all(x[0]==1 for x in result)
    print('PASS causal/padding/trainability/generation',c,flush=True)

for pre in [False,True]:
    c={'model':'transformer','dim':16,'heads':2,'ff':32,'layers':2,'dropout':0.,'pre_ln':pre}
    stock=build_model(dict(c,implementation='torch'),[16,16]).eval()
    custom=build_model(dict(c,implementation='custom'),[16,16]).eval()
    custom.src_emb.load_state_dict(stock.src_emb.state_dict());custom.tgt_emb.load_state_dict(stock.tgt_emb.state_dict());custom.output.load_state_dict(stock.output.state_dict())
    for ours,theirs in [(custom.encoders,stock.net.encoder.layers),(custom.decoders,stock.net.decoder.layers)]:
        for a,b in zip(ours,theirs):
            pairs=[(a.self_attn,b.self_attn)]
            if a.decoder:pairs.append((a.cross_attn,b.multihead_attn))
            for oa,sa in pairs:
                for i,proj in enumerate([oa.q,oa.k,oa.v]):
                    proj.weight.data.copy_(sa.in_proj_weight[i*16:(i+1)*16]);proj.bias.data.copy_(sa.in_proj_bias[i*16:(i+1)*16])
                oa.out.load_state_dict(sa.out_proj.state_dict())
            a.ff[0].load_state_dict(b.linear1.state_dict());a.ff[3].load_state_dict(b.linear2.state_dict())
            for i,norm in enumerate(a.norms):norm.load_state_dict(getattr(b,f'norm{i+1}').state_dict())
    custom.enc_norm.load_state_dict(stock.net.encoder.norm.state_dict());custom.dec_norm.load_state_dict(stock.net.decoder.norm.state_dict())
    torch.testing.assert_close(stock(src,tgt),custom(src,tgt),atol=3e-5,rtol=3e-5)
    print('PASS stock/custom same-weight numerical parity, pre_ln=',pre,flush=True)
print('ALL PREFLIGHT CHECKS PASSED',flush=True)
