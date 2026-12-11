"""Capture attention along actual greedy hypotheses, never reference prefixes."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from data import ROOT,TextCodec,read_rows,dump,BOS,EOS
from models import build_model
from generation import generate
from build_figures import FIG,CMAP,INK,BLUE,save


def capture(name,index,device):
    ck=torch.load(ROOT/'results/runs'/name/'best.pt',map_location='cpu',weights_only=False)
    c=TextCodec(ck['config']['tokenizer']);assert c.kind=='word'
    m=build_model(ck['config'],c.sizes).to(device).eval();m.load_state_dict(ck['model'])
    r=read_rows('test')[index];src_ids=c.encode(r['de'],'de');src=torch.tensor([src_ids],device=device)
    with torch.inference_mode():
        ids=generate(m,src)[0];out=ids[1:]
        if EOS in out:out=out[:out.index(EOS)+1]
        inputs=torch.tensor([[BOS]+out[:-1]],device=device)
        if m.kind=='rnn':
            enc=m.encode(src);state=enc['state'];weights=[];conf=[]
            for token in inputs[0]:
                logits,state,a=m.step(token.unsqueeze(0),enc,state)
                weights.append(a[0].float().cpu().numpy());conf.append(float(logits.softmax(-1).max()))
            maps=[np.stack(weights)]
        else:
            layer=m.decoders[-1].cross_attn;layer.record=True
            logits=m(src,inputs);maps=layer.weights[0].numpy();conf=logits.softmax(-1).max(-1).values[0].tolist()
    return {'index':index,'model':name,'source':r['de'],'reference':r['en'].lower(),'prediction':c.decode(ids),
        'source_labels':[c.vocabs['de'][i] for i in src_ids],
        'target_labels':[c.vocabs['en'][i] for i in out],
        'attention':np.asarray(maps).tolist(),'next_token_confidence':conf,
        'prefix_policy':'greedy predicted tokens only, no reference input'}


def main():
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    records=[];fig,axs=plt.subplots(2,3,figsize=(8.4,6.8),layout='constrained')
    for row,index in enumerate([42,137]):
        rnn=capture('gru_additive_s42',index,device);tf=capture('tf_pre_ls_s42',index,device);records.extend([rnn,tf])
        for col,(record,head,title) in enumerate([(rnn,0,'GRU additive'),(tf,0,'Transformer head 1'),(tf,1,'Transformer head 2')]):
            ax=axs[row,col];arr=np.array(record['attention'])[head]
            im=ax.imshow(arr,cmap=CMAP,vmin=0,vmax=1,aspect='auto',interpolation='nearest')
            ax.set(xticks=range(len(record['source_labels'])),xticklabels=record['source_labels'],
                   yticks=range(len(record['target_labels'])),yticklabels=record['target_labels'],
                   title=f'({chr(97+row*3+col)}) #{index} · {title}')
            ax.tick_params(axis='x',labelrotation=65,labelsize=6.8);ax.tick_params(axis='y',labelsize=7)
            ax.set_xlabel('Source German token');ax.set_ylabel('Generated English token' if col==0 else '')
            ax.spines[['top','right','left','bottom']].set_visible(False)
    fig.colorbar(im,ax=axs,shrink=.55,label='Attention weight',pad=.015)
    save(fig,'attention_maps');dump(ROOT/'results/attention_examples.json',records)
    print('Saved attention maps and raw matrices for fixed test indices 42 and 137')

if __name__=='__main__':main()
