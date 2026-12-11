"""Publication figures from actual logs; assignment palette throughout."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from data import ROOT

INK='#050C12';LIGHT='#B5D5DA';CYAN='#58C0DB';BLUE='#166DA6';NAVY='#063467'
COLORS=[NAVY,BLUE,CYAN,INK,LIGHT]
FIG=ROOT/'report/figures';FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.titlesize':10.5,'axes.labelsize':9.5,
 'xtick.labelsize':8,'ytick.labelsize':8,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':INK,
 'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
 'grid.color':LIGHT,'grid.alpha':.55,'axes.axisbelow':True,'savefig.facecolor':'white',
 'legend.frameon':False,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42})
CMAP=LinearSegmentedColormap.from_list('assignment',[ '#FFFFFF',LIGHT,CYAN,BLUE,NAVY,INK])
LABELS={'gru_base':'GRU fixed context','tf_base':'Transformer baseline','gru_additive':'GRU + additive attn',
        'tf_pre_ls':'Custom Pre-LN + LS','tf_bpe':'Custom Pre-LN + LS + BPE'}


def save(fig,name):
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(FIG/f'{name}.png',dpi=230,bbox_inches='tight')
    plt.close(fig)


def architecture():
    fig,axs=plt.subplots(2,1,figsize=(8.2,3.7),layout='constrained')
    for ax in axs:ax.set(xlim=(0,10),ylim=(-.2,2.3));ax.axis('off')
    def box(ax,x,y,w,text,color=LIGHT):
        ax.add_patch(FancyBboxPatch((x,y),w,.65,boxstyle='round,pad=0.07',facecolor=color,edgecolor=NAVY,lw=1))
        ax.text(x+w/2,y+.325,text,ha='center',va='center',fontsize=9,color='white' if color in [BLUE,NAVY,INK] else INK)
    def arrow(ax,x,y,xx,yy):ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops={'arrowstyle':'->','color':BLUE,'lw':1.4})
    a=axs[0];a.text(0,2.05,'(a) Recurrent encoder–decoder: fixed context and attention',weight='bold')
    box(a,.1,.9,1.1,'German\ntokens');box(a,1.7,.9,1.6,'Embedding\n256');box(a,3.8,.9,1.6,'GRU encoder\n2 × 384',CYAN)
    box(a,6.1,.9,1.7,'GRU decoder\n2 × 384',BLUE);box(a,8.4,.9,1.4,'English\nsoftmax',NAVY)
    for x,xx in [(1.25,1.6),(3.35,3.7),(5.45,6),(7.85,8.3)]:arrow(a,x,1.22,xx,1.22)
    a.text(5.75,1.78,'final state',ha='center',fontsize=8)
    box(a,3.8,0,1.6,'All source states',LIGHT);box(a,6.1,0,1.7,'Optional attention',CYAN)
    arrow(a,4.6,.86,4.6,.73);arrow(a,5.45,.33,6,.33);arrow(a,6.95,.73,6.95,.86)
    a.text(8.95,.25,'BOS → token → … → EOS',fontsize=7.2,ha='center')
    a=axs[1];a.text(0,2.05,'(b) Transformer: parallel teacher forcing; causal autoregressive generation',weight='bold')
    box(a,.1,.9,1.1,'German\ntokens');box(a,1.7,.9,1.6,'Embedding\n+ sinusoidal PE');box(a,3.8,.9,1.6,'Encoder × 3\nMHA → FFN',CYAN)
    box(a,6.1,.9,1.7,'Decoder × 3\nMHA → CA → FFN',BLUE);box(a,8.4,.9,1.4,'English\nsoftmax',NAVY)
    for x,xx in [(1.25,1.6),(3.35,3.7),(5.45,6),(7.85,8.3)]:arrow(a,x,1.22,xx,1.22)
    a.text(5.75,1.78,'cross-attention',ha='center',fontsize=8)
    box(a,5.9,0,2.1,'Previous English + PE');arrow(a,6.95,.73,6.95,.86)
    a.text(.1,.3,'d = 256  |  4 heads  |  FFN = 512\nResidual + LayerNorm after each sublayer',fontsize=8.7)
    save(fig,'architecture')


def read(name,kind):return json.loads((ROOT/'results/runs'/name/f'{kind}.json').read_text())


def training():
    families=list(LABELS);fig,axs=plt.subplots(2,3,figsize=(8.4,5.8),layout='constrained')
    panels=[('train_nll','Training NLL','Epoch'),('val_nll','Validation NLL','Epoch'),('val_bleu4','Validation BLEU-4','Epoch'),
            ('val_bleu4','Validation BLEU-4','Training minutes'),('grad_norm_mean','Mean pre-clip gradient norm','Epoch')]
    for j,(key,title,xlabel) in enumerate(panels):
        ax=axs.flat[j]
        for k,family in enumerate(families):
            histories=[read(f'{family}_s{seed}','history') for seed in [42,43,44]]
            if j==3:
                for si,h in enumerate(histories):ax.plot([r['cumulative_train_seconds']/60 for r in h],[r[key] for r in h],color=COLORS[k],alpha=.9 if si==0 else .25,lw=1.6 if si==0 else .8)
            else:
                n=min(map(len,histories));arr=np.array([[r[key] for r in h[:n]] for h in histories])
                mean=arr.mean(axis=0);sd=arr.std(axis=0,ddof=1)
                ax.plot(np.arange(1,n+1),mean,color=COLORS[k],label=LABELS[family],lw=1.5,
                        linestyle=['-','--','-','-.',':'][k])
                ax.fill_between(np.arange(1,n+1),mean-sd,mean+sd,color=COLORS[k],alpha=.12)
        ax.set(xlabel=xlabel,ylabel=title,title=f'({chr(97+j)}) {title}');ax.grid(True)
        if j==4:ax.set_yscale('log')
    ax=axs.flat[5]
    means=[];sds=[]
    for family in families:
        values=[]
        for seed in [42,43,44]:
            h=read(f'{family}_s{seed}','history')
            values.append(sum(x['train_tokens'] for x in h)/sum(x['train_seconds'] for x in h))
        means.append(np.mean(values)/1000);sds.append(np.std(values,ddof=1)/1000)
    bars=ax.barh(np.arange(5),means,xerr=sds,color=COLORS,edgecolor=INK,lw=.4)
    ax.set(yticks=np.arange(5),yticklabels=['GRU','TF','GRU+attn','TF Pre+LS','TF BPE'],xlabel='Training target ktokens/s',title='(f) Training throughput')
    ax.grid(axis='x');ax.invert_yaxis()
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3)
    save(fig,'training_dynamics')


def performance():
    seeds=json.loads((ROOT/'results/seed_summary.json').read_text());families=list(LABELS)
    fig,axs=plt.subplots(2,2,figsize=(8.4,5.7),layout='constrained')
    ax=axs[0,0];metrics=['bleu1','bleu2','bleu4','rougeL'];x=np.arange(4)
    for k,f in enumerate(families):
        y=[seeds[f]['metrics'][m]['mean'] for m in metrics];e=[seeds[f]['metrics'][m]['sd'] for m in metrics]
        ax.errorbar(x+(k-2)*.13,y,yerr=e,color=COLORS[k],marker=['o','s','^','D','v'][k],capsize=2,lw=1,label=LABELS[f])
    ax.set(xticks=x,xticklabels=['BLEU-1','BLEU-2','BLEU-4','ROUGE-L'],ylabel='Score (0–100)',title='(a) Lexical overlap · mean ± SD');ax.grid(axis='y')
    ax=axs[0,1];means=[seeds[f]['metrics']['bertscore_f1']['mean'] for f in families];sd=[seeds[f]['metrics']['bertscore_f1']['sd'] for f in families]
    for i,(m,e) in enumerate(zip(means,sd)):
        ax.errorbar(m,i,xerr=e,color=COLORS[i],capsize=3,lw=1.3)
        ax.scatter(m,i,color=COLORS[i],edgecolor=INK,s=40,marker=['o','s','^','D','v'][i],zorder=3)
        ax.text(m+e+.003,i,f'{m:.4f}',va='center',fontsize=8)
    ax.set(yticks=np.arange(5),yticklabels=['GRU','TF','GRU+attn','TF Pre+LS','TF BPE'],xlim=(min(means)-.025,max(means)+.035),
           xlabel='Mean sentence F1',title='(b) DeBERTa-large-MNLI BERTScore');ax.invert_yaxis();ax.grid(axis='x')
    ax=axs[1,0]
    for k,f in enumerate(families):
        xs=[];ys=[]
        for s in [42,43,44]:
            xs.append(read(f'{f}_s{s}','finished')['train_seconds']/60);ys.append(read(f'{f}_s{s}','eval_greedy')['metrics']['bleu4'])
        ax.scatter(xs,ys,color=COLORS[k],edgecolors=INK,s=38,marker=['o','s','^','D','v'][k],label=LABELS[f])
    large=read('tf_large_bpe_s42','eval_greedy');done=read('tf_large_bpe_s42','finished')
    ax.scatter([done['train_seconds']/60],[large['metrics']['bleu4']],s=105,marker='*',color=BLUE,edgecolors=INK)
    ax.annotate('41.7M TF',xy=(done['train_seconds']/60,large['metrics']['bleu4']),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Total training minutes',ylabel='Test BLEU-4',title='(c) Training cost and quality');ax.grid(True)
    ax=axs[1,1]
    names=['gru_base_s42','gru_wide_fixed_s42','gru_additive_s42','gru_general_s42','bigru_additive_s42','lstm_fixed_s42']
    labels=['GRU 9.06M','GRU 12.08M','Additive 12.07M','General 11.93M','BiGRU+attn 17.74M','LSTM 10.15M']
    vals=[read(n,'eval_greedy')['metrics']['bleu4'] for n in names]
    bars=ax.barh(np.arange(len(names)),vals,color=[LIGHT,NAVY,CYAN,BLUE,INK,LIGHT],edgecolor=INK,lw=.4)
    for i,v in enumerate(vals):ax.text(v+.15,i,f'{v:.2f}',va='center',fontsize=8)
    ax.set(yticks=np.arange(len(names)),yticklabels=labels,xlabel='Test BLEU-4',xlim=(0,max(vals)+4),title='(d) Attention and capacity controls · seed 42');ax.invert_yaxis();ax.grid(axis='x')
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3)
    save(fig,'performance')


def error_patterns():
    data=json.loads((ROOT/'results/error_analysis.json').read_text());bins=data['bin_results']
    names=['gru_base_s42','tf_base_s42','gru_additive_s42','tf_pre_ls_s42','tf_bpe_s42']
    labels=['GRU','TF','GRU+attn','TF Pre+LS','TF BPE']
    fig,axs=plt.subplots(2,2,figsize=(8.4,4.35),layout='constrained')
    length_bins=['length_1_10','length_11_15','length_16_20','length_21_plus']
    oov_bins=['src_oov_0','src_oov_1','src_oov_2_plus']
    for ax,keys,xt,title in [(axs[0,0],length_bins,['≤10','11–15','16–20','≥21'],'(a) Source length and BLEU-4'),
                           (axs[0,1],oov_bins,['0','1','≥2'],'(b) Source unknown words and BLEU-4')]:
        for k,n in enumerate(names):ax.plot(range(len(keys)),[bins[n][key]['bleu4'] for key in keys],color=COLORS[k],lw=1.5,marker=['o','s','^','D','v'][k],label=labels[k])
        ticks=[f'{t}\n(n={bins[names[0]][key]["n"]})' for t,key in zip(xt,keys)]
        ax.set(xticks=range(len(keys)),xticklabels=ticks,ylabel='Corpus BLEU-4 on subset',title=title);ax.grid(axis='y')
    ax=axs[1,0]
    for k,n in enumerate(names):
        rows=read(n,'predictions_greedy')
        ratios=[len(x['prediction'].split())/max(1,len(x['reference'].split())) for x in rows]
        vals=np.quantile(ratios,[.1,.25,.5,.75,.9]);x=k
        ax.plot([x,x],[vals[0],vals[4]],color=COLORS[k],lw=1.2)
        ax.plot([x,x],[vals[1],vals[3]],color=COLORS[k],lw=7)
        ax.scatter([x],[vals[2]],color='white',edgecolor=INK,zorder=4,s=18)
    ax.axhline(1,color=BLUE,ls='--',lw=.8);ax.set(xticks=range(5),xticklabels=['GRU','TF','Attn','Pre+LS','BPE'],
      ylabel='Hypothesis/reference word length',title='(c) Length ratio · median / IQR / 10–90%');ax.grid(axis='y')
    ax=axs[1,1]
    first=read('gru_base_s42','predictions_greedy');second=read('gru_additive_s42','predictions_greedy')
    x=np.array([r['bertscore_f1'] for r in first]);y=np.array([r['bertscore_f1'] for r in second]);delta=y-x
    ax.scatter(x,y,c=delta,cmap=CMAP,s=9,alpha=.6,edgecolors='none')
    lim=[min(x.min(),y.min())-.01,max(x.max(),y.max())+.01];ax.plot(lim,lim,color=BLUE,ls='--',lw=.8)
    ax.text(.03,.96,f'Attention improves {int((delta>0).sum())}/1000 sentences\nMean ΔF1 = {delta.mean():+.4f}',transform=ax.transAxes,va='top',fontsize=8)
    ax.set(xlabel='Fixed-context GRU BERTScore F1',ylabel='Additive-attention GRU F1',title='(d) Paired sentence-level semantic scores');ax.grid(True)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5)
    save(fig,'error_patterns')


def design_and_decoding():
    fig,axs=plt.subplots(2,2,figsize=(8.4,4.35),layout='constrained')
    names=['tf_custom_post_s42','tf_custom_pre_s42','tf_pre_ls_s42','tf_bpe_s42']
    labels=['Post-LN','Pre-LN','Pre-LN+LS','+BPE']
    for j,key in enumerate(['val_bleu4','grad_norm_mean']):
        ax=axs[0,j]
        for k,n in enumerate(names):
            h=read(n,'history');ax.plot([r['epoch'] for r in h],[r[key] for r in h],color=COLORS[k],lw=1.5,label=labels[k])
        ax.set(xlabel='Epoch',ylabel='Validation BLEU-4' if j==0 else 'Mean pre-clip gradient norm',title=['(a) Transformer design ablations','(b) Optimization dynamics'][j]);ax.grid(True)
        if j==1:ax.set_yscale('log')
    targets=['gru_base_s42','gru_additive_s42','tf_base_s42','tf_pre_ls_s42','tf_bpe_s42','tf_large_bpe_s42']
    grid=[];test_delta=[]
    for n in targets:
        d=read(n,'decoding_validation');base=d['grid'][0]['metrics']['bleu4']
        grid.append([x['metrics']['bleu4']-base for x in d['grid']])
        selected=read(n,'eval_beam_selected') if d['chosen']['beam']>1 else read(n,'eval_greedy')
        test_delta.append(selected['metrics']['bleu4']-read(n,'eval_greedy')['metrics']['bleu4'])
    ax=axs[1,0];im=ax.imshow(grid,cmap=CMAP,aspect='auto')
    for i,row in enumerate(grid):
        for j,v in enumerate(row):
            rgba=CMAP(v/max(np.max(grid),1e-9));luminance=np.dot(rgba[:3],[.2126,.7152,.0722])
            ax.text(j,i,f'{v:+.2f}',ha='center',va='center',fontsize=8,color='white' if luminance<.48 else INK)
    ax.set(xticks=range(4),xticklabels=['greedy','b4 / α0','b4 / α.6','b4 / α1'],yticks=range(6),
       yticklabels=['GRU','GRU+attn','TF','Pre+LS','BPE','Large BPE'],title='(c) Validation BLEU-4 gain by decoding')
    ax=axs[1,1];ax.barh(range(6),test_delta,color=[LIGHT,CYAN,BLUE,NAVY,INK,BLUE],edgecolor=INK,lw=.4)
    for i,v in enumerate(test_delta):ax.text(v+(.05 if v>=0 else -.05),i,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',fontsize=8)
    ax.axvline(0,color=INK,lw=.6);ax.set(yticks=range(6),yticklabels=['GRU','GRU+attn','TF','Pre+LS','BPE','Large BPE'],
      xlabel='Selected decoding − greedy BLEU-4',title='(d) Transfer of validation-selected decoding');ax.invert_yaxis();ax.grid(axis='x')
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4)
    save(fig,'design_decoding')


if __name__=='__main__':
    architecture()
    if '--architecture-only' not in sys.argv:
        training();performance();error_patterns();design_and_decoding()
