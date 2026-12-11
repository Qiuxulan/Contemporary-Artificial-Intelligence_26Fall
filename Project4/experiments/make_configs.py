"""Predeclared controls and extensions; no test-set feedback enters this design."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from data import ROOT,dump,TextCodec
from models import build_model,parameter_count

common=dict(seed=42,tokenizer='word',batch_size=128,epochs=40,patience=10,lr=.0008,
    schedule='inverse_sqrt',warmup_epochs=2,label_smoothing=0.,clip=1.,dropout=.2)
rnn=dict(common,model='rnn',cell='gru',attention='none',bidirectional=False,embedding=256,hidden=384,layers=2)
tf=dict(common,model='transformer',implementation='torch',dim=256,layers=3,heads=4,ff=512,pre_ln=False)
configs=[]
def add(name,c,group,beam=False):configs.append(dict(name=name,config=c,group=group,beam_search=beam))
for seed in [42,43,44]:
 add(f'gru_base_s{seed}',dict(rnn,seed=seed),'matched_baselines',True)
 add(f'tf_base_s{seed}',dict(tf,seed=seed),'matched_baselines',True)
for seed in [42,43,44]:
 add(f'gru_additive_s{seed}',dict(rnn,attention='additive',seed=seed),'rnn_attention',True)
add('gru_wide_fixed_s42',dict(rnn,hidden=512),'attention_capacity_control')
add('gru_additive_ls_s42',dict(rnn,attention='additive',label_smoothing=.1),'regularization',True)
add('lstm_fixed_s42',dict(rnn,cell='lstm'),'rnn_variants')
add('gru_general_s42',dict(rnn,attention='general'),'rnn_attention',True)
add('bigru_additive_s42',dict(rnn,attention='additive',bidirectional=True),'rnn_variants',True)
add('tf_custom_post_s42',dict(tf,implementation='custom'),'transformer_design')
add('tf_custom_pre_s42',dict(tf,implementation='custom',pre_ln=True),'transformer_design')
for seed in [42,43,44]:
 add(f'tf_pre_ls_s{seed}',dict(tf,implementation='custom',pre_ln=True,label_smoothing=.1,seed=seed),'regularization',True)
for seed in [42,43,44]:
 add(f'tf_bpe_s{seed}',dict(tf,implementation='custom',pre_ln=True,label_smoothing=.1,tokenizer='bpe',seed=seed),'subword',True)
for name,c in [('gru',rnn),('tf',tf)]:
 for lr,tag in [(.0004,'low'),(.0016,'high')]:
  add(f'{name}_lr_{tag}_s42',dict(c,lr=lr),'learning_rate')
add('tf_large_bpe_s42',dict(tf,implementation='custom',pre_ln=True,label_smoothing=.1,tokenizer='bpe',
    dim=512,ff=2048,layers=4,heads=8,lr=.0004),'capacity',True)
for item in configs:
 c=item['config'];codec=TextCodec(c['tokenizer'])
 n=parameter_count(build_model(c,codec.sizes));item['parameters']=n
 dump(ROOT/'experiments/configs'/f"{item['name']}.json",c)
 print(item['name'],n,flush=True)
dump(ROOT/'experiments/plan.json',{'created_before_training':True,'selection':'best full-validation greedy BLEU-4, first strict maximum',
 'test_use':'Only frozen checkpoints after all planned training finishes; not for hyperparameter/decoding selection',
 'decode_selection':'beam in {1,4}, alpha in {0,0.6,1} on validation only; greedy always reported',
 'runs':configs})
