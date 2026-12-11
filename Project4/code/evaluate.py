"""Frozen-checkpoint evaluation; choose decoding settings only on validation."""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from data import ROOT,EOS,TextCodec,TranslationData,loader,dump
from models import build_model
from generation import generate
from metrics import lexical_metrics


@torch.inference_mode()
def predict(model,ds,codec,device,beam=1,alpha=.6):
    predictions=[];terminated=[];ids_all=[]
    if device.type=='cuda':torch.cuda.synchronize()
    start=time.perf_counter()
    for src,_,idx in loader(ds,64 if beam>1 else 128):
        ids=generate(model,src.to(device),beam=beam,alpha=alpha)
        predictions.extend(codec.decode(x) for x in ids)
        terminated.extend(EOS in x for x in ids);ids_all.extend(ids)
    if device.type=='cuda':torch.cuda.synchronize()
    return predictions,terminated,ids_all,time.perf_counter()-start


def evaluate(run,beam_search=False,bertscore=True):
    run=Path(run);torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if os.environ.get('CUDA_VISIBLE_DEVICES','') and device.type!='cuda':
        raise RuntimeError('A GPU was selected but CUDA is unavailable')
    ck=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    cfg=ck['config'];codec=TextCodec(cfg['tokenizer']);model=build_model(cfg,codec.sizes).to(device)
    model.load_state_dict(ck['model']);model.eval()
    val=TranslationData('validation',codec);test=TranslationData('test',codec)
    decoding=[('greedy',1,.6)]
    if beam_search:
        grid=[]
        for beam,alpha in [(1,.6),(4,0.),(4,.6),(4,1.)]:
            preds,_,_,seconds=predict(model,val,codec,device,beam,alpha)
            metrics,signatures=lexical_metrics(preds,[r['en'].lower() for r in val.rows])
            grid.append({'beam':beam,'alpha':alpha,'metrics':metrics,'seconds':seconds})
        chosen=max(grid,key=lambda x:x['metrics']['bleu4'])
        dump(run/'decoding_validation.json',{'criterion':'validation BLEU-4','grid':grid,'chosen':chosen})
        if chosen['beam']!=1:decoding.append(('beam_selected',chosen['beam'],chosen['alpha']))
    outputs=[]
    for name,beam,alpha in decoding:
        if (run/f'eval_{name}.json').exists():
            outputs.append((name,json.loads((run/f'eval_{name}.json').read_text())));continue
        preds,terminated,ids,seconds=predict(model,test,codec,device,beam,alpha)
        refs=[r['en'].lower() for r in test.rows]
        metrics,signatures=lexical_metrics(preds,refs)
        rows=[{'index':i,'source':r['de'],'reference':refs[i],'prediction':preds[i],
               'eos_generated':terminated[i],'ids':ids[i]} for i,r in enumerate(test.rows)]
        result={'checkpoint_epoch':ck['epoch'],'config':cfg,'split':'test','n':len(test),
            'decoding':{'beam':beam,'alpha':alpha,'max_len':80},'metrics':metrics,'signatures':signatures,
            'generation_seconds':seconds,'sentences_per_second':len(test)/seconds,
            'eos_rate':float(np.mean(terminated))}
        dump(run/f'predictions_{name}.json',rows);dump(run/f'eval_{name}.json',result)
        outputs.append((name,result))
    # Free translation model memory before loading the mandated large metric backbone.
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    if bertscore:
        from bert_score import BERTScorer
        scorer=None
        for name,result in outputs:
            if 'bertscore_f1' in result['metrics']:continue
            if scorer is None:
                scorer=BERTScorer(model_type='microsoft/deberta-large-mnli',lang='en',device=str(device))
            rows=json.loads((run/f'predictions_{name}.json').read_text())
            p,r,f=scorer.score([x['prediction'] for x in rows],[x['reference'] for x in rows])
            result['metrics'].update(bertscore_precision=float(p.mean()),bertscore_recall=float(r.mean()),bertscore_f1=float(f.mean()))
            result['bertscore']={'model_type':'microsoft/deberta-large-mnli','hash':scorer.hash,
                'idf':False,'rescale_with_baseline':False,'batch_size':64,'aggregation':'mean sentence F1'}
            for i,row in enumerate(rows):row.update(bertscore_p=float(p[i]),bertscore_r=float(r[i]),bertscore_f1=float(f[i]))
            dump(run/f'predictions_{name}.json',rows);dump(run/f'eval_{name}.json',result)
    for name,result in outputs:print(json.dumps({'run':str(run),'mode':name,**result['metrics']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--beam-search',action='store_true');p.add_argument('--no-bertscore',action='store_true')
    a=p.parse_args();evaluate(a.run,a.beam_search,not a.no_bertscore)
