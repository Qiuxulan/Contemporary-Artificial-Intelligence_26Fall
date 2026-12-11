"""Train-only updates, full validation generation, validation-only model selection."""
import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import ROOT,PAD,TextCodec,TranslationData,loader,dump
from models import build_model,parameter_count
from generation import generate
from metrics import lexical_metrics


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize()


@torch.inference_mode()
def validate(model,batches,codec,device):
    model.eval();loss=torch.zeros((),device=device);count=0;preds=[];refs=[]
    for src,tgt,idx in batches:
        src,tgt=src.to(device),tgt.to(device)
        logits=model(src,tgt[:,:-1]);gold=tgt[:,1:]
        loss+=F.cross_entropy(logits.reshape(-1,logits.size(-1)),gold.reshape(-1),ignore_index=PAD,reduction='sum')
        count+=int(gold.ne(PAD).sum())
        preds.extend(codec.decode(ids) for ids in generate(model,src))
        refs.extend(batches.dataset.rows[i]['en'].lower() for i in idx.tolist())
    scores,_=lexical_metrics(preds,refs)
    return loss.item()/count,scores,preds


def train(config,output,resume=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'finished.json').exists():
        print('Already finished:',output,flush=True);return
    if (output/'history.json').exists() and not resume:raise RuntimeError('Existing run: use --resume or a new output path')
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    seed_all(config['seed'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if (os.environ.get('REQUIRE_CUDA')=='1' or os.environ.get('CUDA_VISIBLE_DEVICES','')) and device.type!='cuda':
        raise RuntimeError('CUDA was required by the suite but is unavailable; refusing a silent CPU run')
    codec=TextCodec(config['tokenizer'])
    train_ds=TranslationData('train',codec);val_ds=TranslationData('validation',codec)
    tr=loader(train_ds,config['batch_size'],True,config['seed']);va=loader(val_ds,128)
    model=build_model(config,codec.sizes).to(device)
    config=dict(config,parameters=parameter_count(model),vocab_sizes=codec.sizes)
    dump(output/'config.json',config)
    env={'python':platform.python_version(),'torch':torch.__version__,'device':str(device),'platform':platform.platform(),
         'precision':'float32, TF32 permitted via matmul_precision=high','cuda_visible_devices':os.getenv('CUDA_VISIBLE_DEVICES'),
         'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None}
    dump(output/'environment.json',env)
    opt=torch.optim.Adam(model.parameters(),lr=config['lr'],betas=(.9,.98),eps=1e-9)
    total_steps=config['epochs']*len(tr);warmup=config['warmup_epochs']*len(tr)
    def factor(step):
        s=step+1
        return min(s/max(1,warmup), math.sqrt(max(1,warmup)/max(s,warmup))) if config['schedule']=='inverse_sqrt' else min(s/max(1,warmup),1.)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    history=[];best=-1.;best_epoch=0;start_epoch=1;train_total=0.;validation_total=0.
    if resume and (output/'last.pt').exists():
        ck=torch.load(output/'last.pt',map_location=device,weights_only=False)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);schedule.load_state_dict(ck['scheduler'])
        history=ck['history'];best=ck['best'];best_epoch=ck['best_epoch'];start_epoch=ck['epoch']+1
        train_total=sum(x['train_seconds'] for x in history);validation_total=sum(x['validation_seconds'] for x in history)
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng'].cpu())
        tr.generator.set_state(ck['loader_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
    print(json.dumps({'output':str(output),'config':config,'environment':env}),flush=True)
    for epoch in range(start_epoch,config['epochs']+1):
        synchronize(device);t0=time.perf_counter();model.train()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
        loss_sum=torch.zeros((),device=device);nll_sum=loss_sum.clone();grad_sum=loss_sum.clone();grad_max=loss_sum.clone();tokens=0
        for src,tgt,idx in tr:
            src,tgt=src.to(device),tgt.to(device);gold=tgt[:,1:]
            opt.zero_grad(set_to_none=True)
            logits=model(src,tgt[:,:-1]);nt=int(gold.ne(PAD).sum())
            flat=logits.reshape(-1,logits.size(-1));target=gold.reshape(-1)
            loss=F.cross_entropy(flat,target,ignore_index=PAD,label_smoothing=config['label_smoothing'])
            if not torch.isfinite(loss):raise RuntimeError(f'Non-finite loss at epoch {epoch}')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['clip'],error_if_nonfinite=True)
            opt.step();schedule.step()
            loss_sum+=loss.detach()*nt
            nll_sum+=F.cross_entropy(flat.detach(),target,ignore_index=PAD,reduction='sum')
            grad_sum+=norm.detach();grad_max=torch.maximum(grad_max,norm.detach());tokens+=nt
        synchronize(device);train_seconds=time.perf_counter()-t0;train_total+=train_seconds
        t0=time.perf_counter();val_nll,metrics,preds=validate(model,va,codec,device)
        synchronize(device);val_seconds=time.perf_counter()-t0;validation_total+=val_seconds
        row={'epoch':epoch,'train_loss':loss_sum.item()/tokens,'train_nll':nll_sum.item()/tokens,'val_nll':val_nll,
             'val_ppl':math.exp(min(val_nll,20)),'val_bleu1':metrics['bleu1'],'val_bleu2':metrics['bleu2'],
             'val_bleu4':metrics['bleu4'],'val_rougeL':metrics['rougeL'],'lr':opt.param_groups[0]['lr'],
             'grad_norm_mean':grad_sum.item()/len(tr),'grad_norm_max':grad_max.item(),
             'train_tokens':tokens,'train_seconds':train_seconds,'validation_seconds':val_seconds,
             'cumulative_train_seconds':train_total,'tokens_per_second':tokens/train_seconds,
             'peak_memory_mib':torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0.}
        history.append(row)
        if metrics['bleu4']>best:
            best=metrics['bleu4'];best_epoch=epoch
            torch.save({'model':model.state_dict(),'config':config,'epoch':epoch,'val_bleu4':best},output/'best.pt')
            dump(output/'best_validation.json',{'epoch':epoch,'metrics':metrics,'predictions':preds})
        dump(output/'history.json',history)
        with (output/'history.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
        checkpoint={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':schedule.state_dict(),
                    'epoch':epoch,'history':history,'best':best,'best_epoch':best_epoch,'config':config,
                    'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                    'loader_rng':tr.generator.get_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}
        torch.save(checkpoint,output/'last.tmp.pt');os.replace(output/'last.tmp.pt',output/'last.pt')
        print(json.dumps(row),flush=True)
        if epoch-best_epoch>=config['patience']:break
    dump(output/'finished.json',{'best_epoch':best_epoch,'best_val_bleu4':best,'epochs':len(history),
          'train_seconds':train_total,'validation_seconds':validation_total,'early_stopped':len(history)<config['epochs']})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();train(json.loads(Path(a.config).read_text()),a.output,a.resume)
