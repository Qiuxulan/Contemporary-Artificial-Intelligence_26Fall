"""One job per idle GPU; occupied devices wait 30 minutes before reinspection."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON=ROOT/'.venv312/bin/python'

def stamp():return dt.datetime.now(dt.timezone.utc).isoformat()

def log(event,**kwargs):
    row=dict(time=stamp(),event=event,**kwargs)
    print(json.dumps(row),flush=True)
    with (ROOT/'logs/scheduler.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')

def idle_gpus(eligible):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
    busy={line.split(',')[0].strip() for line in processes.splitlines() if line.strip()}
    result=[]
    for line in rows.splitlines():
        idx,uuid,mem,util=[s.strip() for s in line.split(',')];idx=int(idx)
        if idx not in eligible:continue
        free=uuid not in busy and int(mem)<1024 and int(util)<10
        log('gpu_check',gpu=idx,memory_mib=mem,utilization=util,idle=free)
        if free:result.append(idx)
    return result

def main(not_before):
    (ROOT/'logs').mkdir(parents=True,exist_ok=True)
    plans=json.loads((ROOT/'experiments/plan.json').read_text())['runs']
    active={};next_check={i:not_before for i in range(8)};failed=[]
    train_queue=[p for p in plans if not (ROOT/'results/runs'/p['name']/'finished.json').exists()]
    def evaluation_complete(p):
        r=ROOT/'results/runs'/p['name']
        path=r/'eval_greedy.json'
        if not path.exists() or 'bertscore_f1' not in json.loads(path.read_text())['metrics']:return False
        if p['beam_search'] and not (r/'decoding_validation.json').exists():return False
        selected=r/'decoding_validation.json'
        if p['beam_search'] and json.loads(selected.read_text())['chosen']['beam']>1:
            q=r/'eval_beam_selected.json'
            if not q.exists() or 'bertscore_f1' not in json.loads(q.read_text())['metrics']:return False
        return True
    eval_queue=None
    log('scheduler_start',pid=os.getpid(),train_pending=len(train_queue),first_gpu_check_utc=dt.datetime.fromtimestamp(not_before,dt.timezone.utc).isoformat())
    while True:
        for gpu,job in list(active.items()):
            code=job['process'].poll()
            if code is None:continue
            job['handle'].close();log('job_finished',gpu=gpu,name=job['plan']['name'],phase=job['phase'],returncode=code)
            if code!=0:failed.append({'name':job['plan']['name'],'phase':job['phase'],'returncode':code})
            del active[gpu];next_check[gpu]=time.time()
        if not train_queue and not active and eval_queue is None:
            if failed:break
            # Freeze learning-rate choice using validation before any test evaluation.
            groups={}
            for family in ['gru','tf']:
                names=[f'{family}_base_s42',f'{family}_lr_low_s42',f'{family}_lr_high_s42']
                records=[{'name':name,**json.loads((ROOT/'results/runs'/name/'finished.json').read_text())} for name in names]
                groups[family]={'candidates':records,'chosen':max(records,key=lambda x:x['best_val_bleu4'])['name']}
            (ROOT/'results/validation_selection.json').write_text(json.dumps(groups,indent=2))
            eval_queue=[p for p in plans if not evaluation_complete(p)]
            log('training_complete',evaluations_pending=len(eval_queue),lr_selection=groups)
        queue=train_queue if eval_queue is None else eval_queue
        phase='train' if eval_queue is None else 'evaluate'
        if not queue and not active:break
        eligible=[i for i in range(8) if i not in active and time.time()>=next_check[i]]
        if queue and eligible:
            free=idle_gpus(eligible)
            for gpu in eligible:
                if gpu not in free:next_check[gpu]=time.time()+1800
            for gpu in free:
                if not queue:break
                p=queue.pop(0);run=ROOT/'results/runs'/p['name']
                if phase=='train':cmd=[str(PYTHON),str(ROOT/'code/train.py'),'--config',str(ROOT/'experiments/configs'/f"{p['name']}.json"),'--output',str(run),'--resume']
                else:
                    cmd=[str(PYTHON),str(ROOT/'code/evaluate.py'),'--run',str(run)]
                    if p['beam_search']:cmd.append('--beam-search')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                         REQUIRE_CUDA='1',HF_HOME=str(ROOT/'artifacts/huggingface'),HF_HUB_DISABLE_XET='1',HF_HUB_OFFLINE='1',
                         MPLCONFIGDIR='/tmp/cai-p4-mpl',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
                handle=(ROOT/'logs'/f"{p['name']}_{phase}.log").open('a')
                proc=subprocess.Popen(cmd,stdout=handle,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
                active[gpu]={'process':proc,'handle':handle,'plan':p,'phase':phase}
                log('job_started',gpu=gpu,name=p['name'],phase=phase,pid=proc.pid)
        state={'time':stamp(),'pid':os.getpid(),'phase':phase,'pending':[p['name'] for p in queue],
               'active':{str(g):{'name':j['plan']['name'],'pid':j['process'].pid,'phase':j['phase']} for g,j in active.items()},
               'next_check':next_check,'failed':failed}
        (ROOT/'logs/scheduler_state.json').write_text(json.dumps(state,indent=2))
        time.sleep(15)
    log('scheduler_done',failed=failed)
    (ROOT/'results/suite_status.json').write_text(json.dumps({'time':stamp(),'failed':failed,'all_complete':not failed},indent=2))
    if failed:sys.exit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--not-before',default='2026-12-05T18:03:18+00:00')
    a=p.parse_args();main(dt.datetime.fromisoformat(a.not_before).timestamp())
