"""Rebuild the complete results ledger directly from immutable run artifacts."""
import collections
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from data import ROOT,TextCodec,read_rows,dump

METRICS=['bleu1','bleu2','bleu4','rougeL','bertscore_f1']


def load_runs():
    plan=json.loads((ROOT/'experiments/plan.json').read_text())['runs']
    runs={}
    for p in plan:
        path=ROOT/'results/runs'/p['name']
        cfg=json.loads((path/'config.json').read_text())
        history=json.loads((path/'history.json').read_text())
        done=json.loads((path/'finished.json').read_text())
        ev=json.loads((path/'eval_greedy.json').read_text())
        pred=json.loads((path/'predictions_greedy.json').read_text())
        assert len(pred)==1000 and ev['n']==1000
        assert all(math.isfinite(ev['metrics'][m]) for m in METRICS)
        assert done['best_epoch']==max(history,key=lambda h:h['val_bleu4'])['epoch']
        assert cfg['parameters']==p['parameters']
        assert all(h['train_tokens']==(406532 if cfg['tokenizer']=='word' else 436449) for h in history)
        assert abs(float(np.mean([r['bertscore_f1'] for r in pred]))-ev['metrics']['bertscore_f1'])<1e-6
        assert [r['index'] for r in pred]==list(range(1000))
        assert [r['reference'] for r in pred]==[r['en'].lower() for r in read_rows('test')]
        runs[p['name']]=dict(plan=p,config=cfg,history=history,finished=done,eval=ev,predictions=pred)
    return runs


def bootstrap(a,b,repeats=2000):
    """Paired sentence resampling; BLEU is recomputed as a corpus statistic."""
    metric=BLEU();ref=[x['reference'] for x in a];rng=np.random.default_rng(20261205)
    sa=np.asarray(metric._extract_corpus_statistics([x['prediction'] for x in a],[ref]))
    sb=np.asarray(metric._extract_corpus_statistics([x['prediction'] for x in b],[ref]))
    rouge=RougeScorer(['rougeL'])
    ra=np.array([rouge.score(x['reference'],x['prediction'])['rougeL'].fmeasure*100 for x in a])
    rb=np.array([rouge.score(x['reference'],x['prediction'])['rougeL'].fmeasure*100 for x in b])
    fa=np.array([x['bertscore_f1'] for x in a]);fb=np.array([x['bertscore_f1'] for x in b])
    values=[]
    for _ in range(repeats):
        idx=rng.integers(0,len(a),size=len(a))
        ba=metric._compute_score_from_stats(sa[idx].sum(0).tolist()).score
        bb=metric._compute_score_from_stats(sb[idx].sum(0).tolist()).score
        values.append([bb-ba,float((rb-ra)[idx].mean()),float((fb-fa)[idx].mean())])
    vals=np.array(values)
    return {'resamples':repeats,'seed':20261205,'unit':'paired test sentence, seed42 checkpoints',
        'delta_direction':'second minus first',
        'ci95':{m:np.quantile(vals[:,i],[.025,.975]).tolist() for i,m in enumerate(['bleu4','rougeL','bertscore_f1'])}}


def error_analysis(runs):
    codec=TextCodec('word');test=read_rows('test')
    lengths=[len(codec.encode(r['de'],'de'))-2 for r in test]
    oov=[codec.encode(r['de'],'de').count(3) for r in test]
    bins={'length_1_10':[i for i,n in enumerate(lengths) if n<=10],
          'length_11_15':[i for i,n in enumerate(lengths) if 11<=n<=15],
          'length_16_20':[i for i,n in enumerate(lengths) if 16<=n<=20],
          'length_21_plus':[i for i,n in enumerate(lengths) if n>=21],
          'src_oov_0':[i for i,n in enumerate(oov) if n==0],
          'src_oov_1':[i for i,n in enumerate(oov) if n==1],
          'src_oov_2_plus':[i for i,n in enumerate(oov) if n>=2]}
    result={}
    selected=['gru_base_s42','gru_wide_fixed_s42','gru_additive_s42','tf_base_s42','tf_pre_ls_s42','tf_bpe_s42','tf_large_bpe_s42']
    scorer=RougeScorer(['rougeL'])
    for name in selected:
        rows=runs[name]['predictions'];result[name]={}
        for label,indices in bins.items():
            preds=[rows[i]['prediction'] for i in indices];refs=[rows[i]['reference'] for i in indices]
            result[name][label]={'n':len(indices),'bleu4':BLEU().corpus_score(preds,[refs]).score,
                'rougeL':100*np.mean([scorer.score(r,p)['rougeL'].fmeasure for p,r in zip(preds,refs)]),
                'bertscore_f1':float(np.mean([rows[i]['bertscore_f1'] for i in indices]))}
    # Predetermine examples by index; supplement by the largest semantic gain and loss.
    a=runs['gru_base_s42']['predictions'];b=runs['gru_additive_s42']['predictions']
    delta=np.array([y['bertscore_f1']-x['bertscore_f1'] for x,y in zip(a,b)])
    example_indices=list(dict.fromkeys([0,42,137,int(delta.argmax()),int(delta.argmin())]))
    examples=[]
    for i in example_indices:
        examples.append({'index':i,'source':test[i]['de'],'reference':test[i]['en'].lower(),
            'source_word_length':lengths[i],'source_oov_count':oov[i],
            'outputs':{n:{k:runs[n]['predictions'][i][k] for k in ['prediction','bertscore_f1']} for n in selected}})
    return {'bin_results':result,'examples':examples,'example_selection':'fixed indices 0,42,137 plus largest additive-attention BERTScore gain/loss versus fixed-context GRU'}


def main():
    runs=load_runs()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    for split,record in manifest['splits'].items():
        assert hashlib.sha256((ROOT/'data'/f'{split}.jsonl').read_bytes()).hexdigest()==record['sha256']
    groups={}
    for family in ['gru_base','tf_base','gru_additive','tf_pre_ls','tf_bpe']:
        names=[f'{family}_s{s}' for s in [42,43,44]]
        groups[family]={'runs':names,'metrics':{m:{'mean':float(np.mean([runs[n]['eval']['metrics'][m] for n in names])),
          'sd':float(np.std([runs[n]['eval']['metrics'][m] for n in names],ddof=1))} for m in METRICS}}
    pairs=[('gru_base_s42','tf_base_s42'),('gru_base_s42','gru_additive_s42'),('gru_wide_fixed_s42','gru_additive_s42'),('tf_pre_ls_s42','tf_bpe_s42')]
    bootstrap_results={a+'__'+b:bootstrap(runs[a]['predictions'],runs[b]['predictions']) for a,b in pairs}
    errors=error_analysis(runs)
    dump(ROOT/'results/seed_summary.json',groups);dump(ROOT/'results/paired_bootstrap.json',bootstrap_results)
    dump(ROOT/'results/error_analysis.json',errors)
    lines=['# 实验四：完整结果记录','',
      '本文件按实验组整理 Multi30k 德语→英语序列生成结果。配置、逐轮记录、验证选模、逐句预测和测试指标保留在 `runs/<name>/`；运行命令见 `../README.md`。',
      '',f'**统计范围：{len(runs)} 次完整训练，{sum(len(r["history"]) for r in runs.values())} 条逐 epoch 记录；五个关键配置各使用三个随机种子。**','',
      '## 1 数据、指标口径与共同配置','',
      f'指定数据集 `bentrevett/multi30k`，revision=`{manifest["revision"]}`。官方训练/验证/测试划分为29000/1014/1000，未重新划分、过滤或截短。原始校验值见 `dataset_manifest.json`。',
      '', 'word采用小写Moses分词、训练词频≥2，德英词表7865/5921；BPE仅用训练集拟合8000项共享字节级词表，词嵌入仍分语言。所有模型用相同的小写英文原始参考句评估，保留参考中的词表外词。',
      '', '逐轮训练遍历全部样本；batch=128，Adam(β1=0.9, β2=0.98, eps=1e-9)，warm-up=2轮后inverse-square-root调度，梯度裁剪=1，dropout=0.2，上限40轮，patience=10。基础lr=0.0008，基础label smoothing=0；变更见配置表。FP32允许TF32，每卡一项独立运行。',
      '', '每轮验证同时记录teacher-forced NLL和完整验证集自由生成BLEU。`best.pt`为验证贪心BLEU-4第一次严格达到最大值的epoch；测试只读取该权重。学习率与束搜索配置均在验证集选择。`train_loss`包含配置对应的标签平滑，同一分词配置间使用不含平滑的`train_nll`与`val_nll`比较损失；BPE按子词计量，不与词级NLL直接比较。',
      '', 'BLEU-1/2/4为SacreBLEU语料级分数，默认13a分词、exp平滑，signature保存于eval文件；ROUGE-L为默认无词干化句级F1均值×100；BERTScore按指定DeBERTa-large-MNLI默认配置，报告平均句级F1（0–1）。BLEU、ROUGE均为0–100。',
      '', '训练时间只统计同步后的训练循环，验证时间单列；生成时间不含BERTScore，计入编码、自由解码及文本解码。多种子±为样本标准差，配对bootstrap区间针对固定seed42权重的测试句重采样，二者统计对象不同。','',
      '## 2 全部训练配置与原始记录索引','',
      '| 运行目录 | 组别 | 参数M | 模型与主要配置 | lr | 标签平滑 | 分词 |',
      '| --- | --- | ---: | --- | ---: | ---: | --- |']
    for name,r in runs.items():
        c=r['config']
        desc=(f"{c['cell']}, H={c['hidden']}, L={c['layers']}, attn={c['attention']}, bidir={c['bidirectional']}" if c['model']=='rnn' else
              f"{c['implementation']}, d={c['dim']}, L={c['layers']}, heads={c['heads']}, FF={c['ff']}, {'Pre' if c['pre_ln'] else 'Post'}-LN")
        lines.append(f"| `{name}` | {r['plan']['group']} | {c['parameters']/1e6:.4f} | {desc} | {c['lr']} | {c['label_smoothing']} | {c['tokenizer']} |")
    lines+=['','## 3 全部测试结果：统一贪心解码','',
      '| 运行 | 最佳轮 / 实际轮 | 验证BLEU-4 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 | 训练min | 验证min | 生成句/s |',
      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,r in runs.items():
        d=r['finished'];m=r['eval']['metrics']
        lines.append(f"| {name} | {d['best_epoch']}/{d['epochs']} | {d['best_val_bleu4']:.2f} | {m['bleu1']:.2f} | {m['bleu2']:.2f} | {m['bleu4']:.2f} | {m['rougeL']:.2f} | {m['bertscore_f1']:.4f} | {d['train_seconds']/60:.2f} | {d['validation_seconds']/60:.2f} | {r['eval']['sentences_per_second']:.1f} |")
    lines+=['','## 4 关键配置的三随机种子统计','',
      '| 配置 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for family,g in groups.items():
        cells=[f"{g['metrics'][m]['mean']:.{4 if m=='bertscore_f1' else 2}f}±{g['metrics'][m]['sd']:.{4 if m=='bertscore_f1' else 2}f}" for m in METRICS]
        lines.append('| '+family+' | '+' | '.join(cells)+' |')
    def difference(a,b):
        return runs[b]['eval']['metrics']['bleu4']-runs[a]['eval']['metrics']['bleu4']
    lines += ['',
      f"- 相近参数量基线：Transformer相对GRU的三种子平均BLEU-4差为{groups['tf_base']['metrics']['bleu4']['mean']-groups['gru_base']['metrics']['bleu4']['mean']:+.2f}，BERTScore F1差为{groups['tf_base']['metrics']['bertscore_f1']['mean']-groups['gru_base']['metrics']['bertscore_f1']['mean']:+.4f}。",
      f"- 注意力：加性注意力GRU相对基础GRU的三种子平均BLEU-4差为{groups['gru_additive']['metrics']['bleu4']['mean']-groups['gru_base']['metrics']['bleu4']['mean']:+.2f}；seed42下与12.084M宽GRU相比，参数量相近的12.073M注意力GRU差为{difference('gru_wide_fixed_s42','gru_additive_s42'):+.2f}。",
      f"- 手写Transformer：seed42从Post-LN到Pre-LN的BLEU-4差为{difference('tf_custom_post_s42','tf_custom_pre_s42'):+.2f}，Pre-LN加入0.1标签平滑后差为{difference('tf_custom_pre_s42','tf_pre_ls_s42'):+.2f}。",
      f"- 子词：BPE相对词级Pre-LN+平滑的三种子平均BLEU-4差为{groups['tf_bpe']['metrics']['bleu4']['mean']-groups['tf_pre_ls']['metrics']['bleu4']['mean']:+.2f}。两组分词粒度和词表规模不同，参数量分别10.107M和9.006M。",
      f"- 较大Transformer：41.724M BPE模型相对seed42的10.107M BPE模型，BLEU-4差为{difference('tf_bpe_s42','tf_large_bpe_s42'):+.2f}；同时改变宽度、深度、FFN和学习率，具体配置见第2节。"]
    lines+=['','## 5 验证集学习率选择','', '三组学习率保持其他设置一致；全部训练完成后、首次测试前固定选择，完整候选记录见 `validation_selection.json`。','']
    selection=json.loads((ROOT/'results/validation_selection.json').read_text())
    for family,g in selection.items():
        lines.append(f"- {family}：选中 `{g['chosen']}`。候选验证BLEU-4："+'；'.join(f"{x['name']}={x['best_val_bleu4']:.2f}" for x in g['candidates'])+'。')
    lines+=['','## 6 验证集束搜索选择与测试结果','',
      '| 运行 | 选定beam / alpha | 验证BLEU-4 | 测试BLEU-4 | ROUGE-L | BERTScore F1 | 相对贪心BLEU-4变化 |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for name,r in runs.items():
        path=ROOT/'results/runs'/name
        if not (path/'decoding_validation.json').exists():continue
        chosen=json.loads((path/'decoding_validation.json').read_text())['chosen']
        ev=json.loads((path/('eval_beam_selected.json' if chosen['beam']>1 else 'eval_greedy.json')).read_text());m=ev['metrics']
        lines.append(f"| {name} | {chosen['beam']} / {chosen['alpha']} | {chosen['metrics']['bleu4']:.2f} | {m['bleu4']:.2f} | {m['rougeL']:.2f} | {m['bertscore_f1']:.4f} | {m['bleu4']-r['eval']['metrics']['bleu4']:+.2f} |")
    candidates=[]
    for name,r in runs.items():
        if r['config']['seed']!=42:continue
        path=ROOT/'results/runs'/name
        if (path/'decoding_validation.json').exists():
            choice=json.loads((path/'decoding_validation.json').read_text())['chosen']
            score=choice['metrics']['bleu4'];mode='beam_selected' if choice['beam']>1 else 'greedy'
        else:
            score=r['finished']['best_val_bleu4'];mode='greedy'
        candidates.append({'name':name,'mode':mode,'validation_bleu4':score})
    selected=max(candidates,key=lambda x:x['validation_bleu4'])
    final_test=json.loads((ROOT/'results/runs'/selected['name']/f"eval_{selected['mode']}.json").read_text())
    dump(ROOT/'results/final_validation_selection.json',{'criterion':'highest validation BLEU-4 among seed42 systems, including validation-selected decoding',
       'candidates':candidates,'selected':selected,'test_metrics':final_test['metrics']})
    lines += ['', '### 按验证集选择的最终系统', '',
       f"固定seed42比较各系统的最佳验证结果（含对应验证选定的解码）。选中 `{selected['name']}` / `{selected['mode']}`，验证BLEU-4={selected['validation_bleu4']:.2f}。",
       '', '测试指标：'+ '，'.join(f"{m}={final_test['metrics'][m]:.{4 if m=='bertscore_f1' else 2}f}" for m in METRICS)+'。']
    lines+=['','## 7 句长与源端未登录词分层','',
      '以相同Moses源句分词长度和word词表的源端UNK数划分测试样本。各模型在相同子集上重新计算语料BLEU；分层性能见 `error_analysis.json`。','',
      '| 模型 | 子集 | 样本数 | BLEU-4 | ROUGE-L | BERTScore F1 |','| --- | --- | ---: | ---: | ---: | ---: |']
    for name,bins in errors['bin_results'].items():
        for label,r in bins.items():lines.append(f"| {name} | {label} | {r['n']} | {r['bleu4']:.2f} | {r['rougeL']:.2f} | {r['bertscore_f1']:.4f} |")
    lines+=['','## 8 配对bootstrap：差值的95%区间','',
      '2000次配对测试句重采样，seed=20261205；BLEU每次按重采样语料的匹配计数重新计算。差值方向为后者减前者。','',
      '| 对比 | BLEU-4差值区间 | ROUGE-L差值区间 | BERTScore F1差值区间 |','| --- | --- | --- | --- |']
    for pair,res in bootstrap_results.items():
        cells=[f"[{res['ci95'][m][0]:.{4 if m=='bertscore_f1' else 2}f}, {res['ci95'][m][1]:.{4 if m=='bertscore_f1' else 2}f}]" for m in ['bleu4','rougeL','bertscore_f1']]
        lines.append('| '+pair.replace('__',' → ')+' | '+' | '.join(cells)+' |')
    lines+=['','## 9 输出示例','', '选择固定索引0、42、137，并补充注意力相对基础GRU的BERTScore增益最大和最小样本；选择规则与全部文本见 `error_analysis.json`。','']
    for ex in errors['examples']:
        lines += [f"### 样本 {ex['index']}",'',f"- 源句：{ex['source']}",f"- 参考：{ex['reference']}"]
        for name,row in ex['outputs'].items():lines.append(f"- {name}：{row['prediction']}（BERTScore F1={row['bertscore_f1']:.4f}）")
        lines.append('')
    lines+=['## 10 文献与核验','', '源码的因果/填充不变性、小样本拟合及手写/官方Transformer等权重数值对齐已通过预检。指定BERTScore的课件例子复算为平均F1≈0.8792026，记录见 `bertscore_example_check.json`。','']
    for ref in json.loads((ROOT/'experiments/references.json').read_text()):lines.append(f"- {ref['authors']}. {ref['title']}. {ref['year']}. {ref['url']}")
    (ROOT/'results/results.md').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'results/audit.json',{'all_planned_runs':len(runs),'all_metrics_present':True,'data_checksums_verified':True,
         'epoch_train_token_counts_verified':True,'validation_checkpoint_selection_verified':True,'per_sentence_metric_mean_verified':True})
    print('Wrote results/results.md and analysis artifacts for',len(runs),'runs')

if __name__=='__main__':main()
