"""Create the four-entry submission layout, excluding datasets and model weights."""
import ast
import json
from pathlib import Path
import zipfile
from audit_template import audit

ROOT=Path(__file__).resolve().parents[1]

README='''# 实验四：Seq2Seq 复现说明

压缩包仅包含源代码、报告、运行说明和依赖，不包含数据集与模型文件。
完整实验结果见 `code/recorded_results/results.md`；LaTeX源码、原模板和报告插图见 `code/report/`。

## 1 安装

推荐复现实验环境为 Python 3.12、PyTorch 2.12.0+cu132、A800；本机完整版本记录见 `code/recorded_results/environment-lock.txt`。

```bash
cd code
python3.12 -m venv --system-site-packages .venv312
source .venv312/bin/activate
pip install -r ../requirements.txt
export HF_HOME="$PWD/artifacts/huggingface"
export HF_HUB_DISABLE_XET=1
export MPLCONFIGDIR=/tmp/cai-p4-mpl
python src/data.py
CUDA_VISIBLE_DEVICES='' python experiments/verify_models.py
```

数据下载程序保留官方29000/1014/1000划分，只用训练集构建词表。
训练统一德语→英语；基础词级Moses分词、小写、最低词频2；BPE词表8000。

## 2 单项训练与评估

```bash
CUDA_VISIBLE_DEVICES=0 python src/train.py \
  --config experiments/configs/gru_base_s42.json \
  --output results/runs/gru_base_s42 --resume

CUDA_VISIBLE_DEVICES=0 python src/train.py \
  --config experiments/configs/tf_base_s42.json \
  --output results/runs/tf_base_s42 --resume

CUDA_VISIBLE_DEVICES=0 python src/evaluate.py \
  --run results/runs/gru_base_s42 --beam-search
```

训练上限40轮，验证贪心BLEU-4连续10轮无改善则早停，保存验证最优权重。
基础配置：batch128，Adam(lr=0.0008, betas=(0.9,0.98), eps=1e-9)，2轮warm-up后平方根倒数调度、dropout0.2、clip1。
基础GRU为2层、embedding256、hidden384，9.062M参数；Transformer为3+3层、dim256、4头、FFN512，9.006M参数。
全部配置与扩展差异见 `experiments/plan.json` 和 `experiments/configs/`。

## 3 完整实验

在8张A800上可运行：

```bash
python experiments/run_suite.py
```

每卡同时只运行一个任务；占用设备间隔30分钟再检查。调度器先完成全部训练，再冻结验证集选择，最后统一测试。
单卡机器可以按plan中的配置依次执行train与evaluate，注意对 `beam_search=true` 的组传入 `--beam-search`。
BERTScore首次评估会下载指定的 `microsoft/deberta-large-mnli`；若使用调度器的离线模式，请提前下载：

```bash
python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download('microsoft/deberta-large-mnli', allow_patterns=['config.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json', 'merges.txt', 'pytorch_model.bin'])
PYTHON
```

基础GRU、基础Transformer、加性注意力GRU、Pre-LN+标签平滑Transformer、BPE Transformer各使用seed42/43/44。
学习率与解码设置只根据验证集选择。测试统一报告corpus BLEU-1/2/4、ROUGE-L、DeBERTa-large-MNLI默认BERTScore平均F1。
BLEU与ROUGE为0–100，BERTScore为0–1；评估使用同一份原始英文参考句的小写版本。

原始逐轮记录单独保存在 `recorded_results/runs/`，复现输出写入新的 `results/runs/`。两者不会混用；复现会重新训练并产生自己的权重和逐句预测。

## 4 分析与图表

在重新训练并评估完成后：

```bash
python experiments/analyze_results.py
python experiments/build_figures.py
CUDA_VISIBLE_DEVICES=0 python experiments/attention_maps.py
python experiments/build_report.py
```

分析脚本读取实际逐轮日志和逐句预测，生成分组统计、长度/未登录词分层、2000次配对bootstrap与结果汇总。
绘图使用指定五色主题：#050C12、#B5D5DA、#58C0DB、#166DA6、#063467。
注意力图沿真实贪心生成前缀计算；模板检查保持原始导言区和全部小标题名称、顺序。
若需要填写封面信息，在 `report/identity.json` 写入 `{"name":"姓名","student_id":"学号"}`，再生成报告。
报告可以用XeLaTeX编译，保留原模板页面与字体设置。
'''


def main():
    assert (ROOT/'results/audit.json').exists(), 'Analyze and audit real results first'
    audit(ROOT/'report/report.tex')
    import pymupdf
    pdf=pymupdf.open(ROOT/'report/report.pdf');assert len(pdf)<=8
    identity=ROOT/'report/identity.json'
    if identity.exists():
        person=json.loads(identity.read_text());name=f"{person['student_id']}_{person['name']}_Seq2Seq.zip"
    else:name='学号_姓名_Seq2Seq.zip'
    dest=ROOT/name
    entries={}
    for p in (ROOT/'code').glob('*.py'):entries['code/src/'+p.name]=p.read_bytes()
    # Preserve a coherent project root under code/: src, experiments, results, report.
    for p in (ROOT/'experiments').glob('*.py'):
        if p.name=='package_submission.py':continue
        text=p.read_text().replace("/'code'", "/'src'").replace("/'code/", "/'src/")
        ast.parse(text)
        entries['code/experiments/'+p.name]=text.encode()
    for p in (ROOT/'experiments/configs').glob('*.json'):entries['code/experiments/configs/'+p.name]=p.read_bytes()
    for name2 in ['plan.json','references.json']:entries['code/experiments/'+name2]=(ROOT/'experiments'/name2).read_bytes()
    for p in (ROOT/'results').glob('*'):
        if p.is_file() and p.suffix in ['.json','.md','.txt'] and p.name not in ['progress.json','submission_audit.json']:
            entries['code/recorded_results/'+p.name]=p.read_bytes()
    for run in (ROOT/'results/runs').iterdir():
        for p in run.iterdir():
            if p.suffix in ['.json','.csv'] and not p.name.startswith(('predictions_','best_validation')):
                entries[f'code/recorded_results/runs/{run.name}/{p.name}']=p.read_bytes()
    for name2 in ['template.original.tex','report.tex','identity.json']:
        p=ROOT/'report'/name2
        if p.exists():entries['code/report/'+name2]=p.read_bytes()
    for p in (ROOT/'report/figures').glob('*.pdf'):entries['code/report/figures/'+p.name]=p.read_bytes()
    entries['report.pdf']=(ROOT/'report/report.pdf').read_bytes()
    entries['README.md']=README.encode()
    entries['code/README.md']='复现安装与完整运行命令见提交包根目录的 ../README.md。原始实验记录见 recorded_results/；重新训练的输出写入 results/，数据与权重由运行命令重新生成。\n'.encode()
    entries['requirements.txt']=(ROOT/'requirements.txt').read_bytes()
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path,data in sorted(entries.items()):z.writestr(path,data)
    with zipfile.ZipFile(dest) as z:
        assert {p.split('/')[0] for p in z.namelist()}=={'code','report.pdf','README.md','requirements.txt'}
        assert not any(p.endswith(('.pt','.bin','.safetensors','.jsonl')) for p in z.namelist())
        assert not any('/data/' in p or '/artifacts/' in p for p in z.namelist())
        for p in z.namelist():
            if p.endswith('.py'):ast.parse(z.read(p).decode())
        result={'zip':str(dest),'files':len(z.namelist()),'bytes':dest.stat().st_size,'pages':len(pdf),
                'root_entries':['code/','report.pdf','README.md','requirements.txt'],'datasets_excluded':True,'weights_excluded':True}
    (ROOT/'results/submission_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
