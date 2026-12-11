"""Requirement audit against raw files, checkpoint metadata and the final PDF."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from data import ROOT,read_rows
from metrics import lexical_metrics
from audit_template import audit


def main():
    plans=json.loads((ROOT/'experiments/plan.json').read_text())['runs']
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    checks={};runs={}
    for split,count in [('train',29000),('validation',1014),('test',1000)]:
        raw=(ROOT/'data'/f'{split}.jsonl').read_bytes()
        assert len(raw.splitlines())==count
        assert hashlib.sha256(raw).hexdigest()==manifest['splits'][split]['sha256']
    checks['official_split_sizes_and_checksums']=True
    import torch
    torch.set_num_threads(2)
    for item in plans:
        name=item['name'];run=ROOT/'results/runs'/name
        config=json.loads((run/'config.json').read_text())
        history=json.loads((run/'history.json').read_text())
        done=json.loads((run/'finished.json').read_text())
        checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
        assert checkpoint['epoch']==done['best_epoch']==max(history,key=lambda x:x['val_bleu4'])['epoch']
        assert len(history)==done['epochs'] and [h['epoch'] for h in history]==list(range(1,len(history)+1))
        assert config['parameters']==item['parameters']
        assert all(torch.isfinite(v).all() for v in checkpoint['model'].values())
        assert sum(h['train_seconds'] for h in history)==done['train_seconds']
        modes=['greedy']
        if item['beam_search']:
            selected=json.loads((run/'decoding_validation.json').read_text())
            assert selected['chosen']==max(selected['grid'],key=lambda x:x['metrics']['bleu4'])
            if selected['chosen']['beam']>1:modes.append('beam_selected')
        for mode in modes:
            ev=json.loads((run/f'eval_{mode}.json').read_text());pred=json.loads((run/f'predictions_{mode}.json').read_text())
            assert ev['checkpoint_epoch']==checkpoint['epoch']
            assert len(pred)==1000 and ev['n']==1000
            assert [p['reference'] for p in pred]==[r['en'].lower() for r in read_rows('test')]
            actual,sigs=lexical_metrics([p['prediction'] for p in pred],[p['reference'] for p in pred])
            for m in ['bleu1','bleu2','bleu4','rougeL']:
                assert math.isclose(actual[m],ev['metrics'][m],abs_tol=1e-8),(name,mode,m)
            assert sigs==ev['signatures']
            assert ev['bertscore']['model_type']=='microsoft/deberta-large-mnli'
            assert ev['bertscore']['idf'] is False and ev['bertscore']['rescale_with_baseline'] is False
            assert abs(np.mean([p['bertscore_f1'] for p in pred])-ev['metrics']['bertscore_f1'])<1e-6
        runs[name]={'epochs':len(history),'best_epoch':done['best_epoch'],'modes':modes}
        del checkpoint
    checks['all_planned_training_and_test_modes']=True
    checks['all_checkpoints_match_validation_selection']=True
    checks['lexical_metrics_recomputed_from_every_prediction']=True
    checks['required_bertscore_and_sentence_means']=True
    a=next(p['parameters'] for p in plans if p['name']=='gru_base_s42')
    b=next(p['parameters'] for p in plans if p['name']=='tf_base_s42')
    assert abs(a-b)/b<.01
    checks['baseline_parameters_within_one_percent']=True
    template=audit(ROOT/'report/report.tex');checks.update(template)
    pdfpath=ROOT/'report/report.pdf'
    # Page count from the actual PDF, without relying on the server summary.
    try:
        import pymupdf
    except ImportError:
        import subprocess
        actual_pages=int(subprocess.check_output(['python3','-c',f"import pymupdf; print(len(pymupdf.open({str(pdfpath)!r})))"],text=True).strip())
    else:
        doc=pymupdf.open(pdfpath);actual_pages=len(doc)
        assert all(len(page.get_text().strip())>20 for page in doc)
    assert actual_pages<=8
    checks['actual_pdf_at_most_8_pages']=True
    server=json.loads((ROOT/'results/overleaf_build.json').read_text())
    assert server['summary']['builtCleanly'] and server['summary']['errorCount']==0
    assert not server['summary']['undefinedReferences'] and not server['summary']['undefinedCitations']
    verify=json.loads((ROOT/'results/overleaf_verify.json').read_text())
    assert verify['source_sha256']==hashlib.sha256((ROOT/'report/report.tex').read_bytes()).hexdigest()
    assert verify['remote_source_identical']
    checks['overleaf_compiles_without_errors_or_undefined_references']=True
    checks['overleaf_remote_source_matches_final_local_source']=True
    for figure in ['training_dynamics','performance','design_decoding','error_patterns','attention_maps']:
        assert (ROOT/'report/figures'/f'{figure}.pdf').stat().st_size>1000
    assert (ROOT/'results/results.md').stat().st_size>5000
    checks['all_figures_and_full_results_present']=True
    report={'checks':checks,'all_checks_passed':all(checks.values()),'actual_pdf_pages':actual_pages,'runs':runs}
    (ROOT/'results/completion_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='runs'},indent=2))

if __name__=='__main__':main()
