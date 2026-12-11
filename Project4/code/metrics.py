"""Fixed English evaluation protocol for every architecture and tokenizer."""
import numpy as np
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer


def lexical_metrics(predictions,references):
    scores={}; signatures={}
    for order in [1,2,4]:
        metric=BLEU(max_ngram_order=order)  # package defaults: 13a, mixed case, exp smoothing
        scores[f'bleu{order}']=metric.corpus_score(predictions,[references]).score
        signatures[f'bleu{order}']=str(metric.get_signature())
    rouge=RougeScorer(['rougeL'])  # defaults, including use_stemmer=False
    per=[rouge.score(r,p)['rougeL'] for p,r in zip(predictions,references)]
    scores['rougeL']=100*float(np.mean([x.fmeasure for x in per]))
    scores['length_ratio']=sum(len(p.split()) for p in predictions)/sum(len(r.split()) for r in references)
    scores['empty_rate']=float(np.mean([not p.strip() for p in predictions]))
    return scores,signatures
