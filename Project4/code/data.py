"""Official Multi30k splits; fit all tokenizers exclusively on training text."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL = ['<pad>', '<bos>', '<eos>', '<unk>']


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def prepare():
    from datasets import load_dataset
    # Pin and record the upstream revision rather than reshuffling or filtering rows.
    revision = '4589883f3d09d4ef6361784e03f0ead219836469'
    ds = load_dataset('bentrevett/multi30k', revision=revision, cache_dir=str(ROOT/'data/hf'))
    manifest = {'dataset': 'bentrevett/multi30k', 'revision': revision,
                'direction': 'de->en', 'splits': {}}
    for split, count in [('train', 29000), ('validation', 1014), ('test', 1000)]:
        rows = [{'de': r['de'], 'en': r['en']} for r in ds[split]]
        assert len(rows) == count, (split, len(rows))
        body = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
        path = ROOT/'data'/f'{split}.jsonl'
        path.write_text(body)
        manifest['splits'][split] = {'rows': count, 'sha256': hashlib.sha256(body.encode()).hexdigest(),
                                     'fingerprint': ds[split]._fingerprint}
    dump(ROOT/'data/manifest.json', manifest)
    print(json.dumps(manifest, indent=2))
    for kind in ['word', 'bpe']:
        TextCodec.fit(kind)


class TextCodec:
    def __init__(self, kind='word'):
        self.kind = kind
        self.path = ROOT/'data'/f'tokenizer_{kind}.json'
        spec = json.loads(self.path.read_text())
        if kind == 'word':
            from sacremoses import MosesTokenizer, MosesDetokenizer
            self.vocabs = spec['vocabs']
            self.stoi = {lang: {w: i for i,w in enumerate(v)} for lang,v in self.vocabs.items()}
            self.tok = {lang: MosesTokenizer(lang=lang) for lang in ['de','en']}
            self.detok = MosesDetokenizer(lang='en')
        else:
            from tokenizers import Tokenizer
            self.bpe = Tokenizer.from_file(str(self.path))
        self.sizes = [self.size('de'), self.size('en')]

    @staticmethod
    def fit(kind):
        rows = [json.loads(s) for s in (ROOT/'data/train.jsonl').read_text().splitlines()]
        path = ROOT/'data'/f'tokenizer_{kind}.json'
        if kind == 'word':
            from sacremoses import MosesTokenizer
            vocabs = {}
            for lang in ['de','en']:
                tok = MosesTokenizer(lang=lang)
                counts = collections.Counter(w for r in rows for w in tok.tokenize(r[lang].lower(), escape=False))
                # Deterministic frequency ordering; validation/test never contribute words.
                words = sorted((w for w,c in counts.items() if c >= 2), key=lambda w:(-counts[w],w))
                vocabs[lang] = SPECIAL + words
            dump(path, {'kind': kind, 'lowercase': True, 'min_frequency': 2, 'vocabs': vocabs})
        else:
            from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
            t = Tokenizer(models.BPE(unk_token='<unk>'))
            t.normalizer = normalizers.Lowercase()
            t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
            t.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(vocab_size=8000, min_frequency=2, special_tokens=SPECIAL,
                                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
            t.train_from_iterator((r[lang] for r in rows for lang in ['de','en']), trainer=trainer)
            t.save(str(path))
        codec = TextCodec(kind)
        stats = {'kind': kind, 'vocab_sizes': codec.sizes, 'fit_split': 'train', 'splits': {}}
        for split in ['train','validation','test']:
            data = read_rows(split)
            stats['splits'][split] = {}
            for lang in ['de','en']:
                ids = [codec.encode(r[lang],lang)[1:-1] for r in data]
                lengths = sorted(map(len, ids)); total=sum(lengths)
                stats['splits'][split][lang] = {'tokens': total, 'unk_tokens': sum(x.count(UNK) for x in ids),
                    'mean_length': total/len(ids), 'max_length': max(lengths),
                    'p95_length': lengths[int(.95*(len(lengths)-1))]}
        dump(ROOT/'data'/f'stats_{kind}.json', stats)
        print(json.dumps(stats, indent=2))

    def size(self, lang):
        return len(self.vocabs[lang]) if self.kind == 'word' else self.bpe.get_vocab_size()

    def encode(self, text, lang):
        if self.kind == 'word':
            ids = [self.stoi[lang].get(w,UNK) for w in self.tok[lang].tokenize(text.lower(),escape=False)]
        else:
            ids = self.bpe.encode(text).ids
        return [BOS]+ids+[EOS]

    def decode(self, ids):
        ids = list(ids)
        if EOS in ids: ids = ids[:ids.index(EOS)]
        ids = [i for i in ids if i not in [PAD,BOS]]
        if self.kind == 'word':
            return self.detok.detokenize([self.vocabs['en'][i] for i in ids])
        return self.bpe.decode(ids, skip_special_tokens=True).strip()


def read_rows(split):
    return [json.loads(s) for s in (ROOT/'data'/f'{split}.jsonl').read_text().splitlines()]


class TranslationData(Dataset):
    def __init__(self, split, codec):
        self.rows = read_rows(split)
        self.pairs = [(torch.tensor(codec.encode(r['de'],'de')),torch.tensor(codec.encode(r['en'],'en'))) for r in self.rows]
    def __len__(self): return len(self.pairs)
    def __getitem__(self,i): return (*self.pairs[i],i)


def collate(batch):
    from torch.nn.utils.rnn import pad_sequence
    s,t,i=zip(*batch)
    return pad_sequence(s,batch_first=True,padding_value=PAD), pad_sequence(t,batch_first=True,padding_value=PAD),torch.tensor(i)


def loader(ds, batch_size, shuffle=False, seed=42):
    return DataLoader(ds,batch_size=batch_size,shuffle=shuffle,collate_fn=collate,num_workers=0,
                      pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(seed))


if __name__=='__main__':
    prepare()
