"""Translate German text using a bundled checkpoint on CPU or CUDA."""
import argparse
from pathlib import Path
import torch
from data import TextCodec
from models import build_model
from generation import generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--text', required=True, help='German source sentence')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--beam', type=int, default=1)
    p.add_argument('--alpha', type=float, default=0.6)
    a = p.parse_args()
    if a.beam < 1:
        p.error('--beam must be positive')
    torch.set_num_threads(4)
    ck = torch.load(Path(a.run)/'best.pt', map_location='cpu', weights_only=False)
    cfg = ck['config']
    codec = TextCodec(cfg['tokenizer'])
    model = build_model(cfg, codec.sizes).to(a.device)
    model.load_state_dict(ck['model'])
    model.eval()
    src = torch.tensor([codec.encode(a.text, 'de')], device=a.device)
    ids = generate(model, src, beam=a.beam, alpha=a.alpha)
    print(codec.decode(ids[0]))


if __name__ == '__main__':
    main()
