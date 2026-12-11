"""Only assignment models: recurrent encoder-decoders and Transformers."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from data import PAD


class RNNSeq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, embedding=256, hidden=384, layers=2,
                 cell='gru', attention='none', bidirectional=False, dropout=.2, **unused):
        super().__init__()
        self.kind='rnn'; self.cell=cell; self.attention=attention; self.layers=layers
        self.hidden=hidden; self.bidirectional=bidirectional
        self.src_emb=nn.Embedding(src_vocab,embedding,padding_idx=PAD)
        self.tgt_emb=nn.Embedding(tgt_vocab,embedding,padding_idx=PAD)
        self.drop=nn.Dropout(dropout)
        cls=nn.GRU if cell=='gru' else nn.LSTM
        self.encoder=cls(embedding,hidden,layers,batch_first=True,dropout=dropout if layers>1 else 0,
                         bidirectional=bidirectional)
        self.encoder_width=hidden*(2 if bidirectional else 1)
        if bidirectional:
            self.bridge_h=nn.Linear(hidden*2,hidden)
            if cell=='lstm': self.bridge_c=nn.Linear(hidden*2,hidden)
        if attention!='none':
            self.key=nn.Linear(self.encoder_width,hidden,bias=False)
            if attention=='additive':
                self.query=nn.Linear(hidden,hidden,bias=False)
                self.energy=nn.Linear(hidden,1,bias=False)
        self.decoder=cls(embedding+(self.encoder_width if attention!='none' else 0),hidden,layers,
                         batch_first=True,dropout=dropout if layers>1 else 0)
        self.output=nn.Linear(hidden+(self.encoder_width if attention!='none' else 0),tgt_vocab)

    def _bridge(self,h,linear):
        # states [layers*2,B,H] -> [layers,B,H], with directions paired by layer.
        l,b,_=h.shape
        h=h.reshape(self.layers,2,b,self.hidden).permute(0,2,1,3).reshape(self.layers,b,2*self.hidden)
        return torch.tanh(linear(h))

    def encode(self,src):
        lengths=src.ne(PAD).sum(1).cpu()
        packed=pack_padded_sequence(self.drop(self.src_emb(src)),lengths,batch_first=True,enforce_sorted=False)
        memory,state=self.encoder(packed)
        memory,_=pad_packed_sequence(memory,batch_first=True,total_length=src.size(1))
        if self.bidirectional:
            if self.cell=='lstm': state=(self._bridge(state[0],self.bridge_h),self._bridge(state[1],self.bridge_c))
            else: state=self._bridge(state,self.bridge_h)
        keys=self.key(memory) if self.attention!='none' else None
        return {'memory':memory,'mask':src.eq(PAD),'state':state,'keys':keys}

    def step(self,token,enc,state,return_attention=False):
        emb=self.drop(self.tgt_emb(token)).unsqueeze(1)
        weights=None
        if self.attention!='none':
            query=(state[0] if self.cell=='lstm' else state)[-1]
            if self.attention=='additive':
                scores=self.energy(torch.tanh(enc['keys']+self.query(query).unsqueeze(1))).squeeze(-1)
            else:
                # Luong general score h_t^T W h_s; queried by previous decoder state.
                scores=torch.bmm(enc['keys'],query.unsqueeze(-1)).squeeze(-1)
            scores=scores.masked_fill(enc['mask'],float('-inf'))
            weights=F.softmax(scores,dim=-1)
            context=torch.bmm(weights.unsqueeze(1),enc['memory'])
            emb=torch.cat([emb,context],dim=-1)
        out,state=self.decoder(emb,state)
        if self.attention!='none': out=torch.cat([out,context],dim=-1)
        return self.output(self.drop(out[:,0])),state,weights

    def forward(self,src,tgt):
        enc=self.encode(src)
        if self.attention=='none':
            out,_=self.decoder(self.drop(self.tgt_emb(tgt)),enc['state'])
            return self.output(self.drop(out))
        state=enc['state']; outputs=[]
        for i in range(tgt.size(1)):
            out,state,_=self.step(tgt[:,i],enc,state)
            outputs.append(out)
        return torch.stack(outputs,dim=1)


class PositionalEncoding(nn.Module):
    def __init__(self,dim,dropout,max_len=512):
        super().__init__()
        positions=torch.arange(max_len).unsqueeze(1)
        div=torch.exp(torch.arange(0,dim,2)*(-math.log(10000.)/dim))
        pe=torch.zeros(max_len,dim)
        pe[:,0::2]=torch.sin(positions*div); pe[:,1::2]=torch.cos(positions*div)
        self.register_buffer('pe',pe.unsqueeze(0));self.drop=nn.Dropout(dropout)
    def forward(self,x): return self.drop(x+self.pe[:,:x.size(1)])


class MultiHeadAttention(nn.Module):
    """Own Q/K/V, head split, masking, scaled attention and output projection."""
    def __init__(self,dim,heads,dropout):
        super().__init__()
        assert dim%heads==0
        self.heads=heads;self.dk=dim//heads;self.dropout=dropout
        self.q=nn.Linear(dim,dim);self.k=nn.Linear(dim,dim);self.v=nn.Linear(dim,dim);self.out=nn.Linear(dim,dim)
        self.record=False;self.weights=None
    def forward(self,q,k,v,key_padding_mask=None,causal=False):
        b,t,d=q.shape;s=k.size(1)
        def split(x): return x.reshape(b,-1,self.heads,self.dk).transpose(1,2)
        q,k,v=split(self.q(q)),split(self.k(k)),split(self.v(v))
        allowed=torch.ones((b,1,t,s),dtype=torch.bool,device=q.device)
        if key_padding_mask is not None: allowed=allowed & ~key_padding_mask[:,None,None,:]
        if causal: allowed=allowed & torch.ones(t,s,dtype=torch.bool,device=q.device).tril()[None,None]
        if self.record:
            weights=((q@k.transpose(-2,-1))/math.sqrt(self.dk)).masked_fill(~allowed,float('-inf')).softmax(-1)
            self.weights=weights.detach().float().cpu()
        x=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,dropout_p=self.dropout if self.training else 0)
        return self.out(x.transpose(1,2).contiguous().reshape(b,t,d))


class TransformerLayer(nn.Module):
    def __init__(self,dim,heads,ff,dropout,decoder,pre_ln):
        super().__init__();self.decoder=decoder;self.pre_ln=pre_ln
        self.self_attn=MultiHeadAttention(dim,heads,dropout)
        if decoder:self.cross_attn=MultiHeadAttention(dim,heads,dropout)
        self.ff=nn.Sequential(nn.Linear(dim,ff),nn.ReLU(),nn.Dropout(dropout),nn.Linear(ff,dim))
        self.norms=nn.ModuleList([nn.LayerNorm(dim) for _ in range(3 if decoder else 2)])
        self.drop=nn.Dropout(dropout)
    def forward(self,x,pad,memory=None,memory_pad=None):
        def sub(x,f,n):
            return x+self.drop(f(n(x))) if self.pre_ln else n(x+self.drop(f(x)))
        x=sub(x,lambda y:self.self_attn(y,y,y,pad,causal=self.decoder),self.norms[0])
        if self.decoder:
            x=sub(x,lambda y:self.cross_attn(y,memory,memory,memory_pad),self.norms[1])
        return sub(x,self.ff,self.norms[-1])


class TransformerSeq2Seq(nn.Module):
    def __init__(self,src_vocab,tgt_vocab,dim=256,layers=3,heads=4,ff=512,dropout=.2,
                 implementation='torch',pre_ln=False,**unused):
        super().__init__();self.kind='transformer';self.dim=dim;self.implementation=implementation
        self.src_emb=nn.Embedding(src_vocab,dim,padding_idx=PAD)
        self.tgt_emb=nn.Embedding(tgt_vocab,dim,padding_idx=PAD)
        self.pe=PositionalEncoding(dim,dropout)
        self.output=nn.Linear(dim,tgt_vocab)
        if implementation=='torch':
            self.net=nn.Transformer(d_model=dim,nhead=heads,num_encoder_layers=layers,num_decoder_layers=layers,
                dim_feedforward=ff,dropout=dropout,activation='relu',batch_first=True,norm_first=pre_ln)
        else:
            self.encoders=nn.ModuleList([TransformerLayer(dim,heads,ff,dropout,False,pre_ln) for _ in range(layers)])
            self.decoders=nn.ModuleList([TransformerLayer(dim,heads,ff,dropout,True,pre_ln) for _ in range(layers)])
            # Match nn.Transformer's final encoder/decoder LayerNorm.
            self.enc_norm=nn.LayerNorm(dim);self.dec_norm=nn.LayerNorm(dim)
        for p in self.parameters():
            if p.dim()>1:nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.src_emb.weight[PAD].zero_();self.tgt_emb.weight[PAD].zero_()
    def encode(self,src):
        mask=src.eq(PAD);x=self.pe(self.src_emb(src)*math.sqrt(self.dim))
        if self.implementation=='torch':x=self.net.encoder(x,src_key_padding_mask=mask)
        else:
            for layer in self.encoders:x=layer(x,mask)
            x=self.enc_norm(x)
        return {'memory':x,'mask':mask}
    def decode(self,tgt,enc):
        x=self.pe(self.tgt_emb(tgt)*math.sqrt(self.dim));pad=tgt.eq(PAD)
        if self.implementation=='torch':
            causal=torch.ones(tgt.size(1),tgt.size(1),device=tgt.device,dtype=torch.bool).triu(1)
            x=self.net.decoder(x,enc['memory'],tgt_mask=causal,tgt_key_padding_mask=pad,memory_key_padding_mask=enc['mask'])
        else:
            for layer in self.decoders:x=layer(x,pad,enc['memory'],enc['mask'])
            x=self.dec_norm(x)
        return self.output(x)
    def forward(self,src,tgt):return self.decode(tgt,self.encode(src))


def build_model(config,sizes):
    cls=RNNSeq2Seq if config['model']=='rnn' else TransformerSeq2Seq
    return cls(src_vocab=sizes[0],tgt_vocab=sizes[1],**config)


def parameter_count(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)
