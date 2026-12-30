"""E23 from-scratch causal GPT and deterministic lossless schema-byte tokenizer."""
import math
from urllib.parse import quote,unquote
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from src.per_value_hierarchical_te import ORIGINAL,NUMERIC,CATEGORICAL,BOOLEAN

PAD,BOS,EOS,FRAUD,LEGIT,SEP,KV,UNK,MISSING=range(9)
FIELD_START=9;BYTE_START=FIELD_START+len(ORIGINAL);VOCAB_SIZE=BYTE_START+256
SPECIAL={'PAD':PAD,'BOS':BOS,'EOS':EOS,'FRAUD':FRAUD,'LEGIT':LEGIT,'FIELD_SEPARATOR':SEP,'NAME_VALUE_SEPARATOR':KV,'UNK':UNK,'MISSING':MISSING}
MODEL=dict(layers=4,hidden=256,heads=4,expansion=4,dropout=.1,context=256,vocab=VOCAB_SIZE,
           layer_norm_epsilon=1e-5,weight_tying=True,initial_std=.02,attention='PyTorch SDPA causal')


def escape(value):return quote(str(value),safe='-._~')


def encode_fields(row):
    if set(row)!=set(ORIGINAL):raise ValueError('Exactly original24 fields required; target/id forbidden')
    fields=[]
    for i,name in enumerate(ORIGINAL):
        value=str(row[name]);body=[MISSING] if value=='' else [BYTE_START+b for b in escape(value).encode('ascii')]
        fields.append(np.asarray([SEP,FIELD_START+i,KV]+body,dtype=np.uint16))
    return fields


def pack_fields(fields,order=None):
    if len(fields)!=24:raise ValueError('Exactly24 field blocks')
    order=np.arange(24) if order is None else np.asarray(order)
    if sorted(order.tolist())!=list(range(24)):raise ValueError('Permutation must contain each whole field once')
    return np.concatenate([fields[i] for i in order]+[np.array([EOS],np.uint16)])


def decode_suffix(tokens):
    a=[int(x) for x in tokens if int(x)!=PAD]
    if not a or a[-1]!=EOS:raise ValueError('EOS required')
    result={};pos=0
    while pos<len(a)-1:
        if a[pos]!=SEP or pos+2>=len(a) or a[pos+2]!=KV:raise ValueError('Invalid field boundary')
        index=a[pos+1]-FIELD_START
        if not 0<=index<24 or ORIGINAL[index] in result:raise ValueError('Invalid/duplicate field')
        pos+=3;body=[]
        while pos<len(a)-1 and a[pos]!=SEP:body.append(a[pos]);pos+=1
        if body==[MISSING]:value=''
        else:
            if not body or any(not BYTE_START<=x<VOCAB_SIZE for x in body):raise ValueError('Invalid byte value')
            value=unquote(bytes(x-BYTE_START for x in body).decode('ascii'),errors='strict')
        result[ORIGINAL[index]]=value
    if set(result)!=set(ORIGINAL):raise ValueError('Missing fields')
    return result


def field_orders(ids,epoch,learner):
    """Row/epoch-addressable permutation, independent of batch boundaries and Torch RNG."""
    with np.errstate(over='ignore'):
        x=np.asarray(ids,dtype=np.uint64)[:,None]+np.arange(24,dtype=np.uint64)[None,:]*np.uint64(0x9E3779B97F4A7C15)
        x=x^np.uint64(int(learner)+1000003*(int(epoch)+1));x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB);x=x^(x>>np.uint64(31))
    return np.argsort(x,axis=1,kind='stable')


class TokenCache:
    def __init__(self,folder):
        from pathlib import Path
        p=Path(folder);self.tokens=np.load(p/'tokens.npy',mmap_mode='r');self.bounds=np.load(p/'bounds.npy',mmap_mode='r')
        self.ids=np.load(p/'ids.npy',mmap_mode='r');self.y=np.load(p/'y.npy',mmap_mode='r')
    def suffix(self,index,order=None):
        b=self.bounds[index];fields=[self.tokens[index,int(b[j]):int(b[j+1])] for j in range(24)]
        return pack_fields(fields,order)
    def token_counts(self,indices):return np.asarray(self.bounds[indices,-1],dtype=np.int64)+1
    def batch(self,indices,labels,context,device,orders=None):
        ix=np.asarray(indices);labels=np.asarray(labels)
        if labels.shape!=ix.shape or not np.isin(labels,[0,1]).all():raise ValueError('Explicit candidate/true binary prefixes required')
        a=np.full((len(ix),context),PAD,np.int64)
        for j,index in enumerate(ix):
            suffix=self.suffix(int(index),None if orders is None else orders[j]);seq=np.concatenate([[BOS,FRAUD if labels[j] else LEGIT],suffix])
            if len(seq)>context:raise ValueError('No truncation: serialized row exceeds context')
            a[j,:len(seq)]=seq
        return torch.as_tensor(a,device=device)


class CausalBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg['hidden'];self.heads=cfg['heads'];self.drop=cfg['dropout']
        if d%self.heads:raise ValueError('Hidden must divide heads')
        self.ln1=nn.LayerNorm(d,eps=cfg['layer_norm_epsilon']);self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d)
        self.ln2=nn.LayerNorm(d,eps=cfg['layer_norm_epsilon']);self.fc=nn.Linear(d,d*cfg['expansion']);self.proj=nn.Linear(d*cfg['expansion'],d);self.residual=nn.Dropout(self.drop)
    def forward(self,x):
        b,l,d=x.shape;q,k,v=self.qkv(self.ln1(x)).reshape(b,l,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        # Right padding + causal attention: real tokens cannot attend to future PADs.
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=self.drop if self.training else 0.)
        x=x+self.residual(self.out(a.transpose(1,2).reshape(b,l,d)))
        return x+self.residual(self.proj(F.gelu(self.fc(self.ln2(x)),approximate='tanh')))


class TargetFirstGPT(nn.Module):
    def __init__(self,config=None):
        super().__init__();self.config=dict(MODEL if config is None else config);c=self.config;d=c['hidden']
        self.token=nn.Embedding(c['vocab'],d);self.position=nn.Embedding(c['context'],d);self.drop=nn.Dropout(c['dropout'])
        self.blocks=nn.ModuleList([CausalBlock(c) for _ in range(c['layers'])]);self.norm=nn.LayerNorm(d,eps=c['layer_norm_epsilon']);self.head=nn.Linear(d,c['vocab'],bias=False);self.head.weight=self.token.weight;self.activation_checkpointing=False
        self.apply(self._init)
        for name,p in self.named_parameters():
            if name.endswith(('out.weight','proj.weight')):nn.init.normal_(p,mean=0.,std=c['initial_std']/math.sqrt(2*c['layers']))
    def _init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,mean=0.,std=self.config['initial_std'])
            if isinstance(m,nn.Linear) and m.bias is not None:nn.init.zeros_(m.bias)
        elif isinstance(m,nn.LayerNorm):nn.init.ones_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,tokens):
        if tokens.ndim!=2 or tokens.shape[1]>self.config['context']:raise ValueError('Invalid sequence shape/context')
        x=self.drop(self.token(tokens)+self.position(torch.arange(tokens.shape[1],device=tokens.device))[None])
        for block in self.blocks:
            x=checkpoint(block,x,use_reentrant=False,preserve_rng_state=True) if self.activation_checkpointing and self.training else block(x)
        return self.head(self.norm(x))


def feature_terms(logits,tokens):
    """Causal next-token loss: predict token2 onward, including EOS, excluding label/PAD."""
    targets=tokens[:,1:];mask=(torch.arange(1,tokens.shape[1],device=tokens.device)[None]>=2)&(targets!=PAD)
    loss=F.cross_entropy(logits[:,:-1].float().transpose(1,2),targets,reduction='none')
    return loss,mask


def feature_ll(logits,tokens):
    loss,mask=feature_terms(logits,tokens)
    return -(loss*mask).sum(1,dtype=torch.float64),mask.sum(1)


def feature_loss_sum(logits,tokens):
    loss,mask=feature_terms(logits,tokens);return (loss*mask).sum(),int(mask.sum())


def learning_rate(step,total,base=.0005):
    if not 1<=step<=total:raise ValueError('Completed optimizer update index must be1..total')
    warmup=max(1,math.ceil(.02*total))
    if step<=warmup:return base*step/warmup
    return base*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup)))


def conditional_scores(model,cache,indices,context,micro,device,check=lambda:None):
    """Candidate prefixes only: this API does not accept validation targets."""
    model.eval();parts=[]
    with torch.no_grad():
        for start in range(0,len(indices),micro):
            check();ix=indices[start:start+micro];columns=[]
            for label in [0,1]:
                tokens=cache.batch(ix,np.full(len(ix),label),context,device)
                ll,_=feature_ll(model(tokens),tokens);columns.append(ll.cpu().numpy())
            parts.append(np.column_stack(columns))
    result=np.concatenate(parts);assert np.isfinite(result).all();return result[:,0],result[:,1]
