"""E22 controlled raw-lexeme shared CNN. No target encodings or external weights."""
import numpy as np,torch
from torch import nn
from src.per_value_hierarchical_te import NUMERIC,CATEGORICAL,BOOLEAN,ORIGINAL
VOCAB=['PAD','UNK','MISSING']+list('0123456789.-+eE');IDS={s:i for i,s in enumerate(VOCAB)}
CONFIG=dict(char_embedding=16,channels=[32,64],kernel=3,column_embedding=16,projection=64,aggregation='masked_mean',category_embedding=8,head=[128,64],dropout=.2,max_length=48)

def tokenize(value,length=48):
    s=str(value);out=np.zeros(length,np.uint8)
    if s=='':out[0]=2;return out
    if len(s)>length:raise ValueError('No truncation: capacity exceeded')
    for i,c in enumerate(s):out[i]=IDS.get(c,1)
    return out

class CategoryMap:
    def fit(self,raw,indices):
        self.population=np.asarray(indices).copy();self.vocabs=[{str(v):j+2 for j,v in enumerate(sorted(set(raw[indices,c].tolist())-{'',' '}))} for c in range(5)];return self
    def transform(self,raw):return np.column_stack([[1 if str(v) in ['',' '] else table.get(str(v),0) for v in raw[:,c]] for c,table in enumerate(self.vocabs)]).astype(np.int64)
    @property
    def sizes(self):return [len(v)+2 for v in self.vocabs]

class SharedDigitCNN(nn.Module):
    def __init__(self,categories):
        super().__init__();self.char=nn.Embedding(len(VOCAB),16,padding_idx=0);self.conv1=nn.Conv1d(16,32,3,padding=1);self.conv2=nn.Conv1d(32,64,3,padding=1);self.column=nn.Embedding(13,16);self.project=nn.Sequential(nn.Linear(80,64),nn.GELU());self.cats=nn.ModuleList([nn.Embedding(n,8) for n in categories]);self.head=nn.Sequential(nn.Linear(110,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,tokens,categories,booleans):
        b,f,l=tokens.shape
        if f!=13:raise ValueError('Exactly13 numeric fields')
        mask=((tokens!=0)&(tokens!=2)).reshape(b*f,l);x=self.char(tokens.reshape(b*f,l)).transpose(1,2);m=mask[:,None,:]
        x=torch.nn.functional.gelu(self.conv1(x))*m;x=torch.nn.functional.gelu(self.conv2(x))*m;x=(x.sum(-1)/mask.sum(-1).clamp_min(1)[:,None]).reshape(b,13,64)
        identity=self.column(torch.arange(13,device=tokens.device))[None].expand(b,-1,-1);field=self.project(torch.cat([x,identity],-1));present=mask.any(-1).reshape(b,13,1);numeric=(field*present).sum(1)/present.sum(1).clamp_min(1)
        cat=torch.cat([embedding(categories[:,c]) for c,embedding in enumerate(self.cats)],1);return self.head(torch.cat([numeric,cat,booleans],1)).squeeze(-1)

def tensor_batch(tokens,cats,flags,indices,device):
    return (torch.as_tensor(np.asarray(tokens[indices]).copy(),dtype=torch.long,device=device),torch.as_tensor(cats[indices],dtype=torch.long,device=device),torch.as_tensor(flags[indices],dtype=torch.float32,device=device))

def accumulated_step(model,opt,t,c,b,y,micro):
    opt.zero_grad(set_to_none=True)
    for start in range(0,len(y),micro):
        z=model(t[start:start+micro],c[start:start+micro],b[start:start+micro]);torch.nn.functional.binary_cross_entropy_with_logits(z,y[start:start+micro],reduction='sum').div(len(y)).backward()
    opt.step()


def frozen_blends(reference, cnn, folds):
    """The three preregistered recipes; rank scores are fold-local midranks."""
    from scipy.special import expit, logit
    from scipy.stats import rankdata
    reference=np.asarray(reference);cnn=np.asarray(cnn);folds=np.asarray(folds)
    if reference.shape!=cnn.shape or reference.shape!=folds.shape:raise ValueError('Unaligned predictions')
    if not np.isfinite(reference).all() or not np.isfinite(cnn).all():raise ValueError('Nonfinite predictions')
    if ((reference<0)|(reference>1)|(cnn<0)|(cnn>1)).any():raise ValueError('Invalid probabilities')
    r=logit(np.clip(reference,1e-6,1-1e-6));c=logit(np.clip(cnn,1e-6,1-1e-6));rank=np.empty(len(cnn))
    for fold in np.unique(folds):
        mask=folds==fold;n=mask.sum()
        rank[mask]=.75*(rankdata(reference[mask],method='average')-.5)/n+.25*(rankdata(cnn[mask],method='average')-.5)/n
    return {'R22-A':expit(.9*r+.1*c),'R22-B':expit(.75*r+.25*c),'R22-C':rank}


def assign_oof(logits,fold_ids,indices,values,fold):
    indices=np.asarray(indices);values=np.asarray(values)
    if indices.ndim!=1 or values.shape!=indices.shape or len(np.unique(indices))!=len(indices):raise ValueError('Duplicate or misaligned indices')
    if (indices<0).any() or (indices>=len(logits)).any():raise ValueError('Invalid row index')
    if not np.isnan(logits[indices]).all() or not np.isfinite(values).all():raise ValueError('Duplicate/nonfinite OOF predictions')
    logits[indices]=values;fold_ids[indices]=fold


def finalize_oof(logits,fold_ids):
    if not np.isfinite(logits).all() or not np.isin(fold_ids,[1,2,3]).all():raise ValueError('Incomplete OOF')


def allowed_populations(saved,phase,fold):
    if phase not in ['inner','outer']:raise ValueError('Unknown training phase')
    ti=np.asarray(saved[f'{phase}_train_{fold}']);vi=np.asarray(saved[f'{phase}_valid_{fold}'])
    if np.intersect1d(ti,vi).size:raise ValueError('Training/validation overlap')
    if phase=='inner':
        outer=np.asarray(saved[f'outer_train_{fold}'])
        if not np.isin(ti,outer).all() or not np.isin(vi,outer).all():raise ValueError('Inner population escapes outer training')
    return ti,vi


def scientific_gate(deltas,all_fits_valid):
    """Pre-outcome operationalization: leave any one fold out, total gain stays positive."""
    a=np.asarray(deltas,dtype=float)
    if a.shape!=(2,3) or not np.isfinite(a).all():raise ValueError('Need all six paired fold deltas')
    strict=bool(all_fits_valid and (a.mean(1)>=.0005).all() and ((a>0).sum(1)>=2).all() and a.min()>=-.001)
    not_single_fold=bool(a.sum()-a.max()>0)
    exploratory=bool(all_fits_valid and (a.mean(1)>0).all() and (a>0).sum()>=4 and not_single_fold)
    return dict(strict=strict,exploratory=exploratory,not_single_fold_driven=not_single_fold)
