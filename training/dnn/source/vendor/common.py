"""FP32 training contracts; float64 is reserved for reporting/CPU solver arithmetic."""
import hashlib
import json
import os
import signal
import time
from pathlib import Path
import numpy as np

AGES=np.array([1,10,20,30,50,70,100,150,200,250,300,350,400,450,500],dtype=np.int64)
MEANS=np.array([10.90645,3.39567],dtype=np.float32)
CNN_ARCHITECTURE_VERSION='calendar_cnn_rnn_inputs_fp32_v4'
STATIC_INDICES=np.arange(129,136,dtype=np.int64)
PROFILE_WIDTH=15*2
CONTEXT_WIDTH=PROFILE_WIDTH+len(STATIC_INDICES)
OWN_CONTEXT_WIDTH=CONTEXT_WIDTH+7+1


def model_folder_name(kind):
    return 'cnn_rnn_inputs_fp32_v4' if kind=='cnn' else kind

def site_holdout(nsites,cfg,groups=None):
    """One deterministic site split; all ages stay with their site. No K-Fold."""
    if cfg.get('folds')!=1 or cfg.get('validation_protocol')!='site_holdout':
        raise ValueError('K-Fold disabled: use one site_holdout split')
    fraction=float(cfg['validation_fraction'])
    if nsites<4 or not 0<fraction<1 or cfg.get('shuffle') is not True:raise ValueError('Invalid holdout size or shuffle')
    groups=np.arange(nsites) if groups is None else np.asarray(groups)
    if groups.shape!=(nsites,):raise ValueError('Site grouping shape mismatch')
    unique=np.unique(groups)
    if len(unique)<3:raise ValueError('Too few independent time-series groups')
    order=np.random.RandomState(cfg['random_state']).permutation(len(unique))
    nval=max(1,min(len(unique)-2,int(np.ceil(len(unique)*fraction))))
    selected=unique[order[:nval]]
    validation=np.flatnonzero(np.isin(groups,selected))
    train=np.flatnonzero(~np.isin(groups,selected))
    return train,validation

def covered_raw_columns(channels):
    if channels==13:climate=set(range(129))
    elif channels==136:climate=set(range(136))
    else:raise ValueError('Unsupported climate projection')
    return climate|set(STATIC_INDICES.tolist())
# These are empirical article coefficients, NOT official physical definitions.
OFFSET=np.array([-.900947,-.401412,-.532395,.117938,.259026,.127815,.084656],dtype=np.float32)
SCALE=np.array([.876341,.876,.8413,.954,.844,.8438,.8588],dtype=np.float32)

def f32(a):
    a=np.asarray(a,dtype=np.float32)
    if not np.isfinite(a).all():raise ValueError('Nonfinite numeric data')
    return a

def require_fp32(cfg):
    if cfg.get('neural_dtype')!='float32' or cfg.get('prepared_dtype')!='float32' or cfg.get('precision_policy')!='float32_inputs_native_tree_quantization':
        raise ValueError('FP32 config required; preserve FP64 runs and use a new output_root')

def f64(a):
    a=np.asarray(a,dtype=np.float64)
    if not np.isfinite(a).all():raise ValueError('Nonfinite numeric data')
    return a

def static_fields(raw):
    return f32(np.take(raw[:,0,0,:],STATIC_INDICES,axis=-1))

def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def mse(y,p):
    errors=np.mean((f64(y)-f64(p))**2,axis=0)
    return dict(height=float(errors[0]),agb=float(errors[1]),combined=float(errors.mean()))

def final_output(p,cfg):
    p=f32(p).copy()
    if cfg['final_nonnegative_clip']:np.maximum(p,0,out=p)
    cap=cfg.get('height_upper_cap_normalized')
    if cap is not None:p[:,0]=np.minimum(p[:,0],cap)
    return p

def consensus(predictions,cfg):
    """Shape teachers x test rows x 2, already final normalized outputs."""
    p=f32(predictions)
    if p.ndim!=3 or p.shape[2]!=2:raise ValueError('Teacher shape')
    if len(p)<cfg['minimum_independent_teachers']:raise ValueError('Insufficient teachers')
    median=np.median(p,axis=0)
    span=np.ptp(p,axis=0)
    relative=span/np.maximum(np.abs(median),f32(cfg['agreement_floor_normalized']))
    mask=(relative<=cfg['agreement_threshold']).all(axis=1)
    return mask,median,relative

def data_fingerprint(cfg):
    # Timestamps are only an inexpensive stale-cache guard, not content hashes.
    root=Path(cfg['source_root'])
    paths=[root/'data_global'/'glob_X_fea.npy']+[root/'data_global'/f'glob_Y{a:03d}.npy' for a in AGES]
    paths += [root/'public'/f'test_{s}.npz' for s in ('ssp126','ssp585')]
    return {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in paths}

def config_id(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()

def authorized_csv_experiment(cfg):
    """Explicit user-requested local experiment; never asserts official rule review."""
    path=cfg.get('pseudo_execution_authorization')
    if not path or cfg.get('pseudo_agreement_source')!='external_csv_only':return False
    if not Path(path).exists():return False
    info=json.loads(Path(path).read_text(encoding='utf-8'))
    manifest=json.loads(Path(cfg['pseudo_csv_manifest']).read_text(encoding='utf-8'))
    content_sha=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    valid=(info.get('version')==1 and info.get('scope')=='user_requested_local_csv_pseudo_training'
           and info.get('agreement_source')=='external_csv_only' and bool(info.get('request'))
           and info.get('external_manifest_content_sha256')==content_sha
           and info.get('ssp_initial_transform')==cfg['ssp_initial_transform']
           and info.get('automatic_kaggle_submission') is False)
    if not valid:raise ValueError('CSV experiment authorization does not match inputs/scope')
    return True


def training_guard(cfg):
    require_fp32(cfg)
    if cfg['neural_epochs']<300:raise ValueError('Each neural fit requires at least 300 epochs')
    if cfg['tree_rounds']!=5000:raise ValueError('Exactly 5000 boosting rounds required per target')
    requested_experiment=authorized_csv_experiment(cfg)
    if not cfg['competition_pseudo_labels_permitted'] and not requested_experiment:
        raise RuntimeError('Competition permission for test-input pseudo-labeling is unverified. No training started.')
    if not cfg['ssp_input_definition_reviewed'] and not requested_experiment:
        raise RuntimeError('Review empirical SSP initial-state transform before pseudo-labeling.')
    if len(cfg['models'])!=len(set(cfg['models'])):raise ValueError('Duplicate models')

class BudgetExpired(RuntimeError):pass

_stop_requested=False
def _request_stop(signum,frame):
    global _stop_requested
    _stop_requested=True

def install_stop_handlers():
    if hasattr(signal,'SIGUSR1'):signal.signal(signal.SIGUSR1,_request_stop)
    signal.signal(signal.SIGTERM,_request_stop)

def expired():
    return _stop_requested or time.time()>=float(os.environ.get('CARBON_DEADLINE_UNIX','inf'))

def budget_check():
    if expired():raise BudgetExpired('Time budget reached; preserve last complete checkpoint and native snapshots')

def batch_stage(epoch,cfg):
    levels=cfg['batch_levels']
    if not levels or any(a>=b for a,b in zip(levels,levels[1:])):raise ValueError('Batch levels must increase strictly')
    # Endpoints appear once per turn: 32,...,10000,...,64,32,...
    stages=levels+levels[-2:0:-1]
    position=epoch-cfg.get('batch_schedule_start_epoch',1)
    if position<0:raise ValueError('Epoch precedes batch schedule start')
    offset=stages.index(cfg.get('starting_batch_size',levels[0]))
    index=(position//cfg['epochs_per_batch_level']+offset)%len(stages)
    return dict(requested_batch=stages[index],stage_index=index,epoch_in_stage=position%cfg['epochs_per_batch_level']+1)


class ValidationEarlyStopping:
    """Count completed validation checks without a strictly lower loss."""
    def __init__(self,patience,best=float('inf'),bad_epochs=0):
        if patience<1:raise ValueError('Early stopping patience must be positive')
        self.patience=patience
        self.best=best
        self.bad_epochs=bad_epochs

    def update(self,loss):
        if not np.isfinite(loss):raise ValueError('Nonfinite validation loss')
        if loss<self.best:
            self.best=loss
            self.bad_epochs=0
        else:
            self.bad_epochs+=1
        return self.stopped

    @property
    def stopped(self):
        return self.bad_epochs>=self.patience

    def state_dict(self):
        return dict(patience=self.patience,best=self.best,bad_epochs=self.bad_epochs)


def stopping_policy(cfg):
    return dict(patience=cfg.get('early_stopping_patience',100),starting_batch_size=cfg.get('starting_batch_size',cfg['batch_levels'][0]),
                batch_levels=cfg['batch_levels'],epochs_per_batch_level=cfg['epochs_per_batch_level'])

def save_array(path,array):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.stem+'.tmp.npy')
    array=np.asarray(array)
    np.save(temporary,f32(array) if np.issubdtype(array.dtype,np.floating) else array);os.replace(temporary,path)
