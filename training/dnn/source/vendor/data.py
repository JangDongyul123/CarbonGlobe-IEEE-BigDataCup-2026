"""mmap input preparation. All processed floating arrays are float32.

FP64 caches are rejected. Original files stay untouched.
"""
import json
import hashlib
import os
import shutil
import zipfile
from pathlib import Path
import numpy as np
from common import AGES, MEANS, OFFSET, SCALE, f32, require_fp32, dump, data_fingerprint,budget_check,STATIC_INDICES,CONTEXT_WIDTH,OWN_CONTEXT_WIDTH,covered_raw_columns,static_fields,authorized_csv_experiment

def climate_fields(raw,channels):
    x=f32(raw)
    if channels==136:return x
    if channels!=13:raise ValueError('climate_channels must be 13 or 136')
    hourly=x[...,33:129].reshape(len(x),40,12,24,4).mean(axis=3,dtype=np.float32)
    return np.concatenate((x[...,:8],x[...,8:33].mean(axis=-1,keepdims=True,dtype=np.float32),hourly),axis=-1)

def summaries(c,context):
    annual=c.mean(axis=2,dtype=np.float32)
    t=np.arange(40,dtype=np.float32)-19.5
    trend=np.einsum('btc,t->bc',annual,t)/np.dot(t,t)
    return np.concatenate((c.mean((1,2)),c.std((1,2)),c.min((1,2)),c.max((1,2)),trend,
                           annual[:,:10].mean(1),annual[:,-10:].mean(1),c.mean(1).reshape(len(c),-1),context),axis=1)

def prepare(cfg, train_only=False):
    require_fp32(cfg)
    if covered_raw_columns(cfg['climate_channels'])!=set(range(136)):raise ValueError('Raw input column omitted')
    root=Path(cfg['source_root']);out=Path(cfg['output_root']);dest=out/('supervised_data' if train_only else 'data')
    if (dest/'complete.json').exists():
        meta=json.loads((dest/'complete.json').read_text(encoding='utf-8'))
        if meta.get('dtype')!='float32' or meta.get('grouping_version')!=2 or meta.get('feature_schema_version')!=cfg['feature_schema_version'] or meta['source_fingerprint']!=data_fingerprint(cfg) or meta['climate_channels']!=cfg['climate_channels'] or meta['ssp_transform']!=cfg['ssp_initial_transform']:
            raise ValueError('Existing prepared data does not match source/config')
        return
    if dest.exists():raise RuntimeError('Incomplete data directory; preserve it and use a new output_root')
    if not train_only and not cfg['ssp_input_definition_reviewed'] and not authorized_csv_experiment(cfg):raise RuntimeError('SSP input definition must be reviewed or a scoped local CSV experiment explicitly requested')
    temp=out/(dest.name+'_preparing')
    temp.mkdir(parents=True,exist_ok=True)
    progress_path=temp/'progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.exists() else dict(train_done=0,ssp126_done=0,ssp585_done=0,fingerprint=data_fingerprint(cfg),channels=cfg['climate_channels'],transform=cfg['ssp_initial_transform'],feature_schema_version=cfg['feature_schema_version'])
    if progress.get('feature_schema_version')!=cfg['feature_schema_version'] or progress['fingerprint']!=data_fingerprint(cfg) or progress['channels']!=cfg['climate_channels'] or progress['transform']!=cfg['ssp_initial_transform']:raise ValueError('Partial preparation belongs to a different source/config')
    x=np.load(root/'data_global'/'glob_X_fea.npy',mmap_mode='r')
    ys=[np.load(root/'data_global'/f'glob_Y{a:03d}.npy',mmap_mode='r') for a in AGES]
    if x.shape[1:]!=(40,12,136) or any(y.shape!=(len(x),41,12,7) for y in ys):raise ValueError('Raw shapes changed')
    n=len(x);nt=6171*2;c=cfg['climate_channels'];summary_width=19*c+CONTEXT_WIDTH
    supervised=out/'supervised_data'
    if not train_only and not progress['train_done'] and (supervised/'complete.json').exists():
        meta=json.loads((supervised/'complete.json').read_text())
        if (meta.get('dtype')!='float32' or meta.get('grouping_version')!=2 or
            meta.get('feature_schema_version')!=cfg['feature_schema_version'] or
            meta['source_fingerprint']!=data_fingerprint(cfg) or meta['climate_channels']!=c or meta['train_sites']!=n or
            meta['ssp_transform']!=cfg['ssp_initial_transform']):raise ValueError('Supervised cache differs from pseudo inputs')
        for key in ('climate','initial','context','summary','target','groups'):
            source=supervised/f'train_{key}.npy';target_path=temp/source.name
            if target_path.exists():
                if not os.path.samefile(source,target_path):raise ValueError('Partial cache differs from supervised cache; preserve it')
            else:os.link(source,target_path)
        progress['train_done']=n;progress['original_cache_reused_read_only']=True;dump(progress_path,progress)
    arrays={}
    for name,sites in ([('train',n)] if train_only else [('train',n),('test',nt)]):
        for key,shape in [('climate',(sites,40,12,c)),('initial',(sites,15,7)),('context',(sites,CONTEXT_WIDTH)),('summary',(sites,summary_width))]:
            path=temp/f'{name}_{key}.npy'
            arrays[name+'_'+key]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=np.float32,shape=shape)
    target_path=temp/'train_target.npy'
    target=np.lib.format.open_memmap(target_path,mode='r+' if target_path.exists() else 'w+',dtype=np.float32,shape=(n,15,2))
    group_path=temp/'train_groups.npy'
    if progress['train_done'] and not group_path.exists():raise ValueError('Partial cache predates time-series grouping; preserve and use new output_root')
    groups=np.lib.format.open_memmap(group_path,mode='r+' if group_path.exists() else 'w+',dtype='S64',shape=(n,))
    test_group_path=temp/'test_groups.npy'
    if (progress['ssp126_done'] or progress['ssp585_done']) and not test_group_path.exists():
        raise ValueError('Partial SSP cache predates grouping; preserve and use new output_root')
    test_groups=np.lib.format.open_memmap(test_group_path,mode='r+' if test_group_path.exists() else 'w+',dtype='S64',shape=(nt,))
    bs=cfg['source_site_batch']
    for start in range(progress['train_done'],n,bs):
        budget_check()
        end=min(start+bs,n);raw=f32(x[start:end])
        initial=np.stack([f32(y[start:end,0,11,:]) for y in ys],axis=1)
        final=np.stack([f32(y[start:end,40,11,:2]) for y in ys],axis=1)/MEANS
        ctx=np.concatenate(((initial[...,:2]/MEANS).reshape(end-start,30),static_fields(raw)),axis=1)
        cc=climate_fields(raw,c)
        # Input-only exact climate sequence fingerprints. Identical series across
        # different site IDs must never be separated between Train and Validation.
        for i in range(end-start):groups[start+i]=hashlib.sha256(np.ascontiguousarray(cc[i,:,:,:129] if c==136 else cc[i]).tobytes()).hexdigest().encode('ascii')
        for key,value in [('climate',cc),('initial',initial),('context',ctx),('summary',summaries(cc,ctx))]:arrays['train_'+key][start:end]=value
        target[start:end]=final
        for key in ('climate','initial','context','summary'):arrays['train_'+key].flush()
        groups.flush();target.flush();progress['train_done']=end;dump(progress_path,progress)
    if train_only:
        dump(temp/'complete.json',dict(train_sites=n,test_sites=0,rows_per_site=15,dtype='float32',
             climate_channels=c,flat_width=summary_width+8,feature_schema_version=cfg['feature_schema_version'],
             source_fingerprint=data_fingerprint(cfg),ssp_transform=cfg['ssp_initial_transform'],grouping_version=2,
             scope='original labeled train only'))
        for array in [*arrays.values(),groups,test_groups,target]:array._mmap.close()
        os.replace(temp,dest)
        return
    for si,scen in enumerate(('ssp126','ssp585')):
        budget_check()
        if progress[scen+'_done']==6171:continue
        # Extract exact original NPY members to temporary disk; no whole NPZ load.
        with zipfile.ZipFile(root/'public'/f'test_{scen}.npz') as z:
            for member in ('test_x.npy','test_y0.npy'):
                path=temp/f'{scen}_{member}'
                if not path.exists() or path.stat().st_size!=z.getinfo(member).file_size:
                    partial=path.with_suffix('.extracting')
                    with z.open(member) as src,partial.open('wb') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
                    os.replace(partial,path)
        tx=np.load(temp/f'{scen}_test_x.npy',mmap_mode='r');iy=np.load(temp/f'{scen}_test_y0.npy',mmap_mode='r')
        if tx.shape!=(6171,40,12,136) or iy.shape!=(6171,15,7):raise ValueError('SSP shape changed')
        for start in range(progress[scen+'_done'],6171,bs):
            budget_check()
            end=min(start+bs,6171);offset=si*6171;raw=f32(tx[start:end]);initial=f32(iy[start:end])
            if cfg['ssp_initial_transform']=='article_empirical_v1':initial=(initial-OFFSET)/SCALE
            elif cfg['ssp_initial_transform']!='identity':raise ValueError('Unknown SSP transformation')
            # No undocumented initial-state clipping. This choice is frozen in config.
            ctx=np.concatenate(((initial[...,:2]/MEANS).reshape(end-start,30),static_fields(raw)),axis=1)
            cc=climate_fields(raw,c)
            for i in range(end-start):test_groups[offset+start+i]=hashlib.sha256(np.ascontiguousarray(cc[i,:,:,:129] if c==136 else cc[i]).tobytes()).hexdigest().encode('ascii')
            for key,value in [('climate',cc),('initial',initial),('context',ctx),('summary',summaries(cc,ctx))]:arrays['test_'+key][offset+start:offset+end]=value
            for key in ('climate','initial','context','summary'):arrays['test_'+key].flush()
            test_groups.flush()
            progress[scen+'_done']=end;dump(progress_path,progress)
        del tx,iy
        (temp/f'{scen}_test_x.npy').unlink();(temp/f'{scen}_test_y0.npy').unlink()
    for array in arrays.values():array.flush();array._mmap.close()
    groups.flush();groups._mmap.close();test_groups.flush();test_groups._mmap.close();target.flush();target._mmap.close();arrays.clear();del target,array,groups,test_groups
    import pandas as pd
    sample=pd.read_csv(root/'public'/'sample_submission.csv',dtype={'id':'string'})
    expected=[f'{scen}_{site}_{age}' for scen in ('ssp126','ssp585') for site in range(6171) for age in AGES]
    if sample.id.tolist()!=expected:raise RuntimeError('Official IDs do not match scenario/site/age mapping')
    sample[['id']].to_csv(temp/'test_ids.csv',index=False)
    dump(temp/'complete.json',dict(train_sites=n,test_sites=nt,rows_per_site=15,dtype='float32',
         climate_channels=c,summary_width=summary_width,flat_width=summary_width+8,feature_schema_version=cfg['feature_schema_version'],
         source_fingerprint=data_fingerprint(cfg),ssp_transform=cfg['ssp_initial_transform'],grouping_version=2,
         grouping='SHA256 of complete model-input climate sequence per original site; all ages grouped'))
    os.replace(temp,dest)

class DataStore:
    def __init__(self,cfg,train_only=False):
        require_fp32(cfg)
        self.cfg=cfg;folder=Path(cfg['output_root'])/('supervised_data' if train_only else 'data')
        self.meta=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        if self.meta.get('dtype')!='float32' or self.meta.get('feature_schema_version')!=cfg['feature_schema_version']:raise ValueError('Cache dtype/schema mismatch; preserve FP64 data and use a new run')
        self.arr={}
        for group in (('train',) if train_only else ('train','test')):
            for key in ('climate','initial','context','summary'):
                a=np.load(folder/f'{group}_{key}.npy',mmap_mode='r')
                if a.dtype!=np.float32:raise TypeError('Processed arrays must be float32')
                self.arr[group+'_'+key]=a
        self.target=np.load(folder/'train_target.npy',mmap_mode='r')
        self.groups=np.load(folder/'train_groups.npy',mmap_mode='r')
        self.test_groups=np.load(folder/'test_groups.npy',mmap_mode='r')
        if self.target.dtype!=np.float32:raise TypeError('Target dtype')
        self.ntrain=self.meta['train_sites']*15;self.ntest=self.meta['test_sites']*15
        self.flat_width=self.meta['flat_width']

    def unscaled(self,rows,test=False,sequence=True):
        rows=np.asarray(rows,dtype=np.int64);site,age=rows//15,rows%15;g='test' if test else 'train'
        initial=f32(self.arr[g+'_initial'][site,age]);ctx=f32(self.arr[g+'_context'][site])
        logage=np.log1p(AGES[age]).astype(np.float32)[:,None]
        own=np.concatenate((ctx,initial,logage),axis=1)
        tab=np.concatenate((f32(self.arr[g+'_summary'][site]),initial,logage),axis=1)
        cc=f32(self.arr[g+'_climate'][site]) if sequence else None
        return cc,own,tab,initial[:,:2]/MEANS

    def fit_stats(self,train_sites):
        rng=np.random.default_rng(self.cfg['seed'])
        sites=rng.choice(train_sites,min(len(train_sites),self.cfg['stats_site_sample']),replace=False)
        rows=(sites[:,None]*15+np.arange(15)).reshape(-1)
        _,own,tab,_=self.unscaled(rows,sequence=False)
        cc=f32(self.arr['train_climate'][sites]).reshape(-1,self.cfg['climate_channels'])
        stats={}
        for name,value in [('climate',cc),('context',own),('flat',tab)]:
            stats[name+'_median']=f32(np.median(value,axis=0))
            q=np.quantile(value,[.25,.75],axis=0)
            stats[name+'_scale']=f32(np.where(q[1]-q[0]>1e-12,q[1]-q[0],1.))
        return stats

    def inputs(self,rows,stats,test=False,sequence=True):
        c,ctx,tab,base=self.unscaled(rows,test=test,sequence=sequence)
        if sequence:
            c=(c-stats['climate_median'])/stats['climate_scale']
            c=c.reshape(len(c),40,-1)
        ctx=(ctx-stats['context_median'])/stats['context_scale']
        tab=(tab-stats['flat_median'])/stats['flat_scale']
        return f32(c) if sequence else None,f32(ctx),f32(tab),f32(base)

    def matrix(self,rows,stats,test=False):
        rows=np.asarray(rows,dtype=np.int64)
        nbytes=len(rows)*self.flat_width*4
        if nbytes>self.cfg['max_host_matrix_gib']*2**30:raise MemoryError('Matrix exceeds configured host memory limit; reduce feature channels or use external-memory backend')
        result=np.empty((len(rows),self.flat_width),dtype=np.float32)
        for i in range(0,len(rows),4096):result[i:i+4096]=self.inputs(rows[i:i+4096],stats,test,sequence=False)[2]
        return result
