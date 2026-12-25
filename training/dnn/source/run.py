"""Paired coordinate ablation. Original labels only; reference CSV is evaluation-only.

Vendor modules are frozen snapshots of existing training code. The control and
coordinate models both have two extra input slots; the control receives zeros.
No spatial neighbors or pseudo targets enter training.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
import common
# Extend the frozen network/context allocation consistently, before imports.
common.OWN_CONTEXT_WIDTH = 47
from common import dump, sha, mse, install_stop_handlers
from data import DataStore
from models import fit_neural, make_network

JOBS = [('swish',False),('swish',True),('cnn',False),('cnn',True)]
SPLIT_SHA = '44e1dfe2d58d18b071256bbcfd1cd10b23c519cabc7ea2e6adb95c5e0431814c'
REFERENCE_SHA = '78a776de7982c1a2676666becc2d798b7c4512654a0be528f8008b7eb3b4d8d7'


def config():
    return json.loads((ROOT/'config.json').read_text())


def code_hashes():
    paths=[ROOT/'run.py',ROOT/'config.json',*sorted((ROOT/'vendor').glob('*.py'))]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def lock(path):
    handle=path.open('a+')
    fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    return handle


def prepare():
    cfg=config();out=Path(cfg['run_root']);out.mkdir(parents=True,exist_ok=True)
    guard=lock(out/'prepare.lock')
    if (out/'prepared.json').exists():
        raise FileExistsError('Prepared run exists; preserve it rather than replacing preprocessing')
    if sha(ROOT/'reference_sites.npz')!=SPLIT_SHA:raise ValueError('Reference split changed')
    split=dict(np.load(ROOT/'reference_sites.npz'))
    train,val=split['train_sites'],split['validation_sites']
    if (len(train),len(val))!=(48736,5416):raise ValueError('Split counts changed')
    if len(np.unique(np.concatenate([train,val])))!=54152:raise ValueError('Split overlap/incomplete')
    store=DataStore(cfg)
    if np.intersect1d(store.groups[train],store.groups[val]).size:raise ValueError('Climate group leakage')
    mask=np.load(ROOT/'mask2d.npy');rc=np.column_stack(np.nonzero(mask))
    if rc.shape!=(54152,2):raise ValueError('Mask mismatch')
    coordinates=np.column_stack([89.75-.5*rc[:,0],-179.75+.5*rc[:,1]]).astype(np.float32)
    test_coordinates=np.full((12342,2),np.nan,dtype=np.float32)
    with (ROOT/'ssp_coordinate_evidence.csv').open(newline='') as file:
        records=list(csv.DictReader(file))
    seen=set()
    for row in records:
        key=(row['scenario'],int(row['site']))
        if key in seen or key[0] not in ('ssp126','ssp585') or not 0<=key[1]<6171:raise ValueError('Invalid coordinate key')
        seen.add(key)
        if row['status']=='UNRESOLVED':
            if any(row[k] for k in ['historical_site','grid_row','grid_col','latitude','longitude']):raise ValueError('Unresolved location invented')
            continue
        if row['status']!='AFFINE_FINGERPRINT_SUPPORTED':raise ValueError('Unexpected coordinate status')
        historical=int(row['historical_site']);pos=np.array([float(row['latitude']),float(row['longitude'])],dtype=np.float32)
        if not np.array_equal(pos,coordinates[historical]):raise ValueError('Coordinate evidence differs from mask')
        test_coordinates[(0 if key[0]=='ssp126' else 6171)+key[1]]=pos
    if len(seen)!=12342:raise ValueError('Incomplete SSP metadata')
    known=np.isfinite(test_coordinates).all(1)
    if int(known.sum())!=11988 or not np.array_equal(known[:6171],known[6171:]):raise ValueError('Known-site count mismatch')
    # Verify that the old prepared cache belongs to the same static input data.
    expected=json.loads((ROOT/'fingerprint_manifest.json').read_text())['slice_sha256']
    for name,array in [('static_train',store.arr['train_context'][:,30:37]),
                       ('static_ssp126',store.arr['test_context'][:6171,30:37]),
                       ('static_ssp585',store.arr['test_context'][6171:,30:37])]:
        if hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()!=expected[name]:raise ValueError('Coordinate/cache identity mismatch: '+name)
    stats=store.fit_stats(train)
    np.savez(out/'stats.npz',**stats)
    np.savez(out/'coordinates.npz',train=coordinates,test=test_coordinates,known=known)
    np.savez(out/'rows.npz',train=(train[:,None]*15+np.arange(15)).ravel(),
             validation=(val[:,None]*15+np.arange(15)).ravel(),
             test_known=(np.flatnonzero(known)[:,None]*15+np.arange(15)).ravel())
    # Reference is checked here only for integrity/ID contract. Values never enter fit.
    reference=ROOT/'reference_0059.csv'
    if sha(reference)!=REFERENCE_SHA:raise ValueError('Reference CSV hash differs')
    with reference.open(newline='') as file:
        reader=csv.DictReader(file)
        if reader.fieldnames!=['id','height','agb']:raise ValueError('Reference columns')
        reference_ids=[r['id'] for r in reader]
    with (Path(cfg['output_root'])/'data/test_ids.csv').open(newline='') as file:
        ids=[r['id'] for r in csv.DictReader(file)]
    if reference_ids!=ids or len(ids)!=185130:raise ValueError('Reference ID contract mismatch')
    print('Hashing read-only prepared cache...',flush=True)
    cache_hashes={p.name:sha(p) for p in sorted((Path(cfg['output_root'])/'data').glob('*.npy'))}
    prepared=dict(status='PREPARED',created_unix=time.time(),train_sites=len(train),validation_sites=len(val),
        train_rows=len(train)*15,validation_rows=len(val)*15,known_ssp_sites_per_scenario=5994,
        known_ssp_rows=179820,unresolved_ssp_rows_excluded=5310,pseudo_training_rows=0,
        reference_role='comparison_only_after_original_validation_checkpoint_selection',
        reference_public_score='0.059 user-reported, not reverified on Kaggle',
        reference_sha256=REFERENCE_SHA,split_sha256=SPLIT_SHA,code_sha256=code_hashes(),
        stats_sha256=sha(out/'stats.npz'),coordinate_sha256=sha(out/'coordinates.npz'),
        rows_sha256=sha(out/'rows.npz'),cache_sha256=cache_hashes,
        input_sha256={name:sha(ROOT/name) for name in ['mask2d.npy','ssp_coordinate_evidence.csv','fingerprint_manifest.json']},
        coordinate_encoding=['latitude / 90','longitude / 180'],control_encoding=[0,0],
        initialization='Same seed and same parameter shapes within each architecture pair',
        data_transform='Existing 13-channel climate summaries and article_empirical_v1 SSP initial-state transform shared by both arms')
    dump(out/'prepared.json',prepared)
    print(json.dumps(prepared,indent=2),flush=True)


class CoordinateStore:
    def __init__(self,base,coords,enabled):
        self.base=base;self.coords=coords;self.enabled=enabled;self.flat_width=base.flat_width+2
    def __getattr__(self,name):return getattr(self.base,name)
    def inputs(self,rows,stats,test=False,sequence=True):
        seq,ctx,flat,baseline=self.base.inputs(rows,stats,test,sequence)
        extra=np.zeros((len(rows),2),dtype=np.float32)
        if self.enabled:
            extra=self.coords['test' if test else 'train'][np.asarray(rows)//15]/np.array([90,180],dtype=np.float32)
            if not np.isfinite(extra).all():raise ValueError('Unknown coordinates requested for coordinate model')
        return seq,np.concatenate([ctx,extra],1),np.concatenate([flat,extra],1),baseline


def verify_prepared(cfg):
    out=Path(cfg['run_root']);info=json.loads((out/'prepared.json').read_text())
    if info['code_sha256']!=code_hashes():raise ValueError('Frozen code/config changed')
    for name,key in [('stats.npz','stats_sha256'),('coordinates.npz','coordinate_sha256'),('rows.npz','rows_sha256')]:
        if sha(out/name)!=info[key]:raise ValueError('Prepared input changed: '+name)
    return out,info


def worker(kind,enabled):
    import torch
    cfg=config();out,info=verify_prepared(cfg)
    name=f'{kind}_'+('coordinates' if enabled else 'control')
    folder=out/name;folder.mkdir(exist_ok=True)
    guard=lock(folder/'worker.lock')
    if (folder/'result.json').exists():raise FileExistsError('Completed fit must not be repeated')
    install_stop_handlers()
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.cuda.set_per_process_memory_fraction(.23)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    base=DataStore(cfg)
    # Read old cache only. RAM copies avoid random reads on the shared network volume.
    for key in base.arr:base.arr[key]=np.asarray(base.arr[key]).copy()
    coords=dict(np.load(out/'coordinates.npz'));stats=dict(np.load(out/'stats.npz'));rows=dict(np.load(out/'rows.npz'))
    store=CoordinateStore(base,coords,enabled)
    # Persist identical initialization fingerprints across the two arms.
    torch.manual_seed(cfg['seed']);initial=make_network(kind,13,store.flat_width)
    digest=hashlib.sha256()
    for key,value in initial.state_dict().items():digest.update(key.encode());digest.update(value.numpy().tobytes())
    dump(folder/'job.json',dict(pid=os.getpid(),kind=kind,coordinates=enabled,seed=cfg['seed'],
        initial_parameter_sha256=digest.hexdigest(),parameters=sum(p.numel() for p in initial.parameters()),
        training_rows=len(rows['train']),pseudo_rows=0,started_unix=time.time()))
    del initial
    print(name,'FIT_START',flush=True)
    predictor=fit_neural(kind,store,stats,rows['train'],np.array([],dtype=np.int64),
                         np.empty((0,2),dtype=np.float32),folder,cfg,validation_rows=rows['validation'])
    val_prediction=predictor.predict(rows['validation'])
    test_prediction=predictor.predict(rows['test_known'],test=True)
    np.save(folder/'validation_predictions.npy',val_prediction)
    np.save(folder/'ssp_known_predictions.npy',test_prediction)
    # Only now read reference target values; never select epochs with these metrics.
    import pandas as pd
    reference=pd.read_csv(ROOT/'reference_0059.csv')
    if sha(ROOT/'reference_0059.csv')!=info['reference_sha256']:raise ValueError('Reference changed')
    selected=reference.iloc[rows['test_known']]
    actual=store.target.reshape(-1,2)[rows['validation']]
    reference_y=selected[['height','agb']].to_numpy(dtype=np.float64)
    result=dict(status='COMPLETE',kind=kind,coordinates=enabled,
        validation_true_mse=mse(actual,val_prediction),ssp_reference_disagreement_mse=mse(reference_y,test_prediction),
        ssp_reference_is_ground_truth=False,known_ssp_rows=len(test_prediction),completed_unix=time.time(),
        weights_sha256=sha(folder/'weights.pt'),network=json.loads((folder/'network.json').read_text()))
    result['by_scenario']={}
    for scenario in ['ssp126','ssp585']:
        mask=selected['id'].str.startswith(scenario+'_').to_numpy()
        result['by_scenario'][scenario]=mse(reference_y[mask],test_prediction[mask])
    # Subset predictions are explicitly not a complete Kaggle submission.
    pd.DataFrame(dict(id=selected['id'].to_numpy(),height=test_prediction[:,0],agb=test_prediction[:,1])).to_csv(folder/'ssp_known_predictions.csv',index=False)
    dump(folder/'result.json',result)
    print(json.dumps(result,indent=2),flush=True)


def status(cfg):
    out=Path(cfg['run_root']);jobs={}
    for kind,enabled in JOBS:
        name=f'{kind}_'+('coordinates' if enabled else 'control');folder=out/name;entry={}
        for filename in ['job.json','result.json','error.json','oom_adjustment.json']:
            if (folder/filename).exists():entry[filename]=json.loads((folder/filename).read_text())
        history=folder/'history.jsonl'
        if history.exists():
            lines=history.read_text().splitlines()
            if lines:entry['latest_epoch']=json.loads(lines[-1])
        jobs[name]=entry
    return jobs


def launch():
    cfg=config();out,info=verify_prepared(cfg);guard=lock(out/'controller.lock')
    if (out/'controller.json').exists():raise FileExistsError('Controller already launched; inspect before resuming')
    children={};logs=[]
    env=dict(os.environ);env.pop('CARBON_DEADLINE_UNIX',None)
    env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
    for kind,enabled in JOBS:
        name=f'{kind}_'+('coordinates' if enabled else 'control')
        logfile=(out/(name+'.log')).open('a');logs.append(logfile)
        args=[sys.executable,'-B','-u',str(ROOT/'run.py'),'worker','--kind',kind]
        if enabled:args.append('--coordinates')
        children[name]=subprocess.Popen(args,stdout=logfile,stderr=subprocess.STDOUT,env=env)
    dump(out/'controller.json',dict(pid=os.getpid(),started_unix=time.time(),jobs={k:p.pid for k,p in children.items()},
         max_parallel=4,max_epochs_per_job=cfg['neural_epochs'],automatic_pod_stop=False))
    while True:
        codes={k:p.poll() for k,p in children.items()};done=all(v is not None for v in codes.values())
        snapshot=dict(state='RUNNING' if not done else ('COMPLETE' if all(v==0 for v in codes.values()) else 'FINISHED_WITH_ERRORS'),
                      updated_unix=time.time(),exit_codes=codes,jobs=status(cfg))
        # Paired comparison only when both members of a pair completed.
        comparison={}
        for kind in ['swish','cnn']:
            a=snapshot['jobs'][kind+'_control'].get('result.json');b=snapshot['jobs'][kind+'_coordinates'].get('result.json')
            if a and b:
                comparison[kind]={metric:{target:b[metric][target]-a[metric][target] for target in ['height','agb','combined']}
                                  for metric in ['validation_true_mse','ssp_reference_disagreement_mse']}
        snapshot['paired_difference_coordinates_minus_control']=comparison
        dump(out/'status.json',snapshot)
        if done:break
        time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','worker','launch','status'])
    parser.add_argument('--kind',choices=['swish','cnn']);parser.add_argument('--coordinates',action='store_true')
    args=parser.parse_args()
    try:
        if args.command=='prepare':prepare()
        elif args.command=='worker':worker(args.kind,args.coordinates)
        elif args.command=='launch':launch()
        else:print(json.dumps(status(config()),indent=2))
    except Exception:
        if args.command=='worker' and args.kind:
            name=args.kind+('_coordinates' if args.coordinates else '_control')
            dump(Path(config()['run_root'])/name/'error.json',dict(pid=os.getpid(),error=traceback.format_exc(),time=time.time()))
        raise
