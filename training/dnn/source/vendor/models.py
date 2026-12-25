"""Seven adapters with explicit GPU/CPU neural placement. Tree precision needs opt-in.

Neural networks use float32 parameters, activations, targets, gradients and Adam
states; no AMP. Gradient accumulation applies only to neural networks.
"""
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
import numpy as np
from common import f32,require_fp32,dump,final_output,sha,batch_stage,budget_check,expired,BudgetExpired,OWN_CONTEXT_WIDTH,ValidationEarlyStopping,stopping_policy

TREE_MODELS=('lightgbm','xgboost','catboost')
TABULAR_NEURAL=('swish',)

def validate_fp32_weights(state):
    import torch
    if any(value.is_floating_point() and value.dtype!=torch.float32 for value in state.values() if isinstance(value,torch.Tensor)):
        raise ValueError('FP32 weights required; do not silently reuse FP64 checkpoints')

def base_values(store,rows,test=False):
    from common import MEANS
    initial=store.arr[('test' if test else 'train')+'_initial']
    return f32(initial[rows//15,rows%15,:2])/MEANS

def atomic_torch_save(torch,path,value):
    weights=value.get('model',value) if isinstance(value,dict) else value
    if isinstance(weights,dict):
        for tensor in weights.values():
            if isinstance(tensor,torch.Tensor) and tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError('Nonfinite model weights; previous checkpoint preserved')
    temp=path.with_suffix('.tmp.pt')
    with temp.open('wb') as handle:
        torch.save(value,handle);handle.flush();os.fsync(handle.fileno())
    for attempt in range(50):
        try:os.replace(temp,path);return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.1)

def archive_checkpoint(torch,folder,epoch,state,cfg):
    interval=cfg.get('archive_every_epochs',50)
    if epoch<1 or epoch%interval:return
    if state.get('epoch')!=epoch or 'epoch_in_progress' in state:raise ValueError('Only complete epochs may be archived')
    dest=folder/'milestones'/f'epoch_{epoch:06d}';dest.mkdir(parents=True,exist_ok=True)
    source=folder/'last.pt';source_sha=sha(source);saved=dest/'state.pt'
    manifest=dest/'snapshot.json'
    if manifest.exists():
        previous=json.loads(manifest.read_text())
        if previous['source_checkpoint_sha256']==source_sha and sha(saved)==previous['state_sha256'] and sha(dest/'weights.pt')==previous['weights_sha256']:return
        raise FileExistsError('Different archived epoch exists; preserve before restarting')
    if saved.exists() and sha(saved)!=source_sha:raise FileExistsError('Archived partial snapshot differs; preserve it')
    temporary=dest/'state.tmp.pt'
    with source.open('rb') as src,temporary.open('wb') as dst:
        shutil.copyfileobj(src,dst,4*1024*1024);dst.flush();os.fsync(dst.fileno())
    os.replace(temporary,saved)
    atomic_torch_save(torch,dest/'weights.pt',state['model'])
    dump(manifest,dict(epoch=epoch,source_checkpoint_sha256=source_sha,state_sha256=sha(saved),weights_sha256=sha(dest/'weights.pt'),
        optimizer='optimizer' in state,scheduler='scheduler' in state,rng='torch_rng' in state and 'cuda_rng' in state,
        batch_schedule=state.get('batch_schedule'),model_config=state.get('model_config'),kind=state.get('kind')))

def make_network(kind,channels,flat_width):
    import torch
    from torch import nn
    torch.set_default_dtype(torch.float32)
    if kind=='cnn':
        from cnn import CalendarCNN
        return CalendarCNN(channels,flat_width)
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            if kind=='swish':
                self.mlp=nn.Sequential(nn.Linear(flat_width,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,2))
            else:
                self.embed=nn.Sequential(nn.Linear(channels*12,64),nn.SiLU())
                recurrent=nn.LSTM if kind=='lstm' else nn.GRU
                self.recurrent=recurrent(64,128,num_layers=2,batch_first=True,dropout=0.)
                self.head=nn.Sequential(nn.Linear(128+OWN_CONTEXT_WIDTH,128),nn.SiLU(),nn.Linear(128,2))
        def forward(self,sequence,context,flat):
            if kind in TABULAR_NEURAL:return self.mlp(flat)
            encoded,_=self.recurrent(self.embed(sequence))
            return self.head(torch.cat((encoded[:,-1],context),dim=1))
    if kind not in ('swish','lstm','gru'):raise ValueError(kind)
    return Network().float()

class TrainingRows:
    def __init__(self,store,real,pseudo,pseudo_y,cfg):
        self.store=store
        self.points=np.concatenate((real,store.ntrain+pseudo)).astype(np.int64)
        target=f32(store.target.reshape(-1,2)[real])
        self.y=np.concatenate((target,f32(pseudo_y)),axis=0)
        self.weights=np.ones(len(self.points),dtype=np.float32)
        h=hashlib.sha256();h.update(self.points.tobytes());h.update(self.y.tobytes());h.update(self.weights.tobytes())
        self.signature=h.hexdigest()

    def fetch(self,index,stats,sequence):
        points=self.points[index];is_test=points>=self.store.ntrain
        seq=np.empty((len(index),40,self.store.cfg['climate_channels']*12),dtype=np.float32) if sequence else None
        ctx=np.empty((len(index),OWN_CONTEXT_WIDTH),dtype=np.float32)
        flat=np.empty((len(index),self.store.flat_width),dtype=np.float32);base=np.empty((len(index),2),dtype=np.float32)
        for test in (False,True):
            mask=is_test==test
            if not mask.any():continue
            rows=points[mask]-(self.store.ntrain if test else 0)
            cc,ct,ff,bb=self.store.inputs(rows,stats,test=test,sequence=sequence)
            if sequence:seq[mask]=cc
            ctx[mask]=ct;flat[mask]=ff;base[mask]=bb
        return seq,ctx,flat,base

class NeuralPredictor:
    def __init__(self,model,kind,store,stats,cfg):self.model,self.kind,self.store,self.stats,self.cfg=model,kind,store,stats,cfg
    def predict(self,rows,test=False):
        import torch
        result=np.empty((len(rows),2),dtype=np.float32);micro=self.cfg['predict_batch'];i=0
        self.model.eval()
        device=next(self.model.parameters()).device
        while i<len(rows):
            budget_check()
            end=min(i+micro,len(rows))
            try:
                c,ctx,flat,base=self.store.inputs(rows[i:end],self.stats,test=test,sequence=self.kind not in TABULAR_NEURAL)
                with torch.no_grad():
                    cc=torch.from_numpy(c).to(device) if c is not None else None
                    delta=self.model(cc,torch.from_numpy(ctx).to(device),torch.from_numpy(flat).to(device))
                    result[i:end]=base+delta.cpu().numpy()
                i=end
            except torch.cuda.OutOfMemoryError:
                if micro==1:raise
                micro=max(1,micro//2);gc.collect();torch.cuda.empty_cache()
        return final_output(result,self.cfg)

def fit_neural(kind,store,stats,real,pseudo,pseudo_y,folder,cfg,validation_rows=None):
    import torch
    require_fp32(cfg)
    if validation_rows is None or not len(validation_rows):
        raise ValueError('Neural training requires validation rows for val_loss monitoring')
    device=torch.device(cfg.get('training_device','cuda'))
    if device.type not in ('cuda','cpu'):raise ValueError('Unsupported training device')
    on_gpu=device.type=='cuda'
    if on_gpu and not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU fallback disabled')
    torch.set_num_threads(4 if on_gpu else cfg.get('cpu_model_threads',24))
    torch.manual_seed(cfg['seed'])
    if on_gpu:torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=make_network(kind,cfg['climate_channels'],store.flat_width).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['neural_lr'],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=4,min_lr=cfg['minimum_lr'])
    dataset=TrainingRows(store,real,pseudo,pseudo_y,cfg)
    micro=cfg['initial_micro_batch'];start=1;last=folder/'last.pt';resume=None;best=float('inf');best_epoch=0
    if not last.exists() and cfg.get('initial_weights_path'):
        initial=Path(cfg['initial_weights_path'])
        state=torch.load(initial,map_location='cpu',weights_only=True);validate_fp32_weights(state)
        model.load_state_dict(state)
        prediction=NeuralPredictor(model,kind,store,stats,cfg).predict(validation_rows)
        best=float(np.mean((prediction-store.target.reshape(-1,2)[validation_rows])**2))
        atomic_torch_save(torch,folder/'best.pt',model.state_dict())
        dump(folder/'warm_start.json',dict(source_sha256=sha(initial),initial_validation_mse=best,
             initial_lr=cfg['neural_lr'],optimizer_restarted=True,scheduler_restarted=True,best_epoch=0))
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        validate_fp32_weights(ck['model'])
        if ck.get('kind')!=kind:raise ValueError('Checkpoint belongs to a different model')
        if ck.get('model_config',{}).get('dtype')!='float32':raise ValueError('Checkpoint precision differs; use a new FP32 output_root')
        if ck['training_signature']!=dataset.signature:raise ValueError('Resume data/weights mismatch')
        if kind=='cnn' and ck.get('model_config',{}).get('architecture')!=model.architecture_spec():
            raise ValueError('CNN checkpoint architecture differs; preserve and use a new output_root')
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        if ck.get('scheduler_monitor')=='val_loss':
            scheduler.load_state_dict(ck['scheduler'])
        else:
            # Keep the optimizer LR, but discard plateau history measured on train loss.
            scheduler.last_epoch=ck['epoch']
            dump(folder/'scheduler_monitor_transition.json',dict(from_monitor='train_loss',to_monitor='val_loss',
                 completed_epochs=ck['epoch'],learning_rates=[g['lr'] for g in optimizer.param_groups]))
        torch.set_rng_state(ck['torch_rng'])
        if on_gpu and ck.get('cuda_rng') is not None:torch.cuda.set_rng_state(ck['cuda_rng'])
        start=ck.get('epoch_in_progress',ck['epoch']+1);micro=ck['micro_batch'];resume=ck
        best=ck.get('best_validation_mse') if ck.get('best_validation_mse') is not None else float('inf');best_epoch=ck.get('best_validation_epoch',0)
        if 'epoch_in_progress' not in ck:archive_checkpoint(torch,folder,ck['epoch'],ck,cfg)
    policy=stopping_policy(cfg)
    previous=resume or {}
    same_policy=previous.get('stopping_policy')==policy
    phase_start=previous['batch_schedule_start_epoch'] if same_policy else start
    old_early=previous.get('early_stopping',{})
    bad_epochs=old_early.get('bad_epochs',0) if old_early.get('patience')==policy['patience'] else 0
    early=ValidationEarlyStopping(policy['patience'],best,bad_epochs)
    cfg=dict(cfg,batch_schedule_start_epoch=phase_start)
    if not same_policy and resume:
        micro=max(micro,min(cfg['initial_micro_batch'],cfg['maximum_micro_batch']))
        dump(folder/'batch_policy_transition.json',dict(start_epoch=start,offset=resume.get('offset',0),
             policy=policy,patience_counter_restarted=not bool(old_early),weights_and_optimizer_preserved=True))
    def checkpoint(epoch,offset,total,weight_sum,updates,complete=False):
        stage=batch_stage(epoch,cfg)
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch if complete else epoch-1,
            training_signature=dataset.signature,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if on_gpu else None,micro_batch=micro,kind=kind,
            batch_schedule=stage,requested_batch=stage['requested_batch'],actual_effective_batch=min(stage['requested_batch'],len(dataset.points)),
            permutation_seed=cfg['seed']+epoch,offset=offset,total_loss_numerator=total,total_loss_denominator=weight_sum,optimizer_updates=updates)
        state['best_validation_mse']=best if np.isfinite(best) else None;state['best_validation_epoch']=best_epoch
        state['scheduler_monitor']='val_loss'
        state['stopping_policy']=policy
        state['batch_schedule_start_epoch']=phase_start
        state['early_stopping']=early.state_dict()
        state['model_config']=dict(kind=kind,climate_channels=cfg['climate_channels'],flat_width=store.flat_width,context_width=OWN_CONTEXT_WIDTH,dtype='float32',device=str(device))
        if kind=='cnn':state['model_config']['architecture']=model.architecture_spec()
        if not complete:state['epoch_in_progress']=epoch
        atomic_torch_save(torch,last,state)
        if complete:archive_checkpoint(torch,folder,epoch,state,cfg)
    def accumulate(indices,denominator):
        loss_value=0.
        for pos in range(0,len(indices),micro):
            ix=indices[pos:pos+micro]
            c,ctx,flat,base=dataset.fetch(ix,stats,kind not in TABULAR_NEURAL)
            cc=torch.from_numpy(c).to(device) if c is not None else None
            prediction=model(cc,torch.from_numpy(ctx).to(device),torch.from_numpy(flat).to(device))
            target=torch.from_numpy(dataset.y[ix]-base).to(device)
            weights=torch.from_numpy(dataset.weights[ix]).to(device)[:,None]
            numerator=((prediction-target).square()*weights).sum();loss=numerator/denominator
            if not torch.isfinite(loss):raise ValueError('Nonfinite neural loss')
            loss.backward();loss_value+=float(numerator.detach())
        return loss_value
    last_save=time.monotonic();last_completed=start-1
    pending_epochs=range(start,cfg['neural_epochs']+1) if not early.stopped else ()
    for epoch in pending_epochs:
        model.train();order=np.random.default_rng(cfg['seed']+epoch).permutation(len(dataset.points));total=0.;weight_sum=0.;updates=0;t0=time.monotonic()
        stage=batch_stage(epoch,cfg);effective=min(stage['requested_batch'],len(order));first_offset=0
        micro=min(micro,effective,cfg['maximum_micro_batch'])
        if resume is not None and resume.get('epoch_in_progress')==epoch:
            first_offset=resume['offset'];total=resume['total_loss_numerator'];weight_sum=resume['total_loss_denominator'];updates=resume['optimizer_updates']
        resume=None
        for offset in range(first_offset,len(order),effective):
            if expired():checkpoint(epoch,offset,total,weight_sum,updates);raise BudgetExpired('Neural paused at optimizer boundary')
            indices=order[offset:offset+effective]
            denominator=2.*float(dataset.weights[indices].sum())
            while True:
                optimizer.zero_grad(set_to_none=True);oom=False
                try:
                    block_loss=accumulate(indices,denominator)
                except torch.cuda.OutOfMemoryError:
                    oom=True
                if oom:
                    optimizer.zero_grad(set_to_none=True)
                    if micro==1:raise torch.cuda.OutOfMemoryError('OOM at micro-batch 1; precision preserved')
                    micro=max(1,micro//2);gc.collect();torch.cuda.empty_cache()
                    dump(folder/'oom_adjustment.json',dict(epoch=epoch,offset=offset,micro_batch=micro,effective_batch=effective));continue
                break
            # Optimizer-step failures are never retried as though no update occurred.
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();updates+=1
            total+=block_loss;weight_sum+=denominator
            if time.monotonic()-last_save>=120:
                checkpoint(epoch,min(offset+effective,len(order)),total,weight_sum,updates);last_save=time.monotonic()
        metric=total/weight_sum
        validation=None
        if validation_rows is not None and len(validation_rows):
            try:prediction=NeuralPredictor(model,kind,store,stats,cfg).predict(validation_rows)
            except BudgetExpired:
                checkpoint(epoch,len(order),total,weight_sum,updates)
                raise
            validation=float(np.mean((prediction-store.target.reshape(-1,2)[validation_rows])**2))
            if validation<best:best=validation;best_epoch=epoch;atomic_torch_save(torch,folder/'best.pt',model.state_dict())
        if not np.isfinite(validation):raise ValueError('Nonfinite validation loss')
        scheduler.step(validation)
        early.update(validation)
        last_completed=epoch
        checkpoint(epoch,len(order),total,weight_sum,updates,complete=True)
        row=dict(epoch=epoch,validation_mse=validation,best_validation_epoch=best_epoch,train_weighted_mse=metric,lr=optimizer.param_groups[0]['lr'],optimizer_updates=updates,micro_batch=micro,
                 effective_batch=effective,requested_batch=stage['requested_batch'],batch_stage=stage,elapsed_sec=time.monotonic()-t0,device=str(device),peak_vram_bytes=torch.cuda.max_memory_allocated() if on_gpu else 0)
        row['early_stopping_bad_epochs']=early.bad_epochs
        with (folder/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        if early.stopped:break
        # Grow only the physical micro-batch when headroom permits; requested
        # effective batch and its update count remain the schedule's values.
        if on_gpu:
            free,total_memory=torch.cuda.mem_get_info()
            if free>total_memory*.5:micro=min(micro*2,cfg['maximum_micro_batch'])
    atomic_torch_save(torch,folder/'final_epoch_weights.pt',model.state_dict())
    best_state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    validate_fp32_weights(best_state)
    model.load_state_dict(best_state)
    atomic_torch_save(torch,folder/'weights.pt',model.state_dict())
    dump(folder/'network.json',dict(kind=kind,climate_channels=cfg['climate_channels'],flat_width=store.flat_width,
         architecture=model.architecture_spec() if kind=='cnn' else None,
         completed_epochs=last_completed,requested_epochs=cfg['neural_epochs'],early_stopping=early.state_dict(),
         early_stopped=early.stopped,best_validation_mse=best if np.isfinite(best) else None,best_validation_epoch=best_epoch,
         exported_checkpoint='best validation MSE',scheduler_monitor='val_loss',device=str(device),
         dropout=0,dtype='float32',weight_sha256=sha(folder/'weights.pt')))
    return NeuralPredictor(model,kind,store,stats,cfg)

class TreePredictor:
    def __init__(self,models,kind,store,stats,cfg):self.models,self.kind,self.store,self.stats,self.cfg=models,kind,store,stats,cfg
    def predict(self,rows,test=False):
        result=np.empty((len(rows),2),dtype=np.float32)
        for i in range(0,len(rows),4096):
            budget_check()
            rr=rows[i:i+4096];x=self.store.matrix(rr,self.stats,test)
            predictions=[]
            for model in self.models:
                if self.kind=='xgboost':
                    import xgboost as xgb
                    value=model.predict(xgb.DMatrix(x))
                else:value=model.predict(x)
                predictions.append(f32(value))
            result[i:i+len(rr)]=base_values(self.store,rr,test)+np.column_stack(predictions)
        return final_output(result,self.cfg)

def fit_tree(kind,store,stats,real,pseudo,pseudo_y,folder,cfg,validation_rows=None):
    require_fp32(cfg)
    # Check combined host allocation before materializing two matrices.
    if (len(real)+len(pseudo))*store.flat_width*8>cfg['max_host_matrix_gib']*2**30:raise MemoryError('Combined tree matrix too large')
    x=store.matrix(real,stats)
    y=f32(store.target.reshape(-1,2)[real])-base_values(store,real)
    pw=1.
    weights=np.ones(len(real),dtype=np.float32)
    if len(pseudo):
        x=np.concatenate((x,store.matrix(pseudo,stats,True)))
        y=np.concatenate((y,f32(pseudo_y)-base_values(store,pseudo,True)))
        weights=np.concatenate((weights,np.full(len(pseudo),pw,dtype=np.float32)))
    vx=None;vb=None;vy=None;best_by_target={}
    for target in range(2):
        previous=folder/f'target{target}_best.json'
        if previous.exists():
            previous_info=json.loads(previous.read_text())
            if 'validation_mse' in previous_info:best_by_target[target]=previous_info['validation_mse']
    if validation_rows is not None and len(validation_rows):
        vx=store.matrix(validation_rows,stats);vb=base_values(store,validation_rows)
        vy=f32(store.target.reshape(-1,2)[validation_rows])
    def observe(model,target,rounds):
        if vx is None:return
        if kind=='xgboost':
            import xgboost as xgb
            residual=model.predict(xgb.DMatrix(vx,nthread=cfg['cpu_threads']))
        else:residual=model.predict(vx)
        prediction=np.maximum(vb[:,target]+f32(residual),0.)
        score=float(np.mean((prediction-vy[:,target])**2))
        with (folder/f'target{target}_validation.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(rounds=rounds,validation_mse=score,early_stopping=False))+'\n')
        if score<best_by_target.get(target,float('inf')):
            best_by_target[target]=score
            suffix='.txt' if kind=='lightgbm' else '.json'
            best_path=folder/f'target{target}.best{suffix}'
            temp=folder/f'target{target}.best.writing{suffix}'
            model.save_model(str(temp));os.replace(temp,best_path)
            dump(folder/f'target{target}_best.json',dict(rounds=rounds,validation_mse=score,sha256=sha(best_path),
                 checkpoint_scope='best among recorded validation points; final target remains full 5000 rounds'))
    models=[]
    for target in range(2):
        budget_check()
        if kind=='lightgbm':
            import lightgbm as lgb
            path=folder/f'target{target}.txt'
            if path.exists():model=lgb.Booster(model_file=str(path))
            else:
                params=dict(objective='regression',learning_rate=cfg['tree_learning_rate'],num_leaves=31,max_depth=6,min_data_in_leaf=50,
                    max_bin=63,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,seed=cfg['seed'],device_type='gpu',gpu_use_dp=False,verbosity=-1,num_threads=cfg['cpu_threads'])
                partial=folder/f'target{target}.partial.txt'
                initial=lgb.Booster(model_file=str(partial)) if partial.exists() else None
                completed=initial.current_iteration() if initial is not None else 0
                def checkpoint_callback(env):
                    rounds=env.model.current_iteration()
                    if rounds%100==0:observe(env.model,target,rounds)
                    if rounds%100==0 or expired():
                        temp=partial.with_suffix('.writing.txt');env.model.save_model(str(temp));os.replace(temp,partial)
                        dump(folder/f'target{target}_progress.json',dict(rounds=rounds,requested_rounds=cfg['tree_rounds'],complete=False))
                    if expired():raise BudgetExpired('LightGBM round-boundary checkpoint saved')
                checkpoint_callback.order=50
                if completed>=cfg['tree_rounds']:model=initial
                else:model=lgb.train(params,lgb.Dataset(x,label=y[:,target],weight=weights),num_boost_round=cfg['tree_rounds']-completed,init_model=initial,callbacks=[checkpoint_callback])
                if model.current_iteration()!=cfg['tree_rounds']:raise RuntimeError('LightGBM stopped before required 5000 rounds; not a completed target')
                model.save_model(str(path))
        elif kind=='xgboost':
            import xgboost as xgb
            if int(xgb.__version__.split('.')[0])<2:raise RuntimeError('XGBoost >=2 required; do not upgrade automatically')
            path=folder/f'target{target}.json'
            if path.exists():model=xgb.Booster();model.load_model(path)
            else:
                partial=folder/f'target{target}.partial.ubj'
                initial=xgb.Booster(model_file=partial) if partial.exists() else None
                completed=initial.num_boosted_rounds() if initial is not None else 0
                class Checkpoint(xgb.callback.TrainingCallback):
                    def after_iteration(self,model,epoch,evals_log):
                        rounds=model.num_boosted_rounds()
                        if rounds%100==0:observe(model,target,rounds)
                        if rounds%100==0 or expired():
                            temp=partial.with_suffix('.writing.ubj');model.save_model(temp);os.replace(temp,partial)
                            dump(folder/f'target{target}_progress.json',dict(rounds=rounds,requested_rounds=cfg['tree_rounds'],complete=False))
                        return expired()
                if completed>=cfg['tree_rounds']:model=initial
                else:model=xgb.train(dict(objective='reg:squarederror',device='cuda',tree_method='hist',max_depth=6,eta=cfg['tree_learning_rate'],
                    max_bin=63,subsample=.8,colsample_bytree=.8,seed=cfg['seed'],nthread=cfg['cpu_threads']),xgb.DMatrix(x,label=y[:,target],weight=weights,nthread=cfg['cpu_threads']),
                    num_boost_round=cfg['tree_rounds']-completed,xgb_model=initial,callbacks=[Checkpoint()])
                if model.num_boosted_rounds()<cfg['tree_rounds']:raise BudgetExpired('XGBoost partial checkpoint saved')
                model.save_model(path)
        elif kind=='catboost':
            from catboost import CatBoostRegressor
            path=folder/f'target{target}.cbm'
            model=CatBoostRegressor(iterations=cfg['tree_rounds'],depth=6,learning_rate=cfg['tree_learning_rate'],loss_function='RMSE',
                task_type='GPU',devices='0',thread_count=cfg['cpu_threads'],random_seed=cfg['seed'],verbose=False,allow_writing_files=True,
                train_dir=str(folder/f'catboost_target{target}'),save_snapshot=True,snapshot_file=str((folder/f'target{target}.cbsnapshot').resolve()),snapshot_interval=60,
                gpu_ram_part=cfg.get('catboost_gpu_ram_part',.35))
            if path.exists():model.load_model(str(path))
            else:
                evaluation=None if vx is None else (vx,vy[:,target]-vb[:,target])
                model.fit(x,y[:,target],sample_weight=weights,eval_set=evaluation,use_best_model=False);model.save_model(str(path))
                dump(folder/f'target{target}_loss_history.json',model.get_evals_result())
                best_iteration=model.get_best_iteration()
                if best_iteration>=0:
                    best_model=model.copy();best_model.shrink(best_iteration+1)
                    best_path=folder/f'target{target}.best.cbm';best_model.save_model(str(best_path))
                    dump(folder/f'target{target}_best.json',dict(rounds=best_iteration+1,metric='native residual RMSE without final clipping',
                         sha256=sha(best_path),final_target_rounds=cfg['tree_rounds'],early_stopping=False))
        else:raise ValueError(kind)
        if kind!='catboost':observe(model,target,cfg['tree_rounds'])
        elif vx is not None:
            prediction=np.maximum(vb[:,target]+f32(model.predict(vx)),0.)
            dump(folder/f'target{target}_validation_final.json',dict(rounds=cfg['tree_rounds'],validation_mse=float(np.mean((prediction-vy[:,target])**2))))
        models.append(model)
        dump(folder/f'target{target}_progress.json',dict(rounds=cfg['tree_rounds'],requested_rounds=cfg['tree_rounds'],complete=True,sha256=sha(path)))
    return TreePredictor(models,kind,store,stats,cfg)

def fit(kind,store,stats,real,pseudo,pseudo_y,folder,cfg,validation_rows=None):
    require_fp32(cfg)
    folder=Path(folder)
    if kind not in TREE_MODELS:
        import torch
        last=folder/'last.pt'
        if last.exists():
            existing=torch.load(last,map_location='cpu',weights_only=False)
            validate_fp32_weights(existing['model'])
            if existing.get('kind')!=kind or existing.get('model_config',{}).get('dtype')!='float32':
                raise ValueError('Model/precision changed; preserve the existing run')
        metadata=folder/'network.json'
        if metadata.exists() and json.loads(metadata.read_text()).get('dtype')!='float32':
            raise ValueError('Legacy FP64 model directory; use a new output_root')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    dump(folder/'training_manifest.json',dict(kind=kind,precision_policy=cfg['precision_policy'],input_dtype='float32',real_rows=len(real),pseudo_rows=len(pseudo),
         pseudo_weight_per_row=1.,pseudo_weight_policy='equal_per_row',pseudo_total_weight_cap=None,
         outer_validation_used_for_training_or_scheduler=False))
    if kind in TREE_MODELS:return fit_tree(kind,store,stats,real,pseudo,pseudo_y,folder,cfg,validation_rows)
    if kind in cfg.get('cpu_neural_models',[]):
        cfg=dict(cfg,training_device='cpu',initial_micro_batch=cfg.get('cpu_micro_batch',512),
                 maximum_micro_batch=cfg.get('cpu_micro_batch',512))
    return fit_neural(kind,store,stats,real,pseudo,pseudo_y,folder,cfg,validation_rows)
