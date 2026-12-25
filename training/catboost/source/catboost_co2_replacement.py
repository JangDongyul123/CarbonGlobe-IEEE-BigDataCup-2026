"""Two exact CO2 feature arms, frozen DNN halves, new CatBoost only."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import argparse,csv,hashlib,json,subprocess,sys,time,traceback
import numpy as np
POD=Path('/workspace/carbonglobe-runs/podb-rtx6000-fusion-36h')
ORIG=POD/'co2_lightgbm_ablation_20261110';OUT=POD/'catboost_co2_replacement_20261112';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ORIG));import run_ablation as old
ARMS=['CUM_ABOVE_YEAR1','MEAN_LAST_3Y']
REG=POD/'environment90_twostage_20261111'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False));q.replace(p)
def readcsv(p):
    with p.open(newline='') as f:rd=csv.DictReader(f);assert rd.fieldnames==['id','height','agb'];a=list(rd)
    return [v['id'] for v in a],np.array([[float(v['height']),float(v['agb'])] for v in a])
def align(z,rr):
    z=dict(z);idx=np.argsort(z['rows']);at=np.searchsorted(z['rows'][idx],rr);np.testing.assert_array_equal(z['rows'][idx][at],rr)
    return z['prediction'][idx][at]
def metric(y,p):
    x=((y.astype(float)-p.astype(float))**2).mean(0);return dict(height_mse=float(x[0]),agb_cascade_mse=float(x[1]),combined_mse=float(x.mean()))
def prepare():
    if (OUT/'READY.json').exists():return
    tr,va,initial,target,summary=old.load_arrays();scaler=dict(np.load(old.EXPERT/'assets/tree_stats.npz'));extras=dict(np.load(ORIG/'run/co2_site_features.npz'))
    test_initial=np.load(old.CACHE/'test_initial.npy',mmap_mode='r');test_summary=np.load(old.LEGACY/'legacy_cache/test_summary.npy',mmap_mode='r');te=np.arange(185130)
    extra=np.load(POD/'environment_allcombined_20261111/data/test_extra.npz');txextras={'last_3y':extra['extra'][:,0],'cum_above_year1':extra['extra'][:,1],'dst':extra['dst']}
    np.savez_compressed(OUT/'rows_targets.npz',train=tr,validation=va,test=te,train_y=target[tr],validation_y=target[va])
    hard=np.load(old.LEGACY/'experts/DNN_Hard2/test.npz');hp=align(hard,te)
    hv=align(np.load(old.LEGACY/'experts/DNN_Hard2/validation.npz'),va)
    regional=np.load(REG/'test_predictions.npz')['regional'];rv=np.load(REG/'validation.npz');rr=np.argsort(rv['rows']);at=np.searchsorted(rv['rows'][rr],va);np.testing.assert_array_equal(rv['rows'][rr][at],va);rp=rv['regional'][rr][at]
    np.savez_compressed(OUT/'frozen_dnn_predictions.npz',test_hard2=hp,test_regional=regional,validation_hard2=hv,validation_regional=rp)
    ids,_=readcsv(Path('/workspace/carbonglobe/public/sample_submission.csv'));(OUT/'official_ids.json').write_text(json.dumps(ids))
    import lightgbm as lgb
    checks=[]
    for arm in ARMS:
        d=OUT/arm;d.mkdir(exist_ok=True)
        for label,rows,s,ini,extra_ in [('train',tr,summary,initial,extras),('validation',va,summary,initial,extras),('test',te,test_summary,test_initial,txextras)]:
            x,b=old.matrix(rows,s,ini,scaler,extra_,arm);assert x.shape[1]==293
            np.save(d/f'{label}_x.npy',x);np.save(d/f'{label}_base.npy',b)
        # Check the inherited SSP matrix against existing LightGBM weights and frozen predictions.
        x=np.load(d/'test_x.npy',mmap_mode='r');b=np.load(d/'test_base.npy');ix=np.arange(0,185130,503)
        h=lgb.Booster(model_file=str(ORIG/'run'/arm/'height/best.txt'));a=lgb.Booster(model_file=str(ORIG/'run'/arm/'agb/best.txt'))
        p=old.predict(h,x[ix],b[ix,0]);p=np.column_stack((p,old.predict(a,np.column_stack((x[ix],p)),b[ix,1])))
        original=np.load(ORIG/'run'/arm/'ssp_selected.npz')['prediction'];np.testing.assert_allclose(p,original[ix],atol=2e-5,rtol=3e-5)
        for kind,dnn in [('Hard2_DNN',hp)]+([('Regional2Stage',regional)] if arm=='CUM_ABOVE_YEAR1' else []):
            file=OUT/'original_csvs'/f'004_Tree_{arm}_{kind}_50_50.csv';origids,values=readcsv(file);assert origids==ids
            expected=.5*original.astype(float)+.5*dnn.astype(float);np.testing.assert_allclose(values,expected,atol=1e-12,rtol=0)
            checks.append(dict(file=file.name,sha256=sha(file),replay_max_abs=float(np.abs(values-expected).max())))
    contract=dict(rounds_per_stage=5000,early_stopping=False,arms=ARMS,features=293,agb_features=294,train_sites=48736,validation_sites=5416,train_rows=len(tr),validation_rows=len(va),pseudo_rows=0,
       source_code_sha256=sha(ORIG/'run_ablation.py'),scaler_sha256=sha(old.EXPERT/'assets/tree_stats.npz'),rows_sha256=sha(old.EXPERT/'assets/rows.npz'),
       co2_features_sha256=sha(ORIG/'run/co2_site_features.npz'),source_csv_replay=checks,
       preserved='Same non-CO2 features, original scaler, separated dst, exact CO2 single-feature definition, same original split, same frozen DNN half, 50:50 blending.',
       selection='Best validation residual RMSE; AGB validation uses true Height to match original LightGBM selection. Final inference/evaluation uses own Height cascade.',
       training='Original Train90 only. Holdout used for checkpoint selection, development validation not independent test.',
       budget='At most 18000 seconds simultaneous pair wall time; interrupted training retains GPU snapshot and is NOT marked complete.',auto_submit=False,auto_pod_stop=False)
    dump(OUT/'CONTRACT.json',contract);dump(OUT/'READY.json',dict(status='SOURCE_REPLAY_PASS',checks=checks));print('PREPARED',json.dumps(checks),flush=True)
def train(arm,stage):
    from catboost import CatBoostRegressor
    d=OUT/arm;folder=d/stage;folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():return
    j=0 if stage=='height' else 1;y=np.load(OUT/'rows_targets.npz');x=np.load(d/'train_x.npy',mmap_mode='r');vx=np.load(d/'validation_x.npy',mmap_mode='r')
    if j:x=np.column_stack((x,y['train_y'][:,0]));vx=np.column_stack((vx,y['validation_y'][:,0]))
    label=y['train_y'][:,j]-np.load(d/'train_base.npy')[:,j];vl=y['validation_y'][:,j]-np.load(d/'validation_base.npy')[:,j]
    params=dict(iterations=5000,depth=8,learning_rate=.05,loss_function='RMSE',task_type='GPU',devices='0',gpu_ram_part=.20,thread_count=2,random_seed=20261105,
      use_best_model=False,allow_writing_files=True,train_dir=str(folder/'training'),save_snapshot=True,snapshot_file='snapshot',snapshot_interval=60)
    dump(folder/'parameters.json',params);start=time.monotonic();m=CatBoostRegressor(**params);m.fit(x,label,eval_set=(vx,vl),verbose=250)
    assert m.tree_count_==5000
    m.save_model(str(folder/'last.cbm'));hist=m.get_evals_result();scores=np.square(hist['validation']['RMSE']);best=int(np.argmin(scores))+1
    with (folder/'history.jsonl').open('w') as f:
        for i,(a,b) in enumerate(zip(hist['learn']['RMSE'],scores)):f.write(json.dumps(dict(iteration=i+1,train_residual_mse=float(a*a),validation_residual_mse=float(b)))+'\n')
    m.shrink(ntree_end=best);m.save_model(str(folder/'best.cbm'))
    dump(folder/'result.json',dict(status='ROUND_5000_COMPLETE',actual_rounds=5000,best_round=best,best_validation_residual_mse=float(scores[best-1]),seconds=time.monotonic()-start,best_sha256=sha(folder/'best.cbm'),last_sha256=sha(folder/'last.cbm')))
def finish():
    from catboost import CatBoostRegressor
    ids=json.loads((OUT/'official_ids.json').read_text());rows=np.load(OUT/'rows_targets.npz');dnn=np.load(OUT/'frozen_dnn_predictions.npz');receipts=[]
    sub=OUT/'submissions';sub.mkdir(exist_ok=True)
    for arm in ARMS:
        folder=OUT/arm;models={}
        for stage in ['height','agb']:
            result=json.loads((folder/stage/'result.json').read_text());assert result['actual_rounds']==5000 and sha(folder/stage/'best.cbm')==result['best_sha256']
            model=CatBoostRegressor();model.load_model(str(folder/stage/'best.cbm'));models[stage]=model
        pred={};oracle=None
        for part in ['validation','test']:
            x=np.load(folder/f'{part}_x.npy',mmap_mode='r');b=np.load(folder/f'{part}_base.npy')
            hp=np.maximum(models['height'].predict(x,thread_count=2).astype('float32')+b[:,0],0)
            ap=np.maximum(models['agb'].predict(np.column_stack((x,hp)),thread_count=2).astype('float32')+b[:,1],0)
            pred[part]=np.column_stack((hp,ap));assert np.isfinite(pred[part]).all()
            if part=='validation':oracle=np.maximum(models['agb'].predict(np.column_stack((x,rows['validation_y'][:,0])),thread_count=2).astype('float32')+b[:,1],0)
            np.savez_compressed(folder/f'{part}_prediction.npz',rows=rows[part],prediction=pred[part])
        score=metric(rows['validation_y'],pred['validation']);score['agb_oracle_mse']=float(np.square(oracle.astype(float)-rows['validation_y'][:,1]).mean());dump(folder/'RESULTS.json',score)
        for name,key in [('Hard2_DNN','hard2')]+([('Regional2Stage','regional')] if arm=='CUM_ABOVE_YEAR1' else []):
            p=.5*pred['test'].astype(float)+.5*dnn[f'test_{key}'].astype(float);vp=.5*pred['validation'].astype(float)+.5*dnn[f'validation_{key}'].astype(float)
            file=sub/f'004_CatBoost_{arm}_{name}_50_50.csv'
            with file.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['id','height','agb']);w.writerows((i,repr(float(h)),repr(float(a))) for i,(h,a) in zip(ids,p))
            savedids,saved=readcsv(file);assert savedids==ids and len(set(ids))==185130;np.testing.assert_array_equal(saved,p);assert np.isfinite(p).all() and (p>=0).all()
            # DNN half remains exactly the frozen source, compare independent additive identity.
            np.testing.assert_allclose(saved-.5*pred['test'],.5*dnn[f'test_{key}'],atol=1e-14,rtol=1e-14)
            oldv=np.load(ORIG/'run'/arm/'validation.npz');oldp=align(oldv,rows['validation']);baseline=.5*oldp.astype(float)+.5*dnn[f'validation_{key}'].astype(float)
            np.savez_compressed(sub/(file.stem+'_validation.npz'),rows=rows['validation'],truth=rows['validation_y'],prediction=vp)
            receipts.append(dict(file=file.name,sha256=sha(file),rows=185130,duplicate_ids=0,missing_ids=0,official_order=True,finite=True,nonnegative=True,roundtrip_exact=True,
              local_baseline=metric(rows['validation_y'],baseline),local_catboost=metric(rows['validation_y'],vp),tree_arm=arm,dnn_source=key,dnn_sha256=sha(OUT/'frozen_dnn_predictions.npz'),public_score=None))
    dump(OUT/'SUBMISSION_VERIFICATION.json',receipts)
    desc=[];lines=['# CO₂ 정의별 CatBoost 교체 실험','','원본의 CO₂·dst·나머지 피처·스케일러·분할·DNN 예측·50:50 비율을 유지하고 Tree만 CatBoost로 새로 학습했다. 원본 세 CSV의 전체 재현을 먼저 확인했다.','',
      'Stage별 실제 5,000라운드 학습 후 원본과 동일한 규칙으로 Best를 선택했다. AGB 학습/Best 선택에는 실제 Height를 사용하고 최종 Validation/SSP에는 자체 CatBoost Height를 전달한다. 따라서 Oracle과 Cascade를 구분한다. 기존 Holdout으로 Best를 고른 개발 비교이며 독립 테스트가 아니다.','',
      '|파일|원본 종합 MSE|CatBoost 종합 MSE|Height|AGB Cascade|','|---|---:|---:|---:|---:|']
    for v in receipts:
        a=v['local_catboost'];lines.append(f"|{v['file']}|{v['local_baseline']['combined_mse']:.9f}|{a['combined_mse']:.9f}|{a['height_mse']:.9f}|{a['agb_cascade_mse']:.9f}|")
        co2='cumulative CO2 deviation from year-1 mean' if v['tree_arm']=='CUM_ABOVE_YEAR1' else 'mean CO2 over the last 3 years'
        dn='frozen regional two-stage DNN' if v['dnn_source']=='regional' else 'frozen Hard2 DNN'
        desc+=['## '+v['file'],'',f'50% CatBoost with {co2} + 50% {dn}. Same features, original Train90 split and frozen DNN half as the LightGBM reference. CatBoost trained for 5000 rounds per stage; Best Height feeds Best AGB. No pseudo labels or Public-score fitting.','']
    lines+=['','원본 LightGBM과 신경망 가중치/예측 파일은 변경하지 않았다. CPU CatBoost 모델 로드로 전체 185,130행을 추론했다. Public 성능은 미확인이고 자동 Kaggle 제출 및 자동 Pod 종료는 하지 않는다.']
    (OUT/'REPORT_KO.md').write_text('\n'.join(lines));(OUT/'SUBMISSION_DESCRIPTIONS.md').write_text('\n'.join(desc));dump(OUT/'COMPLETE.json',dict(status='THREE_CSVS_CREATED_AND_VERIFIED',files=receipts))
    print('COMPLETE',json.dumps(receipts),flush=True)
def run():
    prepare();jobs={};start=time.monotonic();prior=json.loads((OUT/'budget.json').read_text())['used_seconds'] if (OUT/'budget.json').exists() else 0
    for arm in ARMS:
        for stage in ['height','agb']:
            if (OUT/arm/stage/'result.json').exists():continue
            log=(OUT/f'{arm}_{stage}.log').open('a');p=subprocess.Popen([sys.executable,__file__,'train',arm,stage],stdout=log,stderr=subprocess.STDOUT);jobs[(arm,stage)]=(p,log)
    failures={}
    while jobs:
        used=prior+time.monotonic()-start;dump(OUT/'budget.json',dict(used_seconds=used,limit_seconds=18000,accounting='Four stages run concurrently; overlap counted once; no restart budget reset'))
        for key,(p,f) in list(jobs.items()):
            code=p.poll()
            if code is not None:
                f.close();del jobs[key]
                if code:failures[str(key)]=code
        dump(OUT/'STATUS.json',dict(status='TRAINING',active={str(k):p.pid for k,(p,f) in jobs.items()},failures=failures,used_seconds=used))
        if used>=18000:
            for p,f in jobs.values():p.terminate();f.close()
            dump(OUT/'STATUS.json',dict(status='TIME_BUDGET_REACHED',note='GPU snapshots retained; unfinished stages not marked complete'));return
        if jobs:time.sleep(10)
    if failures:dump(OUT/'STATUS.json',dict(status='FAILED',failures=failures));return
    finish();dump(OUT/'STATUS.json',dict(status='COMPLETE',used_seconds=prior+time.monotonic()-start))
if __name__=='__main__':
    try:
        if sys.argv[1]=='train':train(sys.argv[2],sys.argv[3])
        elif sys.argv[1]=='finish':finish()
        else:run()
    except Exception:
        dump(OUT/('FAILED_'+('_'.join(sys.argv[1:]))+'.json'),dict(error=traceback.format_exc()));raise
