"""Reduce saved, validated unit outcomes; never generates samples or trains."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from run_information_resolution import ROOT, read_json, panels, valid_attempt, verify_freeze, atomic_json, digest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='main')
    args=parser.parse_args()
    out=ROOT/args.output
    cfg=read_json(ROOT/'configs/design.json')
    frozen=verify_freeze()
    status=read_json(out/'STATUS.json')
    assert status['status']=='COMPLETED' and status['exit_code']==0 and not status['smoke']
    assert status['completed_atomic_units']==121
    rows, bindings, model_count=[],{},0
    for panel in panels(cfg):
        attempt=valid_attempt(out,panel,frozen)
        assert attempt is not None,panel
        meta=read_json(attempt/'metadata.json')
        if panel!='synthetic': model_count+=len(meta['columns'])
        bindings[panel]={'path':attempt.relative_to(ROOT).as_posix(), 'completed_sha256':digest(attempt/'completed.json')}
        with np.load(attempt/'outcomes.npz',allow_pickle=False) as stored_arrays:
            arrays = {name: stored_arrays[name] for name in stored_arrays.files}
            for k,n in enumerate(cfg['sample_sizes']):
                for method_index,method in enumerate(meta['methods']):
                    for qi,q in enumerate(meta['prevalences']):
                        for ci,cost in enumerate(['symmetric','threshold_aligned']):
                            covered=arrays['family_covered'][k,:,method_index,qi,ci]
                            coverage=float(covered.mean())
                            coverage_mc_se=float(np.sqrt(coverage*(1-coverage)/cfg['replicates']))
                            for ti,t in enumerate(cfg['thresholds']):
                                width=arrays['width'][k,:,method_index,qi,ci,ti]
                                cert=arrays['certified'][k,:,method_index,qi,ci,ti]
                                wrong=arrays['wrong'][k,:,method_index,qi,ci,ti]
                                rows.append({'unit_id':panel,'data_id':meta['data_id'],'old_split_seed':meta['seed'],
                                    'sample_n':n,'method':method,'prevalence_role':'source' if qi==0 else 'virtual',
                                    'prevalence':q,'cost':cost,'threshold':t,'valid_forecasts':len(meta['columns']),
                                    'width_mean':float(width.mean()),'width_mc_se':float(width.std(ddof=1)/np.sqrt(len(width))),
                                    'certified_pair_fraction':float(cert.mean()),'erroneous_pair_fraction':float(wrong.mean()),
                                    'family_coverage':coverage,'family_coverage_mc_se':coverage_mc_se,
                                    'oracle_zero_profile_columns':len(meta['zero_profile_columns'])})
    assert model_count==2134,model_count
    frame=pd.DataFrame(rows)
    target=out/'processed_outputs'
    target.mkdir(exist_ok=True)
    frame.to_csv(target/'panel_metrics.csv',index=False,float_format='%.17g',lineterminator='\n')
    primary=frame[(frame.data_id!=-1)&(frame.sample_n==3200)&(frame.prevalence_role=='source')&
                  (frame.cost=='symmetric')&(frame.threshold==.5)]
    paired=primary.pivot(index=['data_id','old_split_seed'],columns='method',values=['width_mean','certified_pair_fraction'])
    gains=pd.DataFrame({
        'width_gain':paired[('width_mean','profile_confidence')]-paired[('width_mean','profile_plus_tails')],
        'certified_pair_gain':paired[('certified_pair_fraction','profile_plus_tails')]-paired[('certified_pair_fraction','profile_confidence')]})
    assert len(gains)==120
    dataset=gains.groupby('data_id').mean()
    assert len(dataset)==12
    dataset.to_csv(target/'dataset_primary.csv',float_format='%.17g',lineterminator='\n')
    rng=np.random.default_rng(cfg['analysis_seed'])
    indices=rng.integers(0,12,size=(cfg['bootstrap_replicates'],12))
    values=dataset.to_numpy()
    boot=values[indices].mean(axis=1)
    intervals=np.quantile(boot,[.025,.975],axis=0)
    count=int((dataset.width_gain>=cfg['criteria']['width_gain_minimum']).sum())
    c1=count>=cfg['criteria']['width_gain_dataset_count_minimum'] and intervals[0,0]>0
    certmean=float(dataset.certified_pair_gain.mean())
    c2=certmean>=cfg['criteria']['certified_pair_gain_minimum'] and intervals[0,1]>0
    label='empirical_resolution_supported' if c1 and c2 else ('diagnostic_only' if c1 else 'protocol_only')
    decision={'status':'computed_pending_independent_verification','label':label,
        'freeze_sha256':frozen,'primary_scope':'source prevalence; symmetric t=0.5; n=3200; 12 dataset means',
        'C1':{'width_gain_mean':float(dataset.width_gain.mean()),'width_gain_median':float(dataset.width_gain.median()),
              'dataset_count_at_least_005':count,'required_count':8,'bootstrap_95':intervals[:,0].tolist(),'pass':bool(c1)},
        'C2':{'certified_pair_gain_mean':certmean,'minimum':.10,'bootstrap_95':intervals[:,1].tolist(),'pass':bool(c2)},
        'bootstrap_seed':cfg['analysis_seed'],'bootstrap_replicates':cfg['bootstrap_replicates'],
        'model_count':model_count,'real_panels':120,'synthetic_panels':1,'bindings':bindings,
        'limitations':['Conditional empirical-population simulation, not independent deployment validation.',
                       'The information-richer comparator is not an equal-information algorithm baseline.',
                       'Positive nested-set gains are descriptive, not proof of novel inequalities or IS acceptability.',
                       'Two means include extra information at an exactly zero profile.']}
    atomic_json(target/'decision.json',decision)
    atomic_json(target/'manifest.json',{p.name:digest(p) for p in sorted(target.iterdir()) if p.is_file() and p.name!='manifest.json'})
    print(json.dumps({k:decision[k] for k in ['status','label','C1','C2','model_count']}))


if __name__=='__main__': main()
