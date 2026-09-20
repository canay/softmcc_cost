"""Independent numeric implementation using persisted counts and score rows.

Does not import any experiment mathematical/reduction function. Checks all
replicates, thresholds, information sets, prevalences and cost weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(1048576),b''): h.update(data)
    return h.hexdigest()


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def verify_unit(attempt,cfg):
    meta=read(attempt/'metadata.json')
    p=load_arrays(attempt/'population.npz')
    counts=load_arrays(attempt/'sample_counts.npz')
    est=load_arrays(attempt/'sample_estimates.npz')
    outcomes=load_arrays(attempt/'outcomes.npz')
    error=0.
    m=len(meta['columns'])
    i,j=np.triu_indices(m,1)
    checks=0
    for ki,n in enumerate(cfg['sample_sizes']):
        num0=counts['c0'][ki].sum(axis=1)
        num1=counts['c1'][ki].sum(axis=1)
        assert np.all(num0+num1==n)
        # Separate rowwise weighted averages, not the producer's matrix path.
        aa=np.array([np.average(p['p1'],axis=0,weights=w) for w in counts['c1'][ki]])
        bb=np.array([np.average(p['p0'],axis=0,weights=w) for w in counts['c0'][ki]])
        np.testing.assert_allclose(aa,est['a'][ki],atol=2e-14,rtol=0)
        np.testing.assert_allclose(bb,est['b'][ki],atol=2e-14,rtol=0)
        e0=np.sqrt(np.log(4*cfg['family_size']/cfg['alpha'])/(2*num0[0]))
        e1=np.sqrt(np.log(4*cfg['family_size']/cfg['alpha'])/(2*num1[0]))
        per_family=np.ones((cfg['replicates'],4,4,2),dtype=bool)
        for ti,t in enumerate(cfg['thresholds']):
            # Event is strict for FN and inclusive for FP, including atoms at t.
            ff=np.column_stack([counts['c1'][ki][:,p['p1'][:,col]<t].sum(axis=1)/num1 for col in range(m)])
            pp=np.column_stack([counts['c0'][ki][:,p['p0'][:,col]>=t].sum(axis=1)/num0 for col in range(m)])
            np.testing.assert_allclose(ff,est['fnr'][ki,:,:,ti],atol=1e-14,rtol=0)
            np.testing.assert_allclose(pp,est['fpr'][ki,:,:,ti],atol=1e-14,rtol=0)
            true_fn=np.array([p['w1'][p['p1'][:,col]<t].sum() for col in range(m)])
            true_fp=np.array([p['w0'][p['p0'][:,col]>=t].sum() for col in range(m)])
            exact_a=np.average(p['p1'],axis=0,weights=p['w1'])
            exact_b=np.average(p['p0'],axis=0,weights=p['w0'])
            for mi in range(4):
                if mi==0: a0=a1=exact_a[None,:]; b0=b1=exact_b[None,:]
                elif mi==1: a0=a1=aa; b0=b1=bb
                else:
                    a0=np.clip(aa-e1,0,1); a1=np.clip(aa+e1,0,1)
                    b0=np.clip(bb-e0,0,1); b1=np.clip(bb+e0,0,1)
                ln=np.clip((t-a1)/t,0,1); un=np.clip((1-a0)/(1-t),0,1)
                lp=np.clip((b0-t)/(1-t),0,1); up=np.clip(b1/t,0,1)
                if mi==3:
                    ln=np.maximum(ln,np.clip(ff-e1,0,1)); un=np.minimum(un,np.clip(ff+e1,0,1))
                    lp=np.maximum(lp,np.clip(pp-e0,0,1)); up=np.minimum(up,np.clip(pp+e0,0,1))
                for qi,q in enumerate(meta['prevalences']):
                    for ci in range(2):
                        cn,cp=(1,1) if ci==0 else (1-t,t)
                        low=q*cn*ln+(1-q)*cp*lp; high=q*cn*un+(1-q)*cp*up
                        truth=q*cn*true_fn+(1-q)*cp*true_fp
                        per_family[:,mi,qi,ci] &= ((truth>=low-1e-12)&(truth<=high+1e-12)).all(axis=1)
                        forward=high[:,i]<low[:,j]-1e-12
                        reverse=high[:,j]<low[:,i]-1e-12
                        bad=(forward&(truth[i]>=truth[j]-1e-12))|(reverse&(truth[j]>=truth[i]-1e-12))
                        expected={'width':(high-low).mean(axis=1),'certified':(forward|reverse).mean(axis=1),'wrong':bad.mean(axis=1)}
                        for key,val in expected.items():
                            residual=float(np.max(np.abs(val-outcomes[key][ki,:,mi,qi,ci,ti])))
                            error=max(error,residual)
                            assert residual<2e-12,(meta['unit_id'],key,residual)
                            checks+=len(val)
        assert np.array_equal(per_family,outcomes['family_covered'][ki])
    return error,checks


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='main')
    args=ap.parse_args(); out=ROOT/args.output
    cfg=read(ROOT/'configs/design.json')
    decision=read(out/'processed_outputs/decision.json')
    assert len(decision['bindings'])==121
    results=[]
    for uid,binding in decision['bindings'].items():
        attempt=ROOT/binding['path']
        assert sha(attempt/'completed.json')==binding['completed_sha256']
        record=read(attempt/'completed.json')
        for name,expected in record['outputs'].items(): assert sha(attempt/name)==expected
        error,checks=verify_unit(attempt,cfg)
        results.append({'unit_id':uid,'maximum_absolute_residual':error,'numeric_comparisons':checks})
        print(f"verified {len(results)}/121 {uid}",flush=True)
    report={'status':'PASS','verified_units':121,'results':results,
            'method':'Independent equations and weighted-count recalculation; no experiment math imports.',
            'decision_sha256':sha(out/'processed_outputs/decision.json'),
            'verified_artifacts':[{'path':'main/processed_outputs/decision.json','sha256':sha(out/'processed_outputs/decision.json')}],
            'raw_input_digest':{'manifest_path':'main/processed_outputs/decision.json','manifest_sha256':sha(out/'processed_outputs/decision.json'),'cell_count':121,'binding_kind':'decision.bindings to completed.json hashes to raw output hashes'},
            'scope':'Per-unit numeric replay; decision criteria are separately recomputed by audit/verify_decision.py'}
    report_path=out/'independent_verification.json'
    # Generated verification artifact, not a manuscript/state edit.
    temp=report_path.with_suffix('.tmp')
    temp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    temp.replace(report_path)
    print(json.dumps({'status':'PASS','verified_units':121,'max_residual':max(x['maximum_absolute_residual'] for x in results)}))


if __name__=='__main__': main()
