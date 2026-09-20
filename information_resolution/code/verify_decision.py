"""Decision-level independent audit, supplemental to frozen per-cell replay.

No producer/reducer imports; no new samples, model fitting or criterion changes.
Recomputes primary outcomes from saved populations and multinomial counts.
Captures every verified byte hash in the verdict, including all raw unit files.
"""
import csv
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'main'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def atomic(p, value):
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(p)


def record(p):
    return {'path': p.relative_to(ROOT).as_posix(), 'sha256': sha(p), 'bytes': p.stat().st_size}


def primary(attempt, cfg):
    meta = read(attempt/'metadata.json')
    k = cfg['sample_sizes'].index(3200)
    with np.load(attempt/'population.npz') as pop, np.load(attempt/'sample_counts.npz') as counts:
        c0, c1 = counts['c0'][k], counts['c1'][k]
        n0, n1 = c0.sum(1), c1.sum(1)
        a = np.stack([np.average(pop['p1'], axis=0, weights=x) for x in c1])
        b = np.stack([np.average(pop['p0'], axis=0, weights=x) for x in c0])
        fn = np.stack([c1[:, pop['p1'][:, j] < .5].sum(1)/n1 for j in range(a.shape[1])], axis=1)
        fp = np.stack([c0[:, pop['p0'][:, j] >= .5].sum(1)/n0 for j in range(a.shape[1])], axis=1)
        e1 = np.sqrt(np.log(4*cfg['family_size']/cfg['alpha'])/(2*n1))[:, None]
        e0 = np.sqrt(np.log(4*cfg['family_size']/cfg['alpha'])/(2*n0))[:, None]
        lo_fn = np.maximum(0, 1-2*np.minimum(1, a+e1))
        hi_fn = np.minimum(1, 2*(1-np.maximum(0, a-e1)))
        lo_fp = np.maximum(0, 2*np.maximum(0, b-e0)-1)
        hi_fp = np.minimum(1, 2*np.minimum(1, b+e0))
        q = meta['prevalences'][0]
        low0, high0 = q*lo_fn+(1-q)*lo_fp, q*hi_fn+(1-q)*hi_fp
        low1 = q*np.maximum(lo_fn, np.clip(fn-e1, 0, 1))+(1-q)*np.maximum(lo_fp, np.clip(fp-e0, 0, 1))
        high1 = q*np.minimum(hi_fn, np.clip(fn+e1, 0, 1))+(1-q)*np.minimum(hi_fp, np.clip(fp+e0, 0, 1))
        pairs = [(i,j) for i in range(a.shape[1]) for j in range(i+1, a.shape[1])]
        def certified(lo, hi):
            return np.stack([(hi[:,i] < lo[:,j]-1e-12) | (hi[:,j] < lo[:,i]-1e-12) for i,j in pairs], axis=1).mean()
        return np.array([(high0-low0).mean()-(high1-low1).mean(), certified(low1,high1)-certified(low0,high0)])


def main():
    status = read(OUT/'STATUS.json')
    assert status['status']=='COMPLETED' and status['completed_atomic_units']==121
    cfg = read(ROOT/'configs/design.json')
    decision_path = OUT/'processed_outputs/decision.json'
    decision = read(decision_path)
    cellcheck = read(OUT/'independent_verification.json')
    assert cellcheck['status']=='PASS' and cellcheck['verified_units']==121
    assert cellcheck['decision_sha256']==sha(decision_path)
    freeze = read(ROOT/'admission_freeze.json')
    assert sha(ROOT/'admission_freeze.json')==decision['freeze_sha256']
    # The frozen manifest's own checker has already guarded production; bind it.
    raw, grouped, panel_values = [], {}, {}
    for uid, binding in decision['bindings'].items():
        attempt = ROOT/binding['path']
        assert sha(attempt/'completed.json')==binding['completed_sha256']
        completion = read(attempt/'completed.json')
        raw.append(record(attempt/'completed.json'))
        for name, expected in completion['outputs'].items():
            assert sha(attempt/name)==expected
            raw.append(record(attempt/name))
        if uid=='synthetic': continue
        meta = read(attempt/'metadata.json')
        val = primary(attempt,cfg)
        grouped.setdefault(meta['data_id'],[]).append(val)
        panel_values[uid] = val.tolist()
        print('primary verified '+uid, flush=True)
    assert len(grouped)==12 and all(len(x)==10 for x in grouped.values())
    ids = sorted(grouped)
    values = np.stack([np.mean(grouped[x],axis=0) for x in ids])
    with (OUT/'processed_outputs/dataset_primary.csv').open(newline='',encoding='utf-8') as f:
        saved = {int(r['data_id']): np.array([float(r['width_gain']),float(r['certified_pair_gain'])]) for r in csv.DictReader(f)}
    np.testing.assert_allclose(values,np.stack([saved[i] for i in ids]),atol=2e-12,rtol=0)
    rng = np.random.default_rng(cfg['analysis_seed'])
    # Scalar iteration preserves the declared draw order, avoiding reducer indexing code.
    boot = np.stack([values[rng.integers(0,12,size=12)].mean(0) for _ in range(cfg['bootstrap_replicates'])])
    ci = np.quantile(boot,[.025,.975],axis=0)
    np.testing.assert_allclose(ci[:,0],decision['C1']['bootstrap_95'],atol=2e-12,rtol=0)
    np.testing.assert_allclose(ci[:,1],decision['C2']['bootstrap_95'],atol=2e-12,rtol=0)
    np.testing.assert_allclose(values.mean(0),[decision['C1']['width_gain_mean'],decision['C2']['certified_pair_gain_mean']],atol=2e-12,rtol=0)
    count = int((values[:,0]>=cfg['criteria']['width_gain_minimum']).sum())
    c1 = count>=cfg['criteria']['width_gain_dataset_count_minimum'] and ci[0,0]>0
    c2 = values[:,1].mean()>=cfg['criteria']['certified_pair_gain_minimum'] and ci[0,1]>0
    label = 'empirical_resolution_supported' if c1 and c2 else ('diagnostic_only' if c1 else 'protocol_only')
    assert label==decision['label'] and bool(c1)==decision['C1']['pass'] and bool(c2)==decision['C2']['pass']
    assert count==decision['C1']['dataset_count_at_least_005']
    manifest_path = OUT/'raw_verification_manifest.json'
    atomic(manifest_path,{'files':sorted(raw,key=lambda r:r['path']), 'unit_count':121})
    verified = [record(OUT/'processed_outputs'/n) for n in ['decision.json','dataset_primary.csv','panel_metrics.csv','manifest.json']]
    report = {'status':'PASS','generated_at':datetime.now(timezone.utc).isoformat(),
              'scope':'All-unit frozen independent numeric replay plus independent primary and C1/C2 recomputation; not independent scientist review or novel-theorem validation.',
              'verified_artifacts':verified,
              'raw_input_digest':{'manifest_path':manifest_path.relative_to(ROOT).as_posix(),'manifest_sha256':sha(manifest_path),'cell_count':121,'real_forecast_columns':2134,'files':len(raw)},
              'verifier':record(Path(__file__)), 'config':record(ROOT/'configs/design.json'),
              'admission_freeze':record(ROOT/'admission_freeze.json'),
              'numeric_replay':record(OUT/'independent_verification.json'),
              'environment':{'os':platform.platform(),'python':platform.python_version(),'numpy':np.__version__},
              'criteria':{'C1':bool(c1),'C2':bool(c2),'label':label},
              'primary_panel_gains':panel_values, 'dataset_ids':ids,
              'dataset_gain_median':np.median(values,axis=0).tolist(),
              'dataset_gain_IQR':np.quantile(values,[.25,.75],axis=0).tolist(),
              'bootstrap_95':ci.tolist(), 'partial_promotion':False}
    # Assert input bytes still match immediately before the final verdict.
    for item in raw+verified:
        assert sha(ROOT/item['path'])==item['sha256']
    atomic(OUT/'decision_independent_recompute.json', report)
    print(json.dumps({'status':'PASS','label':label,'raw_files':len(raw)}))


if __name__=='__main__': main()
