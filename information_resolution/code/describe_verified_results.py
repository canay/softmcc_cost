"""Descriptive summaries of verified frozen outputs; no new success criterion."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'local_recovery_20260904'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parity = json.loads((ROOT/'local_parity_20260904.json').read_text())
    assert parity['status'] == 'PASS'
    for item in parity['verified_artifacts']:
        assert sha(ROOT.parents[1]/item['path']) == item['sha256']
    path = R/'main/processed_outputs/panel_metrics.csv'
    frame = pd.read_csv(path)
    real = frame[frame.data_id != -1]
    # All summaries weight old splits within each dataset, then datasets equally.
    base = real[(real.prevalence_role == 'source') & (real.cost == 'symmetric') & (real.threshold == .5)]
    metrics = ['width_mean','certified_pair_fraction','erroneous_pair_fraction','family_coverage']
    ds = base.groupby(['sample_n','method','data_id'])[metrics].mean()
    aggregate = ds.groupby(['sample_n','method']).mean().reset_index()
    target = ROOT/'descriptive_analysis'
    target.mkdir(exist_ok=True)
    aggregate.to_csv(target/'sample_size_summary.csv',index=False,float_format='%.17g')
    ds.loc[3200].reset_index().to_csv(target/'dataset_primary_absolute.csv',index=False,float_format='%.17g')
    # Family coverage is already simultaneous across nine thresholds/models;
    # do not count its repeated per-threshold CSV rows as extra MC replicates.
    coverage = frame.drop_duplicates(['unit_id','sample_n','method','prevalence_role','prevalence','cost']).copy()
    successes = np.rint(coverage.family_coverage.to_numpy()*200)
    assert np.max(np.abs(successes/200-coverage.family_coverage)) < 1e-12
    z = 1.959963984540054
    p = successes/200
    center = (p+z*z/400)/(1+z*z/200)
    half = z*np.sqrt(p*(1-p)/200+z*z/(4*200**2))/(1+z*z/200)
    coverage['mc_wilson_low'] = center-half
    coverage['mc_wilson_high'] = center+half
    coverage[['unit_id','sample_n','method','prevalence_role','prevalence','cost',
              'family_coverage','family_coverage_mc_se','mc_wilson_low','mc_wilson_high']].to_csv(
                  target/'family_coverage_mc_intervals.csv',index=False,float_format='%.17g')
    population = R/'main/units/synthetic/attempt_001/population.npz'
    with np.load(population) as arr:
        synthetic = {'array_keys': list(arr.files)}
        # Probability-weighted law, not uniform averaging over its support.
        for name in arr.files:
            if name.startswith('p') or name.startswith('w'):
                synthetic[name] = arr[name].tolist()
    zero = real[['unit_id','oracle_zero_profile_columns']].drop_duplicates()
    subset = real[real.method.isin(['profile_confidence','profile_plus_tails'])]
    result = {
        'status':'DESCRIPTIVE_DERIVED_FROM_VERIFIED_OUTPUTS',
        'generated_at':datetime.now(timezone.utc).isoformat(),
        'input':{'path':str(path.relative_to(ROOT)), 'sha256':sha(path)},
        'parity_sha256':sha(ROOT/'local_parity_20260904.json'),
        'script_sha256':sha(Path(__file__)),
        'primary':aggregate[aggregate.sample_n==3200].to_dict(orient='records'),
        'coverage_simultaneous_scope':'all forecast columns and nine thresholds for each fixed panel/n/q/cost; DKW event supports all q/cost jointly, but MC family diagnostic is recorded per q/cost',
        'confidence_methods_minimum_family_coverage':float(subset.family_coverage.min()),
        'confidence_methods_maximum_erroneous_pair_fraction':float(subset.erroneous_pair_fraction.max()),
        'real_zero_profile_columns_across_panels':int(zero.oracle_zero_profile_columns.sum()),
        'synthetic_population':synthetic,
        'limitations':['No CI across the continuum of sample sizes or all repetitions.',
                       'Wilson intervals describe 200 Monte Carlo replicates within a fixed empirical population, not future deployment coverage.',
                       'Nested-set width improvement is built into construction; measured magnitude and pair separability are the empirical findings.',
                       'Descriptive sample-size summaries add no post-hoc primary success criterion.'],
    }
    result['outputs']={p.name:sha(p) for p in target.iterdir() if p.suffix=='.csv'}
    (target/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(aggregate.to_string(index=False))
    print(json.dumps({k:result[k] for k in ['confidence_methods_minimum_family_coverage','confidence_methods_maximum_erroneous_pair_fraction','real_zero_profile_columns_across_panels','synthetic_population']}))


if __name__=='__main__':
    main()
