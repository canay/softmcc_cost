import json
from collections import defaultdict
import numpy as np
import psutil
from run_information_resolution import ROOT, read_json, verify_freeze, smoke_panels, valid_attempt, atomic_json

cfg=read_json(ROOT/'configs/design.json')
freeze=verify_freeze()
stopped=read_json(ROOT/'smoke_controlled_stop.json')
assert stopped['status']=='CONTROLLED_STOP' and stopped['exit_code']==75
assert stopped['completed_atomic_units']==2
resumed=read_json(ROOT/'smoke_interrupted/STATUS.json')
assert resumed['status']=='COMPLETED' and resumed['exit_code']==0
assert len(resumed['skipped_validated'])==2 and resumed['completed_atomic_units']==3
reference=read_json(ROOT/'smoke_reference/STATUS.json')
assert reference['status']=='COMPLETED' and reference['completed_atomic_units']==3
units=smoke_panels(cfg)
assert (ROOT/'smoke_interrupted/units'/units[2]/'attempt_001/attempt_status.json').exists()
assert not (ROOT/'smoke_interrupted/units'/units[2]/'attempt_001/completed.json').exists()
assert (ROOT/'smoke_interrupted/units'/units[2]/'attempt_002/completed.json').exists()
for uid in units:
    a=valid_attempt(ROOT/'smoke_interrupted',uid,freeze)
    b=valid_attempt(ROOT/'smoke_reference',uid,freeze)
    assert a and b
    for name in ['population.npz','sample_counts.npz','sample_estimates.npz','outcomes.npz']:
        with np.load(a/name,allow_pickle=False) as x,np.load(b/name,allow_pickle=False) as y:
            assert x.files==y.files
            for key in x.files: np.testing.assert_array_equal(x[key],y[key])
    # Both forests of worker processes must have exited.
heartbeats=[json.loads(s) for s in (ROOT/'smoke_interrupted/heartbeat.jsonl').read_text().splitlines()]
groups=defaultdict(list)
for h in heartbeats: groups[(h['unit_id'],h['attempt_id'],h['pid'])].append(h)
advanced=[]
for key,values in groups.items():
    assert not psutil.pid_exists(key[2]),key
    good=any(y['timestamp']>x['timestamp'] and y['unit_elapsed_seconds']>x['unit_elapsed_seconds']
             and y['process_tree_cpu_seconds']>x['process_tree_cpu_seconds']
             for x,y in zip(values,values[1:]))
    assert good,key
    advanced.append({'unit':key[0],'attempt':key[1],'samples':len(values),'cpu_advanced':True})
atomic_json(ROOT/'smoke_verification.json',{'status':'PASS','units':units,'interruption_exit':75,
    'validated_reuse':2,'new_attempt_for_interrupted_unit':True,'numeric_replay':'byte-identical arrays',
    'heartbeat_advancement':advanced,'freeze_sha256':freeze,'no_surviving_worker_pids':True})
print('SMOKE PASS: controlled stop, two skips, new attempt, exact numeric replay, in-flight CPU heartbeat.')
