"""Verify recovered bytes and original lineage; no production recomputation."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
RECOVERED = ROOT / 'local_recovery_20260904'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def record(path):
    return {'path': path.relative_to(PROJECT).as_posix(),
            'sha256': sha(path), 'bytes': path.stat().st_size}


def check_record(item, base):
    path = (base / item['path']).resolve()
    assert path.is_relative_to(base.resolve()), item['path']
    assert sha(path) == item['sha256'], item['path']
    if 'bytes' in item:
        assert path.stat().st_size == item['bytes'], item['path']


def main():
    archive = RECOVERED / 'softmcc_information_resolution_verified_20260904.tar.gz'
    assert sha(archive) == '6bcb01d4b5919c9f818005901390ed268e4f4927f25d13e30359c172fd184e8d'
    freeze = read(ROOT / 'admission_freeze.json')
    for path, expected in freeze['files'].items():
        assert sha(PROJECT / path) == expected, path
    source = read(ROOT / 'input_manifest.json')
    for path, item in source['inputs'].items():
        assert sha(PROJECT / path) == item['sha256'], path
        assert (PROJECT / path).stat().st_size == item['bytes'], path
        checkpoint = (PROJECT / path).parent / 'checkpoint_record.json'
        assert sha(checkpoint) == item['checkpoint_sha256'], str(checkpoint)
    recovery = read(RECOVERED / 'audit/recovery_admission.json')
    assert recovery['freeze_sha256'] == sha(ROOT / 'admission_freeze.json')
    for path, expected in recovery['code'].items():
        assert sha(ROOT / path) == expected, path
        if path.startswith('audit/'):
            assert sha(RECOVERED / path) == expected, path
    terminal = read(RECOVERED / 'audit/recovery_status.json')
    assert terminal['status'] == 'COMPLETED' and terminal['exit_code'] == 0
    assert read(RECOVERED / 'pipeline_terminal.json')['exit_code'] == 143
    status = read(RECOVERED / 'main/STATUS.json')
    assert status['status'] == 'COMPLETED' and status['completed_atomic_units'] == 121
    auditor = read(RECOVERED / 'main/decision_independent_recompute.json')
    assert auditor['status'] == 'PASS' and not auditor['partial_promotion']
    for key in ['verifier', 'config', 'admission_freeze']:
        check_record(auditor[key], ROOT)
    check_record(auditor['numeric_replay'], RECOVERED)
    for item in auditor['verified_artifacts']:
        check_record(item, RECOVERED)
    raw_binding = auditor['raw_input_digest']
    raw_path = RECOVERED / raw_binding['manifest_path']
    assert sha(raw_path) == raw_binding['manifest_sha256']
    raw = read(raw_path)
    assert raw['unit_count'] == 121 and len(raw['files']) == raw_binding['files'] == 726
    for item in raw['files']:
        check_record(item, RECOVERED)
    numeric = read(RECOVERED / 'main/independent_verification.json')
    assert numeric['status'] == 'PASS' and numeric['verified_units'] == 121
    for item in numeric['verified_artifacts']:
        check_record(item, RECOVERED)
    decision_path = RECOVERED / 'main/processed_outputs/decision.json'
    assert numeric['decision_sha256'] == sha(decision_path)
    decision = read(decision_path)
    assert decision['label'] == auditor['criteria']['label']
    assert len(decision['bindings']) == 121
    for unit, binding in decision['bindings'].items():
        completed = RECOVERED / binding['path'] / 'completed.json'
        assert sha(completed) == binding['completed_sha256'], unit
        for name, expected in read(completed)['outputs'].items():
            assert sha(completed.parent / name) == expected, (unit, name)
    for name, expected in read(RECOVERED / 'main/processed_outputs/manifest.json').items():
        assert sha(decision_path.parent / name) == expected, name
    report = {
        'status': 'PASS', 'generated_at': datetime.now(timezone.utc).isoformat(),
        'scope': 'Remote archive SHA, 726 raw artifacts, all frozen inputs/code, original 720 prediction/checkpoint pairs, numeric replay and independent decision output parity.',
        'canonical_evidence_root': RECOVERED.relative_to(PROJECT).as_posix(),
        'archive': record(archive), 'raw_files_verified': len(raw['files']),
        'source_prediction_files_verified': len(source['inputs']),
        'frozen_files_verified': len(freeze['files']), 'completed_atomic_units': 121,
        'maximum_numeric_residual': max(r['maximum_absolute_residual'] for r in numeric['results']),
        'numeric_comparisons': sum(r['numeric_comparisons'] for r in numeric['results']),
        'decision': auditor['criteria'],
        'verified_artifacts': [record(RECOVERED / item['path']) for item in auditor['verified_artifacts']]
                              + [record(RECOVERED / 'main/decision_independent_recompute.json'),
                                 record(RECOVERED / 'main/independent_verification.json')],
        'raw_input_digest': {'manifest_path': raw_path.relative_to(PROJECT).as_posix(),
                             'manifest_sha256': sha(raw_path), 'cell_count': 121},
        'verifier': record(Path(__file__)),
        'original_analysis_exit_code': 143, 'recovery_exit_code': 0,
        'transport': 'Syncthing attempted; scoped scan stalled; SCP archive recovery with remote SHA retained. No service restart or configuration change.',
        'manuscript_changed': False, 'partial_promotion': False,
    }
    (ROOT / 'local_parity_20260904.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ['status','raw_files_verified','source_prediction_files_verified','maximum_numeric_residual','numeric_comparisons','decision']}))


if __name__ == '__main__':
    main()
