"""Mechanical research-record checks, not a novelty or peer-review verdict."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    certificate=read(PROJECT/'q1-audit/20260901_novelty_positioning_full_revision/round_d_final_review_v5_carried.json')
    files=certificate['source']['canonical_source_files']
    assert len(files)==13
    for item in files:
        assert sha(PROJECT/item['path'])==item['sha256'].lower(), item['path']
    approval=read(PROJECT/'q1-audit/20260901_novelty_positioning_full_revision/round_e_author_approval_20260901.json')
    assert sha(PROJECT/approval['canonical_pdf'])==approval['canonical_pdf_sha256'].lower()
    acquired=read(PROJECT/'literature/FULLTEXT_ACQUISITIONS_20260904.json')
    assert len(acquired['files'])==9
    for item in acquired['files']:
        assert sha(PROJECT/'literature'/item['pdf'])==item['pdf_sha256']
        assert sha(PROJECT/'literature'/item['txt'])==item['txt_sha256']
        preflight=read(PROJECT/'literature'/item['preflight'])
        assert preflight['verdict']=='PASS'
        assert preflight['sha256'].lower()==item['pdf_sha256']
        assert preflight['declared_page_count']==preflight['reader_page_count']==preflight['enumerated_page_count']
    passport=read(PROJECT/'literature/MATERIAL_PASSPORT_20260904.json')
    assert len(passport['claim_intent_manifests'])==1
    keys=set(passport['corpus_keys'])
    assert len(keys)==18
    synthesis=(PROJECT/'MD/01_literature/positioning_synthesis_20260904.md').read_text(encoding='utf-8')
    refs=set(re.findall(r'<!--\s*ref:([a-z0-9]+)\s*-->',synthesis))
    assert refs==keys, (refs-keys,keys-refs)
    matrix=(PROJECT/'MD/01_literature/positioning_matrix_20260904.md').read_text(encoding='utf-8')
    assert set(re.findall(r'^\| ([a-z0-9]+) —',matrix,re.M))==keys
    for claim in passport['claim_intent_manifests'][0]['claims']:
        assert set(claim['planned_refs'])<=keys
    tensions=read(PROJECT/'literature/CROSS_PAPER_TENSIONS_20260904.json')
    assert len(tensions['cross_paper_tensions'])==6
    for item in tensions['cross_paper_tensions']:
        assert {item['paper_a'],item['paper_b']}<=keys
        assert item['scholar_confirmation']=='pending'
        assert (item['resolution_status']=='resolved_in_synthesis')==('resolution_pointer' in item)
        if item['pair_assessment'] in ['no_material_conflict','insufficient_overlap']:
            assert item['resolution_status']=='not_applicable'
    parity=read(ROOT/'local_parity_20260904.json')
    assert parity['status']=='PASS'
    assert read(ROOT/'binding_layout_verification_20260904.json')['status']=='PASS_CANONICAL_PAYLOAD_BOUND'
    decision=read(ROOT/'local_recovery_20260904/main/processed_outputs/decision.json')
    text=(PROJECT/'MD/04_analysis/information_resolution_results_20260904.md').read_text(encoding='utf-8')
    for number in [decision['C1']['width_gain_mean'],*decision['C1']['bootstrap_95'],
                   decision['C2']['certified_pair_gain_mean'],*decision['C2']['bootstrap_95']]:
        assert f'{number:.6f}' in text
    summary=read(ROOT/'descriptive_analysis/summary.json')
    for name,expected in summary['outputs'].items():
        assert sha(ROOT/'descriptive_analysis'/name)==expected
    paths=['MD/01_literature/positioning_matrix_20260904.md',
           'MD/01_literature/positioning_synthesis_20260904.md',
           'MD/04_analysis/information_resolution_results_20260904.md',
           'literature/MATERIAL_PASSPORT_20260904.json',
           'literature/CROSS_PAPER_TENSIONS_20260904.json',
           'literature/FULLTEXT_ACQUISITIONS_20260904.json']
    result={'status':'PASS_RESEARCH_RECORD_MECHANICAL_CHECKS',
            'at':datetime.now(timezone.utc).isoformat(),
            'canonical_source_files_unchanged':13,'canonical_pdf_unchanged':True,
            'new_pdfs_preflight_and_hash_verified':9,'positioning_corpus':18,
            'tension_pairs':6,'scholar_confirmation':'pending',
            'primary_numbers_match_verified_decision':True,
            'verified_artifacts':[{'path':p,'sha256':sha(PROJECT/p)} for p in paths],
            'script_sha256':sha(Path(__file__)),
            'scope':'File/hash, source immutability, citation-key coverage and result transcription checks only. Not external review, full semantic validation, retraction clearance, novel-theorem validation, or submission readiness.'}
    (ROOT/'research_record_verification_20260904.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','canonical_source_files_unchanged','canonical_pdf_unchanged','new_pdfs_preflight_and_hash_verified','positioning_corpus']}))


if __name__=='__main__':
    main()
