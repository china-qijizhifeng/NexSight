"""Post-inference-only temporal-hit and paired video-cluster analysis."""
import argparse
import json
from pathlib import Path
import statistics

from .matched_observation_protocol import temporal_hits,paired_cluster_bootstrap,frozen_cohort_records
from .eval_direct_uniform_frames import iter_jsonl,atomic_write_json,sha256_file
from .eval_matched_observation import CORE_SHA
from nexsight.answer_grading import effective_answer_spec,judge_answer_spec_prediction
import nexsight.answer_grading as canonical_grading


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--metric-spec',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--grading-correction',type=Path)
    args=parser.parse_args()
    metric=json.loads(args.metric_spec.read_text());assert metric['frozen']
    manifest=json.loads((args.predictions.parent/'manifest.json').read_text())
    assert manifest['complete'] and not manifest['mock_backend']
    assert manifest['mode'] in ('full','subset') or manifest['mode']=='live-smoke' and args.grading_correction
    assert sha256_file(args.data)==manifest['data_sha256']==CORE_SHA
    assert sha256_file(args.metric_spec)==manifest['metric_spec_sha256'],'Post-outcome metric changes are forbidden'
    scoring=dict(manifest['scoring_policy'])
    assert scoring['frozen'] and scoring['primary']=='core270_answer_spec_deterministic'
    grader_source=canonical_grading.canonical_grader_source_path() if hasattr(canonical_grading,'canonical_grader_source_path') else Path(canonical_grading.__file__)
    prior_grader_sha=scoring['grader_sha256'];correction=None
    if args.grading_correction:
        correction=json.loads(args.grading_correction.read_text())
        assert correction['user_authorized'] is True and correction['kind']=='scorer_implementation_unification'
        assert correction['prior_grader_sha256']==prior_grader_sha
        assert correction['canonical_grader_sha256']==sha256_file(grader_source)
        assert correction['predictions_sha256']==sha256_file(args.predictions)
        assert correction['metric_spec_sha256']==sha256_file(args.metric_spec)
        assert correction['original_manifest_sha256']==sha256_file(args.predictions.parent/'manifest.json')
        assert Path(correction['output_directory']).resolve()==args.out.resolve() and not args.out.exists()
        scoring['grader_sha256']=correction['canonical_grader_sha256']
    assert sha256_file(grader_source)==scoring['grader_sha256'],'Canonical grader changed without explicit correction receipt'
    records=list(iter_jsonl(args.data));assert len(records)==270
    if manifest['mode']=='subset':
        records=frozen_cohort_records(records,manifest['cohort'])
        assert metric['denominator']==manifest['denominator']==len(records)==50
    predictions=list(iter_jsonl(args.predictions));assert not any(r.get('mock') for r in predictions)
    if manifest['mode']=='live-smoke':
        ids={str(r['question_id']) for r in predictions}
        assert len(ids)==3 and len(predictions)==15 and correction['sample_size']==3
        records=[r for r in records if str(r['question_id']) in ids]
    if correction:assert correction['sample_size']==len(records)
    by_id={str(r['question_id']):r for r in records};variants=['fixed','random_seed0','random_seed1','random_seed2','agentic']
    systems={key:{} for key in variants}
    scored_cases=[]
    for row in predictions:
        variant='random_seed'+str(row['seed']) if row['policy']=='random' else row['policy']
        assert variant in systems and str(row['question_id']) in by_id
        qid=str(row['question_id']);assert qid not in systems[variant],'Never select best retry'
        if row.get('answer_valid'):
            assert row.get('budget_audit',{}).get('protocol_complete'),'Cannot score a valid answer under a violated protocol'
        # GT is accessed only here, after inference, using the unchanged Core270
        # grader and the separately frozen answer-time tolerance (not Rhit).
        record=by_id[qid]
        judgment=judge_answer_spec_prediction(
            answer_spec=effective_answer_spec(record),question=record['question'],question_type=record['type'],
            ground_truth=str(record['answer']),prediction=row.get('pred_answer'),
            time_tolerance_sec=scoring['post_time_tolerance_sec']) if row.get('answer_valid') else {'correct':False,'reason':'invalid_or_failed_inference'}
        row['correct']=bool(row.get('answer_valid') and judgment['correct'])
        scored_cases.append(dict(question_id=qid,variant=variant,type=record['type'],question=record['question'],
            ground_truth=record['answer'],answer_spec=effective_answer_spec(record),prediction=row.get('pred_answer'),
            valid=bool(row.get('answer_valid')),correct=row['correct'],judgment=judgment,inference_error=row.get('inference_error')))
        audit=row.get('budget_audit',{});accepted=audit.get('accepted_source_frame_slots',0)
        seen=[];count=0
        for observation in audit.get('observations',[]):
            if count+len(observation['frames'])>accepted:break
            seen.extend(frame['timestamp_sec'] for frame in observation['frames']);count+=len(observation['frames'])
        hits=temporal_hits(seen,by_id[qid]['evidence'],metric['point_tolerance_seconds'])
        observations=audit.get('observations') or []
        overview=[f['timestamp_sec'] for f in observations[0].get('frames',[])] if accepted>=32 and observations else []
        initial=temporal_hits(overview,by_id[qid]['evidence'],metric['point_tolerance_seconds'])['rhit']
        systems[variant][qid]=dict(correct=bool(row.get('answer_valid') and row.get('correct')),rhit=hits['rhit'],
            any_hit=hits['any_hit'],all_hit=hits['all_hit'],overview_rhit=initial,incremental_rhit=hits['rhit']-initial)
    for variant in variants:
        for qid,record in by_id.items():
            if qid not in systems[variant]:systems[variant][qid]=dict(correct=False,rhit=0,any_hit=False,all_hit=False,overview_rhit=0,incremental_rhit=0)
    def aggregate(items):
        return {key:statistics.mean(r[key] for r in items) for key in ['correct','rhit','any_hit','all_hit','overview_rhit','incremental_rhit']}
    overall={v:aggregate(list(system.values())) for v,system in systems.items()}
    random_means={qid:{key:statistics.mean(systems[v][qid][key] for v in variants[1:4]) for key in overall['fixed']} for qid in by_id}
    overall['random_seed_mean']={key:dict(mean=statistics.mean(overall[v][key] for v in variants[1:4]),
        std=statistics.stdev(overall[v][key] for v in variants[1:4])) for key in overall['fixed']}
    comparisons={}
    for baseline,system in [('fixed',systems['fixed']),('random_seed_mean',random_means)]:
        for key in ['correct','rhit']:
            differences={qid:float(systems['agentic'][qid][key])-float(system[qid][key]) for qid in by_id}
            bootstrap=metric['bootstrap']
            comparisons['agentic_minus_'+baseline+'_'+key]=paired_cluster_bootstrap(records,differences,
                replicates=bootstrap['replicates'],seed=bootstrap['seed'])
    capability={kind:{v:aggregate([system[qid] for qid,rec in by_id.items() if rec['type']==kind]) for v,system in systems.items()}
        for kind in sorted({r['type'] for r in records})}
    args.out.mkdir(parents=True,exist_ok=True)
    atomic_write_json(args.out/'overall.json',overall);atomic_write_json(args.out/'capability.json',capability)
    atomic_write_json(args.out/'bootstrap.json',comparisons);atomic_write_json(args.out/'evidence_hit.json',systems)
    atomic_write_json(args.out/'scored_cases.json',scored_cases)
    atomic_write_json(args.out/'provenance.json',dict(metric_sha256=sha256_file(args.metric_spec),data_sha256=sha256_file(args.data),
        predictions_sha256=sha256_file(args.predictions),denominator=len(records),scope=manifest['mode'],cohort_sha256=manifest.get('cohort_sha256'),random_seed_count=3,
        canonical_grader_source=str(grader_source),canonical_grader_sha256=sha256_file(grader_source),
        grader_bridge_sha256=sha256_file(Path(canonical_grading.__file__)),prior_grader_sha256=prior_grader_sha,
        scoring_correction_sha256=sha256_file(args.grading_correction) if args.grading_correction else None,
        primary_comparison=metric['primary_comparison'],caveat='CI crossing zero is not evidence of equivalence; Rhit is temporal evidence hit only'))


if __name__=='__main__':main()
