"""Controlled observation profile inside the existing NexSight Harness package."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
import hashlib
import json
import os
import shutil
from pathlib import Path
import threading

from .matched_observation_protocol import ProtocolConfig,SYSTEM_PROMPT,project_runtime,run_episode,fixed_centers,random_centers,center_bounds,frozen_cohort_records,remaining_full_cases
from .matched_observation_adapter import StrictWindowAdapter,FixedRetryTransport,media_metadata,canonical_hash
from .eval_direct_uniform_frames import iter_jsonl,append_jsonl,atomic_write_json,sha256_file,resolve_video_path

CORE_SHA='cf33725b77cc0360217b280192d87f246ed6fb259e8e759cb054918013c0c407'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['audit','mock-smoke','live-smoke','subset','full'],required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--videos-root',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--limit',type=int,default=3)
    parser.add_argument('--approval-file',type=Path)
    parser.add_argument('--metric-spec',type=Path)
    parser.add_argument('--cohort',type=Path)
    parser.add_argument('--resume-from',type=Path)
    args=parser.parse_args()
    records=list(iter_jsonl(args.data));assert sha256_file(args.data)==CORE_SHA
    assert len(records)==len({str(r['question_id']) for r in records})==270
    # Core270 stores basenames; reuse the existing Direct resolver. This changes
    # media routing only, not annotation bytes or model-visible input fields.
    records=[dict(record,video=str(resolve_video_path(args.videos_root.resolve(),str(record['video'])))) for record in records]
    cfg=json.loads(args.config.read_text());protocol=ProtocolConfig(**cfg['protocol'])
    existing=[];resume_manifest=None
    assert set(cfg['model_input_whitelist'])=={'question','non_answer_video_metadata','observations','executed_action_history'}
    args.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lockfile=(args.out/'run.lock').open('a');fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (args.out/'manifest.json').exists(),'Existing run preserved; do not reroll trajectories'
    if args.mode in ('live-smoke','subset','full'):
        assert protocol.frozen and args.metric_spec and args.approval_file,'Live inference requires frozen protocol, metric and explicit approval'
        metric=json.loads(args.metric_spec.read_text());approval=json.loads(args.approval_file.read_text())
        assert metric['frozen'] and cfg['checkpoint_identity'].get('frozen') and cfg['scoring_policy'].get('frozen')
        identity=cfg['checkpoint_identity']
        # The frozen protocol permits a verified unique checkpoint/run ID while
        # the full weight hash is pending publication; an alias alone is invalid.
        if identity.get('kind')=='external_api':
            assert identity.get('api_model_id')==protocol.model and identity.get('provider_endpoint')==cfg['base_url']
            assert identity.get('returned_model_id'),'Missing verified API model identity'
        else:
            assert identity.get('checkpoint_path') and (identity.get('deployment_job_id') or identity.get('unique_checkpoint_id')),'Unspecified checkpoint identity'
        assert identity.get('verified_service_binding') is True,'Unverified alias-to-checkpoint binding'
        authorization='user_approved_subset_run' if args.mode=='subset' else 'user_approved_full_run' if args.mode=='full' else 'user_approved_dry_run'
        assert approval.get(authorization) is True
        assert approval['config_sha256']==sha256_file(args.config) and approval['metric_spec_sha256']==sha256_file(args.metric_spec)
        assert approval['data_sha256']==CORE_SHA
        if args.mode=='subset':
            assert args.cohort and sha256_file(args.cohort)==approval['cohort_sha256']
            cohort=json.loads(args.cohort.read_text());assert cohort['data_sha256']==CORE_SHA
            assert metric['denominator']==approval['sample_size']==50
        if args.resume_from:
            assert args.mode=='full' and approval['resume_predictions_sha256']==sha256_file(args.resume_from/'preds.jsonl')
            assert approval['resume_manifest_sha256']==sha256_file(args.resume_from/'manifest.json')
            resume_manifest=json.loads((args.resume_from/'manifest.json').read_text())
            assert resume_manifest['complete'] and not resume_manifest['mock_backend']
            assert resume_manifest['data_sha256']==CORE_SHA and resume_manifest['model']==protocol.model
            assert resume_manifest['protocol']==asdict(protocol) and resume_manifest['system_prompt']==SYSTEM_PROMPT
            existing=list(iter_jsonl(args.resume_from/'preds.jsonl'))
            assert len(existing)==approval['resume_trajectories']==250
            assert len({str(r['question_id']) for r in existing})==50
            remaining_full_cases(records,existing)
    manifest=dict(mode=args.mode,mock_backend=args.mode=='mock-smoke',data_sha256=CORE_SHA,
        videos_root=str(args.videos_root.resolve()),
        config_sha256=sha256_file(args.config),protocol=asdict(protocol),model=protocol.model,
        checkpoint_identity=cfg['checkpoint_identity'],scoring_policy=cfg['scoring_policy'],
        system_prompt=SYSTEM_PROMPT,system_prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        implementation_sha256={p.name:sha256_file(p) for p in Path(__file__).parent.glob('*matched_observation*.py')},
        visual_tools=['initial_overview','watch_window'],expert_tools=False,filesystem_tools=False,
        annotation_fields_accessible_to_model=False,overlap_allowed=True,
        rejection_sampling=False,technical_retry_attempts=protocol.transport_attempts,
        metric_spec_sha256=sha256_file(args.metric_spec) if args.metric_spec else None,
        approval_sha256=sha256_file(args.approval_file) if args.approval_file else None,
        complete=False,policy_variants=['fixed','random_seed0','random_seed1','random_seed2','agentic'])
    if args.mode=='subset':manifest.update(cohort_sha256=sha256_file(args.cohort),cohort=cohort,denominator=50)
    if args.mode=='full':manifest.update(denominator=270,full_run_authorized=True)
    if args.resume_from:manifest.update(resume_from=str(args.resume_from),resumed_trajectories=len(existing),
        resume_predictions_sha256=sha256_file(args.resume_from/'preds.jsonl'),
        resume_manifest_sha256=sha256_file(args.resume_from/'manifest.json'),
        resume_implementation_sha256=resume_manifest['implementation_sha256'])
    atomic_write_json(args.out/'manifest.json',manifest)
    cache=args.out/'frame_cache'
    lock=threading.Lock()
    if existing:
        for row in existing:
            folder=f'{row["question_id"]}_{row["policy"]}_{row["seed"]}'
            shutil.copytree(args.resume_from/'episodes'/folder,args.out/'episodes'/folder)
            append_jsonl(args.out/'preds.jsonl',row,lock)
        print('RESUMED_EXISTING_TRAJECTORIES',len(existing),flush=True)
    if args.mode=='audit':
        videos={str(r['video_id']):r['video'] for r in records}
        def audit(item):
            vid,path=item
            result=dict(video_id=vid,path=path,success=False,coverage='finite predefined probes, not exhaustive continuous-center proof')
            try:
                metadata=media_metadata(path);result['metadata']=metadata
                adapter=StrictWindowAdapter(path,cache,protocol,metadata)
                overview=adapter(None,32)
                low,high=center_bounds(metadata['duration_sec'],protocol.window_seconds)
                centers=sorted(set([low,(low+high)/2,high]+fixed_centers(metadata['duration_sec'],protocol.window_seconds)+
                    [random_centers(metadata['duration_sec'],protocol.window_seconds,vid,0)[0]]))
                windows=[]
                for center in centers:
                    frames=adapter(center,16)
                    windows.append(dict(center_time=center,frames=16,unique=len({f.identity for f in frames}),
                        actual_timestamps=[f.timestamp_sec for f in frames],source_pts=[f.source_pts for f in frames]))
                result.update(success=True,overview_count=len(overview),overview_unique=len({f.identity for f in overview}),
                    overview_actual_timestamps=[f.timestamp_sec for f in overview],tested_windows=windows)
            except Exception as exc:
                result.update(error_type=type(exc).__name__,error=str(exc)[:400])
            append_jsonl(args.out/'video_audit.jsonl',result,lock)
            print('VIDEO_AUDITED',vid,result['success'],flush=True)
            return result
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            results=list(pool.map(audit,sorted(videos.items())))
        summary=dict(total_videos=len(videos),audited=len(results),passed=sum(r['success'] for r in results),
            failed_ids=[r['video_id'] for r in results if not r['success']],model_calls=0,
            exhaustive_center_validation=False,runtime_exact_frame_validation=True)
    else:
        if args.mode=='subset':chosen=frozen_cohort_records(records,cohort)
        elif args.mode=='full':chosen=records
        else:
            # Fixed non-score-based selection: first question of each capability,
            # prioritizing boundary/count/state; no valid-only selection.
            chosen=[]
            order=['temporal_boundary','cross_window_count','state_attribute_change','identity_tracking','event_order','unlocalized_fact_retrieval']
            for kind in order:
                rec=next(r for r in records if r['type']==kind)
                if rec['video_id'] not in {r['video_id'] for r in chosen}:chosen.append(rec)
                if len(chosen)>=args.limit:break
            assert 3<=len(chosen)<=5,'Dry-run requires 3..5 questions'
        cases=[(rec,policy,seed) for rec in chosen for policy,seed in [('fixed',0),('random',0),('random',1),('random',2),('agentic',0)]]
        total_cases=len(cases)
        if args.mode=='full':cases=remaining_full_cases(chosen,existing)
        def evaluate(case):
            rec,policy,seed=case
            folder=args.out/'episodes'/f'{rec["question_id"]}_{policy}_{seed}'
            folder.mkdir(parents=True,exist_ok=True)
            try:
                metadata=media_metadata(rec['video'])
                runtime=project_runtime(rec,metadata)
                observe=StrictWindowAdapter(rec['video'],cache,protocol,metadata)
                def audit(kind,value):
                    if kind=='http_attempt':
                        body=value.pop('response_body',None);value.pop('response_text',None)
                        value['response_body_sha256']=canonical_hash(body)
                    append_jsonl(folder/(kind+'.jsonl'),value,lock)
                if args.mode=='mock-smoke':
                    def backend(payload,number):
                        audit('request',dict(call=number,request=payload,mock=True))
                        content=json.dumps({'center_time':metadata['duration_sec']/2}) if number<7 else '<answer>MOCK_ONLY</answer>'
                        return dict(choices=[dict(message=dict(content=content),finish_reason='stop')],usage={},_transport_attempts=0)
                else:
                    key=os.environ.get('LLM_API_KEY') or os.environ.get('NEXSIGHT_API_KEY')
                    if not key:raise ValueError('Model credential missing from runtime environment')
                    backend=FixedRetryTransport(cfg['base_url'],key,protocol,audit)
                result=run_episode(runtime,protocol,policy,seed,observe,backend)
            except Exception as exc:
                result=dict(question_id=str(rec['question_id']),video_id=str(rec['video_id']),status='error',answer_valid=False,
                    pred_answer=None,correct=None,inference_error=dict(type=type(exc).__name__,message=str(exc)[:400]),
                    policy=policy,seed=seed,budget_audit=dict(protocol_complete=False,delivered_source_frame_slots=0))
            outputs=result.pop('raw_model_outputs',[])
            atomic_write_json(folder/'raw_model_outputs.json',outputs)
            result['type']=rec['type'];result['mock']=args.mode=='mock-smoke'
            if result['mock']:
                result['mock_final_content']=result.pop('pred_answer',None)
                result.update(pred_answer=None,answer_valid=False,score_status='mock_not_a_benchmark_result')
            append_jsonl(args.out/'preds.jsonl',result,lock)
            atomic_write_json(folder/'prediction.json',result)
            return result
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            results=existing+[f.result() for f in as_completed([pool.submit(evaluate,case) for case in cases])]
        violations=[]
        for result in results:
            budget=result['budget_audit']
            if not budget['protocol_complete'] or budget.get('delivered_source_frame_slots')!=128:
                violations.append(dict(question_id=result['question_id'],policy=result['policy'],seed=result['seed'],budget=budget))
        atomic_write_json(args.out/'protocol_violations.json',violations)
        summary=dict(questions=len(chosen),trajectories=total_cases,persisted=len(results),resumed_trajectories=len(existing),new_trajectories=len(cases),
            protocol_complete=sum(r['budget_audit']['protocol_complete'] for r in results),
            valid_model_answers=sum(r['answer_valid'] for r in results),mock=args.mode=='mock-smoke',
            scoring_status='not_scored; frozen posthoc judge required',
            logical_model_calls=sum(r['budget_audit'].get('logical_model_calls',0) for r in results),
            model_calls=sum(r['budget_audit'].get('physical_model_calls',0) for r in results))
    atomic_write_json(args.out/'summary.json',summary)
    manifest.update(complete=True);atomic_write_json(args.out/'manifest.json',manifest)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
