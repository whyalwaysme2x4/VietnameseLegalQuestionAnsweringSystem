"""Validate/export parallel pilot scores and measured throughput offline."""
from pathlib import Path
import csv
import json
import sqlite3
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json,atomic_bytes,file_hash
RUN=ROOT/'runs/gpt62sol_default_parallel_pilot20_20261213'


def main():
    status=json.loads((RUN/'status.json').read_text(encoding='utf-8'))
    assert status['state']=='completed' and status['completed']==20
    scope=json.loads((RUN/'scope.json').read_text(encoding='utf-8'))
    with (RUN/'predictions.csv').open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
    with (ROOT/'source_research/Eval_System/eval_system_dataset.csv').open(encoding='utf-8',newline='') as stream:dataset=list(csv.DictReader(stream))
    assert len(rows)==20 and scope['first']==4 and scope['last']==23
    assert [(r['question'],r['answer'],r['domain']) for r in rows]==[(r['question'],r['answer'],r['domain']) for r in dataset[3:23]]
    with sqlite3.connect((RUN/'checkpoints/system_part1.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        keys=[k for k, in db.execute('select key from samples where completed=1 order by key')]
        assert keys==scope['keys']
        identity=json.loads(db.execute("select value from meta where key='identity'").fetchone()[0])['pipeline']
        partial=json.loads(db.execute("select value from meta where key='partial_replay_samples'").fetchone()[0])
        assert all(file_hash(ROOT/name)==sha for name,sha in identity['files'].items())
        check_events=[]
        for sample,raw in db.execute('select sample,payload from events order by id'):
            event=json.loads(raw)
            if event.get('type') in ('grade','check','regenerate'):
                check_events.append({'position':int(sample.split(':')[0])+1,**event})
    with sqlite3.connect((RUN/'checkpoints/api_dispatch.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
        assert db.execute('select count(*) from network_attempts where ended is null').fetchone()[0]==0
        calls=db.execute('select dispatched,ended,http_status,error_kind from network_attempts order by id').fetchall()
    stamps=[x[0] for x in calls]
    peak=max((sum(s<=t<s+60 for t in stamps) for s in stamps),default=0)
    assert peak<=35
    observations=[]
    for path in (RUN/'observations').rglob('call_*.json'):
        item=json.loads(path.read_text(encoding='utf-8'))
        assert not item['reasoning_effort_override_present'] and not item['thinking_override_present']
        observations.append(item)
    usage={k:sum((x.get('usage') or {}).get(k,0) for x in observations) for k in ['prompt_tokens','completion_tokens','total_tokens']}
    timing=json.loads((RUN/'attempt_timing.json').read_text(encoding='utf-8'))
    fresh=(not partial and timing['completed_this_attempt']==20 and timing['missing_at_start']==20)
    inference=timing['inference_wall_seconds']
    startup_wait=max(0,min(stamps)-timing['inference_started_unix']) if stamps and timing['inference_started_unix'] is not None else None
    steady_seconds=(inference-startup_wait) if fresh and startup_wait is not None else None
    report=json.loads((RUN/'report.json').read_text(encoding='utf-8'))
    for metric in ['cosine','rouge_l','token_f1']:
        assert abs(statistics.mean(float(r[metric]) for r in rows)-report['overall'][metric])<1e-10
    refusal=lambda text:any(s in text.lower() for s in ['không có trong cơ sở tri thức','nằm ngoài phạm vi hiểu biết'])
    result={'positions':list(range(4,24)),'count':20,'previous_default_positions_verified':[1,2,3],
        'total_default_completed_coverage':23,'full_dataset':722,'remaining_after_pilot':699,
        'model':'gpt-6.2-sol','provider':'ShopAIKey','reasoning_effort':'unspecified_default','reranker':False,
        'metrics':report,'latency_note':'Concurrent sample latencies include local/API queue waits and overlap; do not sum them as batch wall time.',
        'inference_wall_seconds':inference,'process_seconds_before_scoring':timing['process_wall_seconds_before_scoring'],
        'startup_gate_wait_seconds':startup_wait,'fresh_pilot_timing':fresh,
        'inference_seconds_excluding_initial_gate_wait':steady_seconds,
        'measured_questions_per_hour':20*3600/steady_seconds if steady_seconds else None,
        'illustrative_remaining699_hours':699*steady_seconds/20/3600 if steady_seconds else None,
        'forecast_note':'Extrapolation from20 sequential dataset positions; different domains/LLM branching/provider load may change throughput. No guarantee or automatic run beyond23.',
        'peak_requests_in_rolling60s':peak,'request_count':len(calls),'provider_usage':usage,
        'mean_successful_http_seconds':statistics.mean(end-start for start,end,status,error in calls if status==200),
        'refusal_template_count':sum(refusal(r['system_answer']) for r in rows),
        'checker_flag_event_count':sum(x.get('type')=='check' and x.get('is_grounded') is False for x in check_events),
        'regeneration_event_count':sum(x.get('type')=='regenerate' for x in check_events),
        'checkpoint_integrity':'ok','unfinished_http_requests':0,'native_metrics_unchanged':True,
        'report_generation_api_calls':0,'raw_per_question':rows}
    atomic_json(RUN/'pilot20_summary.json',result)
    atomic_json(RUN/'judge_events.json',check_events)
    lines=['# GPT6.2 Sol mặc định — pilot song song20câu, vị trí4–23','',
        f"Hoàn tất20/20; cùng3câu mặc định đã xác minh trước đó:23/722. Còn699câu chưa chạy trong cấu hình này.",
        '',f"Batch inference: {inference:.3f}s. Đây là thời gian chạy nhiều câu đồng thời, không phải tổng latency từng câu.",
        '', '| Câu | Giây từng câu khi chạy song song | Cosine | ROUGE-L | Token-F1 gốc | Nguồn |',
        '|---|---:|---:|---:|---:|---:|']
    for i,r in enumerate(rows,4):lines.append(f"| {i} | {int(r['latency_ms'])/1000:.3f} | {float(r['cosine']):.4f} | {float(r['rouge_l']):.4f} | {float(r['token_f1']):.4f} | {r['n_references']} |")
    o=report['overall'];lines += [f"| Trung bình điểm | | {o['cosine']:.4f} | {o['rouge_l']:.4f} | {o['token_f1']:.4f} | |",'',
        'Không gửi reasoning_effort/thinking override. Không đổi prompt/parser/model weights/index/thresholds/metrics. RerankOFF lấyRRFtop5.', '',
        '20câu đầu theo vị trí sau3câu đã có không đại diện chắc chắn cho toàn bộ5lĩnh vực; số ước lượng thời gian trongpilot20_summary.json không là cam kết.', '',
        'Checkpoint giữ response/localsteps/completed sample, metadata và identity. Báo cáo này không gọiLLM để chấm metric.']
    atomic_bytes(RUN/'PILOT20_REPORT.md','\n'.join(lines).encode('utf-8'))
    print(json.dumps({k:v for k,v in result.items() if k!='raw_per_question'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
