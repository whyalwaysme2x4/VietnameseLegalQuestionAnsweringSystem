"""Read-only saved Planner outputs; original metrics, CPU embedding, zero LLM."""
from pathlib import Path
import copy
import json
import os
import socket
import sqlite3
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_tools.checkpoint_runtime import atomic_json, atomic_bytes, file_hash
from evaluation_tools.sonnet55_original_full import module_for

OUT = ROOT / 'runs/sonnet55_original_full_20261213/planner/comparison_gpt_original'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    def status(state): atomic_json(OUT / 'status.json', {'state': state, 'pid': os.getpid()})
    status('preflight')
    cache = Path.home() / '.cache/legalqa-original-gpt-eval'
    os.environ.update(HF_HUB_CACHE=str(cache / 'hf_hub'), HF_MODULES_CACHE=str(cache / 'hf_modules'),
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    protected = [ROOT / name for name in [
        'runs/gpt6sol_20261211/planner_eval_predictions.json',
        'runs/gpt6sol_20261211/checkpoints/planner.sqlite3',
        'runs/sonnet55_original_full_20261213/planner/planner_eval_predictions.json',
        'runs/sonnet55_original_full_20261213/planner/planner_eval_report.json',
        'source_research/Agentic_RAG/eval/eval_planner.py',
        'source_research/Agentic_RAG/eval/planner_eval_dataset.json']]
    before = {str(p.relative_to(ROOT)): file_hash(p) for p in protected}
    module = module_for('planner', OUT)
    dataset = module.load_dataset()
    gpt_path = protected[0]
    gpt = json.loads(gpt_path.read_text(encoding='utf-8'))
    sonnet = json.loads(protected[2].read_text(encoding='utf-8'))
    sonnet_report = json.loads(protected[3].read_text(encoding='utf-8'))
    by_id = {r['id']: r for r in dataset}
    for rows in [gpt, sonnet]:
        assert len(rows) == len({r['id'] for r in rows}) == 1000
        assert set(r['id'] for r in rows) == set(by_id)
        for row in rows:
            assert row['user_query'] == by_id[row['id']]['user_query']
            assert row['web_search_enabled'] == by_id[row['id']]['web_search_enabled']
    originals = {}
    for name in ['planner_eval_report.json', 'planner_eval_predictions.json', 'planner_eval_dataset.json']:
        originals[name] = json.loads(subprocess.check_output(['git', 'show',
            '8c151b082635d17f74619dcea5e17b6bb0b0b4be:source_research/Agentic_RAG/eval/' + name], cwd=ROOT).decode('utf-8'))
    assert originals['planner_eval_dataset.json'] == dataset
    # Original report contains rounded aggregate values; preserve them verbatim.
    original_report = originals['planner_eval_report.json']
    original_recalc = module.score(originals['planner_eval_predictions.json'], dataset, rewrite_sim=False)
    atomic_json(OUT / 'original_cache_rescored_no_embedding.json', original_recalc)
    # Network forbidden; all local model assets are already cached.
    def deny(*args, **kwargs): raise RuntimeError('Planner comparison is offline')
    socket.socket.connect = deny
    socket.create_connection = deny
    import torch
    torch.set_num_threads(2)
    from source.model import embedding_model
    original_embedding = embedding_model.Sentences_Transformer_Embedding
    def cpu_embedding(settings):
        settings = copy.copy(settings)
        settings.DEVICE = {'device': 'cpu'}
        return original_embedding(settings)
    status('scoring_gpt_saved_outputs')
    with patch.object(embedding_model, 'Sentences_Transformer_Embedding', cpu_embedding):
        embed = module._make_embedder()
    # Same native cosine formula, same weights, only a separate CPU scorer.
    cpu_checks = []
    saved = {r['id']: r for r in sonnet_report['per_sample']}
    pred = {r['id']: r for r in sonnet}
    for sample in dataset[:10]:
        sid = sample['id']
        value = embed(sample['expected_rewritten_query'], pred[sid]['prediction']['rewritten_query'])
        cpu_checks.append(abs(value - saved[sid]['rewrite_sim']))
    assert max(cpu_checks) < 1e-5
    module._make_embedder = lambda: embed
    gpt_report = module.score(gpt, dataset, rewrite_sim=True)
    atomic_json(OUT / 'gpt6sol_planner_report_rescored.json', gpt_report)
    reports = {'sonnet55': sonnet_report, 'gpt6sol': gpt_report, 'original_author_artifact': original_report}
    condensed = {label: {k: v for k, v in report.items() if k != 'per_sample'} for label, report in reports.items()}
    atomic_json(OUT / 'comparison.json', {'n': 1000, 'reports': condensed,
        'original_cache_rescored_no_embedding': {k:v for k,v in original_recalc.items() if k!='per_sample'},
        'baseline_commit': '8c151b082635d17f74619dcea5e17b6bb0b0b4be',
        'dataset_all_saved_outputs_match': True, 'gpt_rewrite_metric_device': 'cpu',
        'cpu_vs_sonnet_saved_cosine_max_delta_10checks': max(cpu_checks),
        'llm_api_calls': 0,
        'limits': 'Author aggregate artifact retained, not independently reproduced. GPT latency mixes serial/parallel pacing/resume; Sonnet sequential; not a provider speed comparison. Failed transport attempts outside successful sample timings are excluded by native scorer.'})
    fields = [
        ('Intent accuracy','intent','accuracy'), ('Intent macro-F1','intent','macro_f1'),
        ('Tool accuracy','tool','accuracy'), ('Tool acceptable accuracy','tool','accuracy_with_acceptable'),
        ('Tool macro-F1','tool','macro_f1'), ('Entity precision','entities','field_precision'),
        ('Entity recall','entities','field_recall'), ('Entity F1','entities','field_f1'),
        ('Entity exact-set','entities','exact_set_match'), ('Clarification F1','needs_clarification','f1'),
        ('Rewrite cosine','rewritten_query','mean_cosine_sim'),
        ('Parse success','robustness','json_parse_success_rate'),
        ('Fallback rate','robustness','fallback_rate'), ('Error rate','robustness','error_rate')]
    lines = ['# Planner — Sonnet 5.5 / GPT-6 Sol / artifact gốc', '',
             '| Metric | Sonnet 5.5 | GPT-6 Sol | Artifact tác giả |', '|---|---:|---:|---:|']
    for title, group, field in fields:
        values = [f'{r[group][field]:.6f}' if r[group][field] is not None else 'N/A' for r in reports.values()]
        lines.append('| ' + ' | '.join([title] + values) + ' |')
    lines += ['', 'Tất cả đối chiếu trên bộ1000ID/question/webflag gốc. GPT tính lại metric từoutput đã lưu, không gọiLLM. Artifact tác giả có số tổng hợp làm tròn; không đồng nghĩa đã tái lập độc lập. Exact-set có mẫu số thay đổi theo gold/pred cóentity; khôngcoi là một fixedsubset giữa ba report. Rewritecosine khôngchứngminh đủcăn cứ retrieval.', '',
              'Sonnet sequential, GPT mixedparallel/serial/resume/pacing: latency khôngphảithửnghiệmso tốcđộmodel/provider. Errorrate gốcchỉtính các prediction cuối cùng,khôngphảnánh toàn bộ HTTP lỗi đãretry/resume.']
    atomic_bytes(OUT / 'COMPARISON.md', '\n'.join(lines).encode('utf-8'))
    assert before == {str(p.relative_to(ROOT)): file_hash(p) for p in protected}
    atomic_json(OUT / 'validation.json', {'protected_unchanged': True, 'llm_api_calls': 0,
        'native_score_unchanged': True, 'dataset_equal_git': True, 'all1000_inputs_match': True})
    status('completed')


if __name__ == '__main__':
    main()
