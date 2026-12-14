"""Versioned, corpus-based correction of one mispaired evaluation reference.

No answer generation or metric optimization. Original dataset and results remain.
"""
import csv
import io
import json
import re
from pathlib import Path

from evaluation_tools.checkpoint_runtime import atomic_bytes,atomic_json,digest,file_hash

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL=ROOT/'source_research/Eval_System/eval_system_dataset.csv'
CORPUS=ROOT/'dataset/trachNhiem_HinhSu/handled_semantic_Chunk_content_trachNhiem_HinhSu_Extracted.json'
OUT=ROOT/'source_research/Eval_System/dataset_revisions/goldfix696_v1'


def main():
    state=json.loads((ROOT/'runs/sonnet55_union_new13_20261214/status.json').read_text(encoding='utf-8'))
    assert state['state'] in ['completed','waiting_deferred'],'Finish authorized Union13 attempt before applying reference revision'
    original_hash=file_hash(ORIGINAL)
    with ORIGINAL.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    assert len(rows)==722
    before=[dict(row) for row in rows]
    old=before[695]
    assert old['question']=='Phân biệt lỗi vô ý vì quá tự tin & lỗi vô ý vì cẩu thả.'
    assert 'hỗn hợp lỗi' in old['answer'].lower()
    records=json.loads(CORPUS.read_text(encoding='utf-8-sig'))
    matches=[(i,r) for i,r in enumerate(records) if r.get('SoHieu')=='100/2015/QH13' and r.get('Article','').startswith('Điều 11.')]
    assert len(matches)==1
    index,source=matches[0];content=source['OriginalContent']
    parts=re.split(r'\n[12]\.\s*',content)
    assert len(parts)==3 and 'tuy thấy trước' in parts[1] and 'mặc dù phải thấy trước và có thể thấy trước' in parts[2]
    reference=(
        'Theo Điều 11 Bộ luật Hình sự trong corpus, hai trường hợp lỗi vô ý được phân biệt như sau:\n\n'
        '1. Vô ý vì quá tự tin: '+parts[1].strip()+'\n\n'
        '2. Vô ý vì cẩu thả: '+parts[2].strip()+'\n\n'
        'Điểm giống nhau: cả hai đều là trường hợp vô ý phạm tội. '
        'Điểm khác nhau: vô ý vì quá tự tin đã thấy trước khả năng xảy ra hậu quả nhưng tin rằng hậu quả không xảy ra hoặc có thể ngăn ngừa được; '
        'vô ý vì cẩu thả không thấy trước hậu quả, mặc dù phải thấy trước và có thể thấy trước hậu quả đó.'
    )
    rows[695]['answer']=reference
    changed=[i+1 for i,(a,b) in enumerate(zip(before,rows)) if a!=b]
    assert changed==[696] and rows[695]['question']==old['question'] and rows[695]['domain']==old['domain']
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'eval_system_dataset_goldfix696_v1.csv'
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    data=stream.getvalue().encode('utf-8')
    if target.exists():assert target.read_bytes()==data,'Do not overwrite a different revision'
    else:atomic_bytes(target,data)
    with target.open(encoding='utf-8',newline='') as f:saved=list(csv.DictReader(f))
    assert saved==rows and file_hash(ORIGINAL)==original_hash
    old_key=f'000695:{digest(old)}';new_key=f'000695:{digest(rows[695])}'
    rubric={'position':696,'domain':old['domain'],'question':old['question'],
        'purpose':'Human review aid; not a replacement of native cosine/ROUGE-L/original Token-F1',
        'required_facts':[
            'Cả hai thuộc trường hợp vô ý phạm tội.',
            'Quá tự tin: thấy trước hành vi có thể gây hậu quả nguy hại.',
            'Quá tự tin: cho rằng hậu quả không xảy ra hoặc có thể ngăn ngừa được.',
            'Cẩu thả: không thấy trước hậu quả có thể xảy ra.',
            'Cẩu thả: dù phải thấy trước và có thể thấy trước hậu quả đó.'
        ],'not_asked':['Hỗn hợp lỗi','Khung hình phạt','Điều kiện áp dụng một tội danh cụ thể'],
        'reference_answer':reference,'source_document':source['SoHieu'],'source_article':source['Article']}
    atomic_json(OUT/'rubric_696.json',rubric)
    atomic_json(OUT/'source_evidence.json',{'corpus_file':str(CORPUS.relative_to(ROOT)),
        'corpus_sha256':file_hash(CORPUS),'record_index_0based':index,
        'record_position_1based':index+1,'source_record':source,'reference_based_only_on_corpus':True,
        'no_claim_of_current_legal_effectiveness_verification':True})
    manifest={'version':'goldfix696_v1','original_dataset':str(ORIGINAL.relative_to(ROOT)),
        'original_sha256':original_hash,'revised_dataset':str(target.relative_to(ROOT)),
        'revised_sha256':file_hash(target),'n_rows':722,'changed_positions':[696],
        'changed_fields':['answer'],'other_721_records_identical':True,'question_domain_order_unchanged':True,
        'old_sample_key':old_key,'new_sample_key':new_key,
        'old_reference_answer':old['answer'],'new_reference_answer':reference,
        'reason':'Question asks two forms of negligence; old reference describes mixed fault.',
        'user_authorized_reference_correction':True,'posthoc_dataset_repair_not_independent_test':True,
        'system_output_not_used_as_reference_source':True,'rubric_frozen_before_any_rescoring':True,
        'default_dataset_path_not_overwritten_to_preserve_all_checkpoint_hashes':True,
        'old_metrics_for_696_do_not_apply_to_new_reference':True,
        'metric_code_prompt_pipeline_corpus_index_model_weights_unchanged':True,
        'api_calls_during_revision':0}
    atomic_json(OUT/'manifest.json',manifest)
    text=['# Sửa reference câu 696 — goldfix696_v1','',
        'Giữ nguyên câu hỏi, domain và thứ tự 722 câu. Chỉ thay đáp án mẫu câu696; 721 hàng còn lại giữ nguyên theo nội dung parse CSV. File gốc được bảo toàn vì dataset hash và sample key đang gắn với checkpoint đã chạy.','',
        '**Câu hỏi:** '+old['question'],'','## Đáp án tham chiếu mới','',reference,'',
        'Nguồn: Điều11, văn bản100/2015/QH13 trong corpus hiện có. source_evidence.json khóa file/record và nội dung nguồn. rubric_696.json tách 5 ý cần có để kiểm tra, không thêm LLM judge hay thay công thức metric.','',
        'Đây là sửa gold sau khi đã quan sát baseline, không phải test độc lập mới. Không viết reference theo system_response và không giảm tiêu chí để nâng điểm. Chưa xác minh hiệu lực pháp luật hiện hành ngoài corpus.','',
        'Chỉ dùng điểm câu696 đã tính với reference mới khi báo cáo goldfix696_v1. Điểm696 cũ không còn áp dụng cho revision này. Không thay toàn bộ metric/không rerun722/API chỉ để sửa một reference.','',
        'CSV mới ở cùng thư mục; manifest.json lưu SHA256 cũ/mới và ánh xạ sample key cho696. Không đổi cấu hình runtime hoặc DATASET mặc định của runner cũ; khi đánh giá revision cần chọn rõ file mới và tách artifact/lineage.','']
    atomic_bytes(OUT/'CHANGELOG.md','\n'.join(text).encode('utf-8'))
    print(json.dumps({'dataset':str(target),'changed':changed,'new_reference':reference},ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    main()
