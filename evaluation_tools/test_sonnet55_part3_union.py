"""Frozen selection and same-article chunk identity tests, no model calls."""
import csv
import json
import unittest

from evaluation_tools import sonnet55_part3_union as runner
from evaluation_tools.checkpoint_runtime import digest,file_hash
from evaluation_tools.union_sources import chunk_key,union_top5


class Tests(unittest.TestCase):
    def test_frozen55_unique_completed_part3_no_wrong_reference_or_api_deferred(self):
        baseline,selected=runner.read_baseline()
        self.assertEqual((len(baseline),len(selected)),(130,55))
        self.assertTrue({479,533,535,583,619,669,697}<=set(selected))
        self.assertNotIn(696,selected);self.assertNotIn(701,selected)
        deferred=json.loads((runner.BASE/'deferred_questions.json').read_text())
        self.assertFalse(set(selected)&{v['position'] for v in deferred['items'].values() if v['status']=='deferred'})
        runner.check_baseline()
        with (runner.ROOT/runner.suite.DATA['system']).open(encoding='utf-8',newline='') as f:dataset=list(csv.DictReader(f))
        for n in selected:
            scope=runner.case_scope(dataset,n)
            self.assertEqual(scope['keys'],[f'{n-1:06d}:{digest(dataset[n-1])}'])
            self.assertEqual((scope['first'],scope['last'],scope['count']),(n,n,1))

    def test_real_frozen_pools_union_keeps_rrf5_and_cross5(self):
        _,selected=runner.read_baseline()
        cases=json.loads((runner.BASE/'rerank_diagnosis_130/completed_cases.json').read_text())
        for case in cases:
            if case['position'] not in selected:continue
            for round_ in case['rounds']:
                pool=round_['rrf_pool'];cross=round_['cross_top5'];actual=union_top5(pool,cross)
                keys={chunk_key(d) for d in actual}
                self.assertLessEqual(len(actual),10)
                self.assertTrue({chunk_key(d) for d in pool[:5]}<=keys)
                self.assertTrue({chunk_key(d) for d in cross}<=keys)

    def test_619_correct_paragraph_not_deduped_by_article_number(self):
        cases=json.loads((runner.BASE/'rerank_diagnosis_130/completed_cases.json').read_text())
        case=next(c for c in cases if c['position']==619)
        r=case['rounds'][0];union=union_top5(r['rrf_pool'],r['cross_top5'])
        article73=[d for d in union if d[1]['doc_metadata']['SoHieu']=='52/2014/QH13' and d[1]['doc_metadata']['Article'].startswith('Điều 73.')]
        self.assertEqual(len(article73),2)
        self.assertTrue(any(d[0].startswith('1.') for d in article73))
        self.assertTrue(any(d[0].startswith('4.') for d in article73))


if __name__=='__main__':unittest.main()
