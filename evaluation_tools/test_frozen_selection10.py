import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from evaluation_tools.frozen_selection10 import (
    ARMS,POSITIONS,chosen_indices,selected_documents,FixedPlanner,FixedFeedbackGrader,load_saved_case)
from source.agent.schemas import Plan,GraderResult
from source.agent.orchestrator import Orchestrator


class Tests(unittest.TestCase):
    def pool(self):
        return {'candidates':[{'content':f'Nội_dung {i} .','rrf_score':1/(i+1),'cross_score':float(i),
            'metadata':{'_id':str(i),'Article':f'Điều {i}. fixture','SoHieu':'fixture','LoaiVanBan':'Luật'}}
            for i in range(10)]}

    def test_fixed_pool_union_preserves_both_top5_and_input(self):
        pool=self.pool();before=copy.deepcopy(pool)
        self.assertEqual(chosen_indices(pool['candidates'],'cross_top5'),[9,8,7,6,5])
        self.assertEqual(chosen_indices(pool['candidates'],'rrf_top5'),[0,1,2,3,4])
        self.assertEqual(chosen_indices(pool['candidates'],'union_top5'),[0,1,2,3,4,9,8,7,6,5])
        self.assertEqual(pool,before)
        pool['candidates']=[{**r,'cross_score':-float(i)} for i,r in enumerate(pool['candidates'])]
        self.assertEqual(chosen_indices(pool['candidates'],'union_top5'),[0,1,2,3,4])

    def test_original_generator_citation_mapping_supports_union_tail(self):
        docs=selected_documents(self.pool(),'union_top5')
        hybrid=Orchestrator._build_generator_input(docs,{9:'BERT span'})
        self.assertEqual(len(hybrid),10)
        self.assertIn('Nội dung 5.',hybrid[9])
        orch=Orchestrator.__new__(Orchestrator)
        orch.generator=SimpleNamespace(generate_response=lambda *a,**kw:json.dumps({'answer':'fixture','key':[9]}))
        answer,refs,keys=orch._generate_rag_answer('query',hybrid,docs,'')
        self.assertEqual(answer,'fixture');self.assertEqual(keys,[9]);self.assertEqual(len(refs),1)
        self.assertIn('Điều 5. fixture',refs[0])

    def test_native_checkpoint_ranking_does_not_need_unselected_scores(self):
        pool=self.pool();pool['cross_top5_indices']=[8,6,9,7,5]
        for d in pool['candidates']:d['cross_score']=None
        for i in pool['cross_top5_indices']:pool['candidates'][i]['cross_score']=.7+i/1000
        self.assertEqual([info['doc_metadata']['_id'] for _,info in selected_documents(pool,'cross_top5')],['8','6','9','7','5'])
        self.assertEqual(len(selected_documents(pool,'union_top5')),10)
        self.assertEqual(len(selected_documents(pool,'rrf_top5')),5)

    def test_feedback_freezes_only_query_and_preserves_native_scores(self):
        native_result=GraderResult(relevance_score=.35,decision='partial',missing_aspects=['missing'],suggested_query='new unapproved query',reason='fixture')
        native=SimpleNamespace(threshold=.6,grade=lambda q,s:native_result)
        receipts=[]
        grade=FixedFeedbackGrader(native,[{'query':'round1'},{'query':'frozen round2'}],lambda *args:receipts.append(args))
        result=grade.grade('round1',{0:'source'})
        self.assertEqual(result.suggested_query,'frozen round2')
        self.assertEqual(result.model_dump(exclude={'suggested_query'}),native_result.model_dump(exclude={'suggested_query'}))
        self.assertEqual(native_result.suggested_query,'new unapproved query')
        self.assertEqual(grade.threshold,.6)
        self.assertEqual(grade.grade('frozen round2',{}),native_result)
        self.assertEqual(len(receipts),1)

    def test_saved_plans_and_all_19_query_rounds_are_valid(self):
        cases=[load_saved_case(n) for n in POSITIONS]
        self.assertEqual(sum(len(c['rounds']) for c in cases),19)
        for c in cases:
            plan=Plan(**c['plan'])
            self.assertEqual(plan.rewritten_query,c['rounds'][0]['query'])
            planner=FixedPlanner(plan);a=planner.plan('fixture');a.rewritten_query='mutated'
            self.assertEqual(planner.plan('fixture').rewritten_query,plan.rewritten_query)
        case42=next(c for c in cases if c['position']==42)
        self.assertEqual(case42['plan']['entities'],{'NoibanHanhFilter':'Bộ Tư pháp'})


if __name__=='__main__':unittest.main()
