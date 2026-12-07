"""Evaluate the optional larger generator on the same ten source questions."""
import json
import gc
from rag_prototype import RAG, BASE, RESULTS, dump


def main() -> None:
    tests=[t for t in json.loads((BASE/'evaluation_questions.json').read_text()) if t['answerable']]
    # Both generators use the same questions and retrieval path;
    # acceptance is not accuracy.
    app=RAG(generator_name='generator_base')
    answers=[{'id':t['id'],**app.answer(t['question'])} for t in tests]
    dump(RESULTS/'base_model_answers.json',answers)
    # Reuse the small-model run and omit refusals that never reached
    # generation.
    small=[a for a in json.loads((RESULTS/'evaluation_answers.json').read_text(encoding='utf-8')) if a['model_draft'] is not None]
    def metrics(rows):
        return {'questions':len(rows),'supported_quote_fraction':sum(r['draft_accepted'] for r in rows)/len(rows),
                'mean_query_seconds':sum(r['latency_seconds'] for r in rows)/len(rows),
                'citation_valid_all':all(r['citation_valid'] for r in rows)}
    result={'flan_t5_small':metrics(small),'flan_t5_base':metrics(answers),
            'selection':'Retain small as the minimal default with explicit evidence fallback; inspect qualitative review. Exact quote acceptance is not answer accuracy.',
            'comparison_scope':'Same ten development questions and retrieval pipeline; no independent test or concurrency load test.'}
    dump(RESULTS/'generator_comparison.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
