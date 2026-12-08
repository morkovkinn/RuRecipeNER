import argparse,json,time
from pathlib import Path
from nlp.rubert import predict
from nlp.metrics import evaluate
from scripts.evaluate_baseline import read

def main():
    p=argparse.ArgumentParser(); p.add_argument('model'); p.add_argument('gold'); p.add_argument('--output',required=True); p.add_argument('--max-length',type=int,default=256); a=p.parse_args()
    from transformers import AutoTokenizer,AutoModelForTokenClassification
    gold=read(a.gold)
    if len(gold)!=199 or any(r.get('status')!='llm_annotated' for r in gold): raise ValueError('Expected completed test reference')
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True); model=AutoModelForTokenClassification.from_pretrained(a.model,local_files_only=True)
    t=time.perf_counter(); pred=[dict(recipe_id=r['recipe_id'],kind=r['kind'],text=r['text'],entities=predict(model,tok,r['text'],a.max_length)) for r in gold]; result=evaluate(gold,pred); result.update(inference_seconds=time.perf_counter()-t,label_source='llm_unverified',max_length=a.max_length,model=a.model)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); (out/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in pred),encoding='utf-8')
if __name__=='__main__': main()
