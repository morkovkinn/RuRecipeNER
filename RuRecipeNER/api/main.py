import re
import logging
from itertools import combinations
from fastapi import FastAPI,Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from .schemas import TextIn,Result,CompareIn,CompareResult
from .errors import ServiceError
from .model_registry import registry
import logging
from .config import LIMIT
from nlp.inference import analyze
app=FastAPI(title='RecipeNER',version='0.3.0')
@app.exception_handler(ServiceError)
async def service_error(request:Request,exc:ServiceError): return JSONResponse(exc.body,status_code=exc.status)
@app.exception_handler(RequestValidationError)
async def invalid(request:Request,exc:RequestValidationError): return JSONResponse(dict(error='invalid_request',message='Некорректный формат запроса'),status_code=400)
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/models')
def models(): return {'models':[dict(name=k,resources_present=v,loaded=k in registry.cache) for k,v in registry.status().items()]}
def validate_text(text):
    if not text.strip(): raise ServiceError('empty_text','Введите текст')
    if len(text)>LIMIT: raise ServiceError('text_too_long',f'Текст длиннее {LIMIT} знаков',limit=LIMIT)
    if not re.search('[А-Яа-яЁё]',text): raise ServiceError('unsupported_language','Ожидается русский текст')

def run_model(text,name):
    try:
        return analyze(text,registry.get(name),name)
    except ServiceError:
        raise
    except Exception:
        logging.getLogger(__name__).exception('Analysis failed: %s',name)
        raise ServiceError('inference_failed','Ошибка обработки текста',500) from None

@app.post('/extract',response_model=Result)
def extract(item:TextIn):
    validate_text(item.text)
    return run_model(item.text,item.model)

@app.post('/compare',response_model=CompareResult)
def compare(item:CompareIn):
    validate_text(item.text)
    if len(set(item.models))!=len(item.models):
        raise ServiceError('invalid_request','Модели не должны повторяться')
    results={name:run_model(item.text,name) for name in item.models}
    sets={name:{(e['start'],e['end'],e['type']) for e in r['entities']} for name,r in results.items()}
    agreement=[]
    for a,b in combinations(item.models,2):
        intersection=len(sets[a]&sets[b]); union=len(sets[a]|sets[b])
        agreement.append(dict(models=[a,b],intersection=intersection,union=union,jaccard=intersection/union if union else None))
    spans=[dict(start=a,end=b,type=k,text=item.text[a:b],models=[n for n in item.models if (a,b,k) in sets[n]]) for a,b,k in sorted(set().union(*sets.values()))]
    return dict(results=results,agreement=agreement,spans=spans)

from pathlib import Path
from fastapi.staticfiles import StaticFiles
app.mount('/', StaticFiles(directory=Path(__file__).resolve().parents[1] / 'frontend', html=True), name='frontend')
