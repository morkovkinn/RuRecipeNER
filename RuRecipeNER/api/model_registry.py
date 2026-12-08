import json, logging
from threading import RLock
from importlib.util import find_spec
from . import config
from .errors import ServiceError
from nlp.annotation import annotate
from nlp.lexicons import Lexicon

class Registry:
    def __init__(self): self.cache={}; self.lock=RLock()
    def status(self):
        return {'stub':True,'baseline':config.TRAIN.is_file(),'crf':config.CRF.is_file() and all(find_spec(x) is not None for x in ('joblib','sklearn_crfsuite')),'rubert':(config.RUBERT/'config.json').is_file() and any((config.RUBERT/x).is_file() for x in ('model.safetensors','pytorch_model.bin')) and all(find_spec(x) is not None for x in ('torch','transformers'))}
    def get(self,name):
        with self.lock:
            if name in self.cache: return self.cache[name]
            if not self.status().get(name):
                raise ServiceError('model_unavailable',f'Модель {name} недоступна',503)
            try:
                if name=='stub':
                    # Explicit development stub, not an evaluated model.
                    fn=lambda text: []
                elif name=='baseline':
                    with config.TRAIN.open(encoding='utf-8') as f:
                        lex=Lexicon(i['name'] for line in f if line.strip() for i in json.loads(line)['ingredients'])
                    fn=lambda text: annotate(text,lex)['entities']
                elif name=='crf':
                    import joblib
                    from nlp.crf import predict
                    model=joblib.load(config.CRF)
                    fn=lambda text: predict(model,text,with_scores=True)
                elif name=='rubert':
                    from transformers import AutoTokenizer,AutoModelForTokenClassification
                    from nlp.rubert import predict
                    tok=AutoTokenizer.from_pretrained(config.RUBERT,local_files_only=True,use_fast=True)
                    model=AutoModelForTokenClassification.from_pretrained(config.RUBERT,local_files_only=True)
                    fn=lambda text: predict(model,tok,text,with_scores=True)
                def safe(text):
                    with self.lock:
                        try: return fn(text)
                        except Exception:
                            logging.getLogger(__name__).exception("Inference failed: %s",name)
                            raise ServiceError("inference_failed","Ошибка обработки текста",500) from None
                self.cache[name]=safe; return safe
            except Exception:
                logging.getLogger(__name__).exception('Model loading failed: %s',name)
                raise ServiceError('model_unavailable',f'Модель {name} недоступна',503) from None
registry=Registry()
