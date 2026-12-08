from .tokenizer import tokenize
from .validation import TYPES
LABELS=['O']+[p+'-'+k for k in TYPES for p in ('B','I')]

def chunks(words, tokenizer, max_length=256):
    budget=max_length-tokenizer.num_special_tokens_to_add(pair=False)
    if budget<1: raise ValueError('Invalid max_length')
    ids=tokenizer(words,is_split_into_words=True,add_special_tokens=False, truncation=False)
    counts=[0]*len(words)
    for i in ids.word_ids():
        if i is not None: counts[i]+=1
    start=0; size=0
    for i,n in enumerate(counts):
        if not n or n>budget: raise ValueError(f'Unsupported token at {i}')
        if size+n>budget:
            yield start,i; start=i; size=0
        size+=n
    if start<len(words): yield start,len(words)

def encode(words, tokenizer, tags=None, max_length=256):
    for a,b in chunks(words,tokenizer,max_length):
        enc=tokenizer(words[a:b],is_split_into_words=True, truncation=False)
        mapping=[]; labels=[]; prev=None
        for i in enc.word_ids():
            first=i is not None and i!=prev
            mapping.append(a+i if first else None)
            labels.append(LABELS.index(tags[a+i]) if first and tags is not None else -100)
            prev=i
        if len(enc['input_ids'])>max_length: raise ValueError('Chunk overflow')
        yield dict(enc),mapping,labels

def decode(text,tokens,tags):
    if len(tokens)!=len(tags): raise ValueError('Length mismatch')
    entities=[]; active=None
    for t,tag in zip(tokens,tags):
        if tag=='O': active=None; continue
        p,k=tag.split('-',1)
        if p=='I' and active and active['type']==k:
            active['end']=t['end']; active['text']=text[active['start']:active['end']]
        else:
            active=dict(start=t['start'],end=t['end'],text=t['text'],type=k); entities.append(active)
    return entities

def predict(model,tokenizer,text,max_length=256):
    import torch
    tokens=tokenize(text)
    if not tokens: return []
    tags=['O']*len(tokens); model.eval(); device=next(model.parameters()).device
    with torch.inference_mode():
        for enc,mapping,_ in encode([t['text'] for t in tokens],tokenizer,max_length=max_length):
            logits=model(**{k:torch.tensor([v],device=device) for k,v in enc.items()}).logits[0]
            for i,j in enumerate(mapping):
                if j is not None: tags[j]=model.config.id2label[int(logits[i].argmax())]
    return decode(text,tokens,tags)
