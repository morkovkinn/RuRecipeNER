from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
ModelName=Literal['stub','baseline','crf','rubert']
class TextIn(BaseModel):
    model_config=ConfigDict(extra='forbid')
    text:str
    model:ModelName='crf'
class Entity(BaseModel):
    text:str
    type:Literal['INGREDIENT','QUANTITY','UNIT','ACTION','DURATION']
    start:int
    end:int
    score:float|None=Field(ge=0,le=1)
class Ingredient(BaseModel):
    name:str
    amount:str|None
    unit:str|None
class Step(BaseModel):
    action:str
    duration:str|None
class Metadata(BaseModel):
    model:ModelName
    processing_time_ms:float
    entity_count:int
class Result(BaseModel):
    entities:list[Entity]
    ingredients:list[Ingredient]
    steps:list[Step]
    metadata:Metadata

RealModel=Literal['baseline','crf','rubert']
class CompareIn(BaseModel):
    model_config=ConfigDict(extra='forbid')
    text:str
    models:list[RealModel]=Field(default_factory=lambda:['baseline','crf','rubert'],min_length=2,max_length=3)
class Agreement(BaseModel):
    models:list[RealModel]
    intersection:int
    union:int
    jaccard:float|None
class SpanAgreement(BaseModel):
    text:str
    type:Literal['INGREDIENT','QUANTITY','UNIT','ACTION','DURATION']
    start:int
    end:int
    models:list[RealModel]
class CompareResult(BaseModel):
    results:dict[RealModel,Result]
    agreement:list[Agreement]
    spans:list[SpanAgreement]
