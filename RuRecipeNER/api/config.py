from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
TRAIN=Path(os.getenv('RECIPENER_TRAIN',str(ROOT/'data/splits/train.jsonl')))
CRF=Path(os.getenv('RECIPENER_CRF',str(ROOT/'reports/crf_exp002/crf.joblib')))
RUBERT=Path(os.getenv('RECIPENER_RUBERT',str(ROOT/'reports/rubert_exp006/model')))
LIMIT=5000
