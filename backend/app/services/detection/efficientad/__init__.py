"""EfficientAD raw 모델 패키지 — anomalib 없는 순수 torch 재구현.

torch 의존이라 **항상 지연 import**로 사용한다(이 `__init__`는 torch를 import하지 않음 →
dev/GPU 무 환경에서 패키지 import만으로 크래시하지 않는다).

  - `model.py`  : 모델 코어(PDN-S/M·AE·손실·맵·캘리브레이션). `from .model import EfficientAdNet`
  - `io.py`     : 단일 `.pt` 저장/로드. `from .io import save_efficientad, load_efficientad, read_meta`
  - `train.py`  : raw 학습 루프(teacher 로드·mean/std·penalty·분위수 캘리브레이션).
"""
