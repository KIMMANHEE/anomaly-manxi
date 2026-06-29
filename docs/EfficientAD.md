# EfficientAD — 기능·구현 명세 (재구성 핸드오프)

> 목적: 현재 구현된 **EfficientAD**(`backend/app/services/detection/efficientad_model.py` +
> 학습 `scripts/train_efficientad.py`)이 **무엇을 제공하는지 / 어떻게 만들어졌는지(라이브러리·알고리즘) /
> 어디에 끼워져 있는지**를 한 문서로 정리한다. 이 문서를 기준으로 **raw code 기반 재구성(자유도·확장성
> 강화)** 을 진행한다. 코드 근거는 `파일:심볼`로 표기한다.
>
> (동일 포맷의 자매 문서: `docs/DLVP-CLIP.md` — zero-shot 콜드스타트 엔진)

---

## 1. 한 줄 정의 / 역할

**anomalib EfficientAD를 백엔드로 쓰는 품목별 학습형(student-teacher + AE) 결함 검출 엔진.**
**품목당 모델 1개(OCOM)** 로 정상 이미지를 학습(enrollment)해 두면, **ms급 추론**으로 픽셀 단위 이상맵을
산출한다. 레지스트리의 **기본(1순위) 검출 엔진**(`DEFAULT_MODEL="efficient_ad"`).

- **상태**: `status="implemented"`. 학습된 품목에 대해 가장 빠르고 정밀.
- **포지션**: 정상 데이터가 충분한 품목용 주력 엔진. 미등록 품목은 DLVP-CLIP(zero-shot)이 콜드스타트.
- **결함 type**: 현재 placeholder `"anomaly"`(type 분류 모듈은 기획서 §9.4 후속 단계).

---

## 2. 제공 기능 (Capabilities)

| 기능 | 설명 | 근거 |
|---|---|---|
| **학습형 이상탐지** | 품목 정상 이미지로 EfficientAD 1개 학습 → torch 산출물 추론 | `train_efficientad.py`, `_get_inferencer` |
| **픽셀 이상맵** | anomalib `anomaly_map`(분위수 정규화된 픽셀 점수) 추출 | `_extract_anomaly_map` |
| **캘리브레이션 마스크 우선** | 모델 보정 `pred_mask`를 신뢰, 없을 때만 임계 폴백 | `_extract_pred_mask`, `detect()` |
| **ROI 교집합 측정** | 전체 이미지 추론 후 ROI와 교집합한 결함만 연결요소별 측정 | `_roi_mask`, `_measure_components` |
| **결함 측정** | width/height/length/area/diameter/perimeter/pixel_positions | `measure_mask` |
| **히트맵 + 측정표** | 다른 엔진과 동일 형식 PNG 히트맵 + confidence(영역 평균 점수) | `encode_heatmap` |
| **검출 진단** | flagged/roi/report px·components·amap 통계로 "빨간데 0건" 원인 표면화 | `DetectDiagnostics` |
| **라이브/재로딩 파라미터** | 임계·최소크기는 요청마다, 모델경로·디바이스는 재적재 | `parameters()` |
| **버전 내성** | anomalib v2.x 시그니처 차이를 방어적으로 흡수 | `_predict`, `_filtered_kwargs` |
| **Graceful degradation** | torch/anomalib/산출물 없으면 mock 자동 폴백(import 크래시 없음) | `run_detection`, 지연 import |

---

## 3. 사용 라이브러리 / 의존성 (어떻게 개발했나)

| 라이브러리 | 용도 | 필수성 |
|---|---|---|
| **anomalib** (v2.x) | EfficientAD 모델·학습 `Engine`·데이터 `Folder`·추론 `TorchInferencer` | **필수**(추론·학습) |
| **torch / torchvision** | anomalib 백엔드, 텐서→numpy 변환, cuda/cpu | **필수** |
| **numpy** | 이상맵/마스크 배열 연산·리사이즈·통계 | 필수(공통) |
| **Pillow(PIL)** | 이미지 변환·리사이즈(NEAREST/BILINEAR) | 필수(공통) |
| (학습) **ImageNette** | EfficientAD penalty loss용 외부 데이터(`--imagenet-dir`, 없으면 자동 다운로드) | 학습 시 필수 |
| (재사용) **cv2 또는 scipy** | 연결요소 라벨링(`_connected_components`) | 선택(둘 중 하나) |
| (측정) **cv2**(선택) | `measure_mask`/윤곽은 cv2 있으면 정밀, 없으면 numpy 폴백 | 선택 |

**추론 산출물**: anomalib `engine.export(export_type="torch")`로 만든 `model.pt`. 경로는
`EFFICIENTAD_MODEL_PATH`로 지정. torch≥2.6은 `weights_only=True`가 기본이라 `TRUST_REMOTE_CODE=1`을
세팅해 신뢰 모델 로드를 허용한다(`_get_inferencer`). 인퍼런서는 `_INFERENCER_CACHE`로 1회 로드 후 캐시.

> 설치(GPU PC): `pip install torch torchvision anomalib`. dev(미설치) 환경은 지연 import라 크래시 없음.

---

## 4. 아키텍처 / 통합 지점

EfficientAD는 **교체형 검출 레지스트리**의 기본 구현체다(DLVP-CLIP과 동일 인터페이스).

```
DetectionModel(ABC)                  ← base.py
   └ EfficientAdDetection            ← efficientad_model.py (본 문서 대상)
registry.py  _MODELS = [EfficientAd(기본), DlvpClip, Dinomaly2, Mock]
__init__.py  run_detection()         ← 가용성 검사 → detect() → 실패/미가용 시 mock 폴백
scripts/train_efficientad.py         ← 품목 학습(enrollment) → model.pt (오프라인, GPU)
```

**계약(반드시 지킬 것)** — 재구성 시 이 인터페이스를 깨면 레지스트리/오케스트레이터/프런트가 영향:

- `DetectionModel` 상속, `id="efficient_ad"`, `is_available()`, `detect(image, roi, params) -> DetectResponse`.
- `note/model/model_label/fallback`은 **오케스트레이터가 채움**(엔진은 비움). 진단은 엔진이 채운다.
- `parameters()` → `ModelParameter` 리스트 → 프런트 **자동 UI 렌더**(단일 소스 스키마).
- `unavailable_reason()`로 미가용 사유 문자열 표면화(런처/드롭다운). **import만으로 크래시 금지**.

**재사용 헬퍼**(DLVP-CLIP과 공유 — 중복 구현 금지):

| 심볼 | 출처 | 역할 |
|---|---|---|
| `_roi_mask` | `mock_detection.py` | ROI(rect/polygon) 불리언 마스크 |
| `measure_mask` | `measurements.py` | 측정값 7종 산출(cv2→numpy 폴백) |
| `encode_heatmap` | `heatmap.py` | 흑백 base + jet 오버레이 → PNG data URL |
| `pget` | `model_params.py` | `params` 타입 변환·기본값 폴백 |
| `runtime_settings.get` | `runtime_settings.py` | override(파일) > env > 기본값 |

> 반대로 **DLVP-CLIP이 EfficientAD의 헬퍼를 재사용**한다(`_measure_components`, `_normalize_for_display`,
> `_connected_components`). 재구성 시 이 함수들을 옮기거나 시그니처를 바꾸면 DLVP-CLIP도 함께 수정해야 한다.

---

## 5. 추론 파이프라인 (`detect()` 기준)

입력 `image: PIL.Image`, `roi: Roi`, `params: dict|None` → 출력 `DetectResponse`.

1. **인퍼런서 로드** — `path=runtime_settings.get("EFFICIENTAD_MODEL_PATH")`,
   `_get_inferencer(path, _device())` (캐시). `_device()`는 `EFFICIENTAD_DEVICE` 우선, 없으면 cuda 자동.
2. **추론** — `_predict(inferencer, rgb)`: anomalib 버전별 `predict` 시그니처 차이를
   ndarray→키워드→위치→PIL 순으로 흡수. 배치형 반환이면 `out[0]` 추출.
3. **결과 추출** — `_extract_anomaly_map`(BILINEAR로 `(h,w)`), `_extract_pred_mask`(NEAREST, `>0.5`).
   버전별 `pred_mask`/`pred_masks` 흡수.
4. **마스크 결정**(핵심 설계):
   - `pred_mask` 있으면 → `anomaly_mask = pred_mask`, `mask_source="pred_mask"`.
   - 없으면 → `disp=_normalize_for_display(amap)`, `thr=pget(params,"threshold", EFFICIENTAD_THRESHOLD)`,
     `anomaly_mask = disp >= thr`, `mask_source="threshold"`(경고 로그).
   - 둘 다 없으면 `ValueError`(→ 오케스트레이터가 mock 폴백).
5. **ROI 교집합** — `roi_mask=_roi_mask(roi,w,h)`, `report_mask = anomaly_mask & roi_mask`.
   **ROI는 측정·보고 범위**(검출 입력 크롭 아님 — 학습 분포 유지로 오탐↓, 기획서 §9.2).
6. **표시 점수맵** — `disp = _normalize_for_display(amap)`(amap 있을 때) 또는 마스크 자체.
7. **연결요소 측정** — `_measure_components(report_mask, disp, min_component_size)` →
   `(defects, n_found, n_kept)`. 각 결함 confidence = 영역 평균 disp.
8. **진단·히트맵·응답** — `DetectDiagnostics(mask_source, threshold, flagged_px, roi_px, report_px,
   components_found/kept, amap_max/mean, image_px)`, `encode_heatmap(원본, disp)` → `DetectResponse`.

### 학습(enrollment) 파이프라인 (`train_efficientad.py`)

`anomalib.data.Folder`(정상 폴더, **batch=1·num_workers=0·Normalize 금지**) → `EfficientAd(model_size)` →
`Engine(max_epochs).fit` → `engine.export(torch)` → `model.pt`를 `--out`으로 복사.
`_filtered_kwargs`로 설치된 anomalib 버전이 실제 받는 인자만 전달(버전 내성).

> **학습 제약(기획서 §9.6 / 원 PDF)**: batch_size=1 고정(아니면 Shape Mismatch), 전처리 Normalize 금지
> (EfficientAd가 `on_train_start`에서 자체 채널 mean/std 계산), num_workers=0(데드락 방지),
> ImageNette 필요(penalty loss). 정상이 매우 적으면 PatchCore(<100장)/Dinomaly2(<10장) 고려.

---

## 6. 파라미터 레퍼런스 (`parameters()`)

**라이브(scope=live)** — `POST /api/detect`의 `params`(JSON).

| id | 타입 | 기본 | 의미 / 기대효과 |
|---|---|---|---|
| `threshold` | number | 0.5 | **pred_mask 없을 때만** 쓰는 폴백 임계(정규화 0~1). ↑확실한 결함만/↓민감 |
| `min_component_size` | number(px) | 4 | 이보다 작은 연결요소 버림(잡음↓) |

**재로딩(scope=reload)** — `POST /api/settings`(저장 + 캐시 플러시).

| id | 타입 | 기본 | 의미 |
|---|---|---|---|
| `EFFICIENTAD_MODEL_PATH` | text | "" | 품목별 `model.pt` 경로. 교체로 품목 전환(잘못된 경로→mock 폴백) |
| `EFFICIENTAD_DEVICE` | select | "" (자동) | cuda/cpu/자동 |

> 환경변수 `EFFICIENTAD_THRESHOLD`(기본 0.5)는 threshold 라이브 파라미터의 기본값으로 쓰인다.
> 재로딩 키는 `runtime_settings.RELOAD_KEYS`에 포함, `flush_caches()`가 `_INFERENCER_CACHE`를 비운다.

---

## 7. 데이터 계약 (스키마)

DLVP-CLIP과 동일한 `DetectResponse`/`DetectDiagnostics`를 반환한다(엔진 간 형식 통일).

```python
DetectResponse: heatmap_data_url, heatmap_width/height, defects[Defect],
                note/model/model_label(오케스트레이터), fallback, diagnostics
DetectDiagnostics: mask_source("pred_mask"|"threshold"), threshold,
                   flagged_px(ROI 전 전체 이상), roi_px, report_px(ROI∩),
                   components_found, components_kept(=결함 수),
                   amap_max/mean(raw, min-max 전), image_px
Defect: id, type="anomaly", confidence, measurements(width/height/length/area/diameter/perimeter/pixel_positions)
```

**폴백 의미론**(재구성 후에도 유지): 실엔진 실행 ⟺ `fallback==False` ∧ `model=="efficient_ad"`.
진단 `mask_source`가 `"pred_mask"`/`"threshold"`면 실엔진, mock 폴백은 `diagnostics=None`.

---

## 8. 가용성 게이트 & 캐시

- `efficientad_unavailable_reason()`: `torch 미설치` → `anomalib 미설치` →
  `EFFICIENTAD_MODEL_PATH 미설정` → `체크포인트 파일 없음: <경로>` → None(가용).
- `_device()`: `EFFICIENTAD_DEVICE` 우선, 없으면 `torch.cuda.is_available()` 자동.
- `_INFERENCER_CACHE[(path, device)]`: TorchInferencer 1회 로드 캐시(매 요청 재로딩 금지).

---

## 9. 현재 한계 (재구성 동기)

1. **anomalib 강결합** — 모델 구조·학습 루프·export가 anomalib 내부에 묶여 있어, 손실/백본/임계 캘리브레이션을
   세밀히 제어하기 어렵다(버전 시그니처 변화에 방어 코드로 대응 중).
2. **품목당 모델 1개(OCOM)** — 다품목은 모델 N개·경로 N개 관리. 멀티품목 단일모델 경로 없음.
3. **type 분류 부재** — 모든 결함 `type="anomaly"`(scratch/dent 등 구분 없음).
4. **임계/캘리브레이션 불투명** — pred_mask 보정 로직이 모델 내부라 운영자가 분위수·민감도를 직접 못 만진다.
5. **측정 정밀도** — `measure_mask`의 length는 공분산 등가타원 근사, polygon은 cv2 유무에 의존.
6. **학습 제약** — batch=1·Normalize 금지·ImageNette 의존 등 anomalib 특이 제약을 사용자가 지켜야 함.

---

## 10. 재구성 가이드 — raw code 기반(자유도·확장성)

목표: anomalib 의존을 **추상화 뒤로 숨기고**(또는 raw torch로 대체) 손실·백본·임계·type을 독립 제어.
**외부 계약(§4·§7)은 유지**하고 내부만 재설계.

### 10.1 권장 모듈 분해 (엔진 내부)

```
efficientad/
  backbone.py     # student/teacher/AE 정의 또는 anomalib 모델 래핑(raw torch 경로 선택 가능)
  infer.py        # forward → anomaly_map/pred_mask 추출(버전·소스 차이 흡수, 현 _predict/_extract* 승격)
  calibrate.py    # 정상셋 분위수 임계·정규화(pred_mask를 직접 만들 수 있게 노출)
  classify.py     # 결함 type 분류 훅(휴리스틱/VLM, 기획서 §9.4) — 현 placeholder 대체
  postprocess.py  # ROI 교집합·연결요소·측정(현 _measure_components 재사용)
  engine.py       # EfficientAdDetection: 조립 + DetectResponse 패키징(계약 유지)
train/            # raw 학습 루프(선택) 또는 anomalib Engine 래퍼(현 train_efficientad 승격)
```

각 단계를 **전략(plugin)** 으로: `infer_mode = anomalib|raw_torch`, `mask_mode = pred|quantile|threshold`,
`type_mode = none|heuristic|vlm`. `params`로 런타임 선택 → 새 전략 = 함수 하나.

### 10.2 업그레이드 로드맵 (난이도순)

1. **임계 캘리브레이션 노출** — 정상 검증셋 분위수(p99 등)로 임계를 코드에서 직접 산출/조정(저난이도, 즉효).
2. **결함 type 분류** — `classify.py` 훅으로 연결요소별 형태/텍스처 특징 → 휴리스틱 라벨(scratch/dent/stain).
   인터페이스만 두고 점진 고도화(기획서 §9.4).
3. **raw torch 추론 경로** — anomalib 없이 student-teacher+AE forward를 직접 구현해 export 포맷·디바이스·
   배치를 자유 제어(anomalib는 학습 편의로만 유지).
4. **멀티품목 라우팅** — `object_id`로 모델 N개 중 선택하는 레지스트리 레이어(경로 N개 관리 자동화).
5. **다해상도/타일 추론** — 초고해상도 이미지를 타일로 나눠 추론·이어붙이기(현 단일 256 입력 한계 해소).

### 10.3 확장성 체크리스트 (재구성 시)

- [ ] `parameters()`에 새 전략 토글을 `ModelParameter`로 노출 → UI 자동 반영(코드 외 수정 0).
- [ ] 새 재로딩 키는 `runtime_settings.RELOAD_KEYS` 추가 + `flush_caches()`에 캐시 등록.
- [ ] `DetectResponse`/`DetectDiagnostics`/`Defect.type`은 **추가만**(기존 제거 금지) — 프런트 호환.
- [ ] `mask_source` 값으로 전략 구분(`pred_mask`/`quantile`/`threshold`) → 진단·추적.
- [ ] dev(미설치) 환경에서 **import만으로 크래시 금지**(지연 import 유지) — 테스트가 검증.
- [ ] 무거운 로드는 캐시(`_INFERENCER_CACHE` 패턴) — 매 요청 재로딩 금지.
- [ ] `_measure_components` 등 **DLVP-CLIP과 공유하는 헬퍼**를 옮기면 양쪽 동시 수정(공유 모듈로 승격 권장).

---

## 11. 검증 방법

- **학습**: `python -m scripts.train_efficientad --normal-dir <정상폴더> --out models/<품목>.pt`.
- **추론 활성화**: `export EFFICIENTAD_MODEL_PATH=$(pwd)/models/<품목>.pt` (또는 ⚙ 재로딩 설정 UI).
- **API**: `GET /api/detect/models` → `efficient_ad` `available:true`.
- **UI**: 검출 드롭다운 `EfficientAD` → "확정 & 검사" → 히트맵 + 측정표 + 진단 줄
  (`판정원천: pred_mask` 또는 `threshold`).
- **"빨간데 0건" 진단**: `이상 0px(전체)`=모델 정상판정 / `ROI안 0px`=ROI 밖 / `통과 0`=최소크기 컷
  (README "히트맵은 빨간데 결함 0건" 절).
- **dev 단위테스트**: `backend/tests/test_detection.py`
  (`test_efficientad_unavailable_reason_branches`, `_falls_back_to_mock_in_dev`, `_exposes_parameters`).

---

## 12. 파일·심볼 인덱스

| 파일 | 핵심 심볼 |
|---|---|
| `backend/app/services/detection/efficientad_model.py` | `EfficientAdDetection`, `efficientad_unavailable_reason`, `_get_inferencer`, `_predict`, `_extract_anomaly_map`, `_extract_pred_mask`, `_normalize_for_display`, `_measure_components`, `_connected_components`, `_INFERENCER_CACHE` |
| `backend/scripts/train_efficientad.py` | `main`, `_filtered_kwargs` (anomalib Folder/Engine/EfficientAd) |
| `backend/app/services/detection/base.py` | `DetectionModel`(ABC) |
| `backend/app/services/detection/registry.py` | `_MODELS`, `DEFAULT_MODEL="efficient_ad"` |
| `backend/app/services/detection/__init__.py` | `run_detection`, `_mock_fallback` |
| `backend/app/services/measurements.py` | `measure_mask`, `perimeter_of_mask`, `mask_to_polygon` |
| `backend/app/services/detection/heatmap.py` | `encode_heatmap` |
| `backend/app/services/mock_detection.py` | `_roi_mask`, `_jet` |
| `backend/app/services/model_params.py` | `pget` |
| `backend/app/services/runtime_settings.py` | `get`, `RELOAD_KEYS`, `flush_caches` |
| `backend/app/schemas.py` | `DetectResponse`, `DetectDiagnostics`, `ModelParameter`, `Defect`, `DefectMeasurements` |

*근거: 소스코드 기반 분석. 설계 의도·학습 제약은 `docs/기획서.md` §9.2/§9.6, 검출 원칙은 §9.2 참고.*
