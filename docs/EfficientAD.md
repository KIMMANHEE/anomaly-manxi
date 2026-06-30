# EfficientAD — 기능·구현 명세 (raw torch 재구현)

> 목적: 현재 구현된 **EfficientAD**가 **무엇을 제공하는지 / 어떻게 만들어졌는지(라이브러리·알고리즘) /
> 어디에 끼워져 있는지**를 한 문서로 정리한다. **모델 본체(teacher–student PDN + autoencoder)는
> anomalib 의존 없이 순수 torch로 재구현**되었다(자유도·확장성). 코드 근거는 `파일:심볼`로 표기한다.
>
> 핵심 파일: `backend/app/services/detection/efficientad/`(모델 코어) + `efficientad_model.py`(엔진 래퍼) +
> `scripts/train_efficientad.py`(raw 학습). 자매 문서: `docs/DLVP-CLIP.md`(zero-shot 콜드스타트 엔진).
> 재구성 준비·결정 이력은 `docs/EfficientAD-raw재구성-요구사항.md`.

---

## 1. 한 줄 정의 / 역할

**raw torch로 재구현한 품목별 학습형(student-teacher + autoencoder) 결함 검출 엔진(anomalib 비의존).**
**품목당 모델 1개(OCOM)** 로 정상 이미지를 학습(enrollment)해 두면, **ms급 추론**으로 픽셀 단위 이상맵을
산출한다. 레지스트리의 **기본(1순위) 검출 엔진**(`DEFAULT_MODEL="efficient_ad"`).

- **상태**: `status="implemented"`. 학습된 품목에 대해 가장 빠르고 정밀.
- **포지션**: 정상 데이터가 충분한 품목용 주력 엔진. 미등록 품목은 DLVP-CLIP(zero-shot)이 콜드스타트.
- **결함 type**: 현재 placeholder `"anomaly"`(type 분류 모듈은 기획서 §9.4 후속 단계).

---

## 2. 제공 기능 (Capabilities)

| 기능 | 설명 | 근거 |
|---|---|---|
| **학습형 이상탐지** | 품목 정상 이미지로 student/AE 학습(teacher 동결) → 우리 `.pt` 추론 | `efficientad/train.py`, `_get_model` |
| **이중 분기 이상맵** | 국소(student-teacher) + 전역(autoencoder) 맵을 분위수 정규화 후 결합 | `EfficientAdNet.get_maps` |
| **local↔global 가중** | `map_weight`로 두 맵 비중 조절(구조 결함 ↔ 논리/배치 결함) | `detect()` |
| **ROI 교집합 측정** | 전체 이미지 추론 후 ROI와 교집합한 결함만 연결요소별 측정 | `_roi_mask`, `measure_components` |
| **결함 측정** | width/height/length/area/diameter/perimeter/pixel_positions | `measure_mask` |
| **히트맵 + 측정표** | 다른 엔진과 동일 형식 PNG 히트맵 + confidence(영역 평균 점수) | `encode_heatmap` |
| **검출 진단** | flagged/roi/report px·components·amap 통계로 "빨간데 0건" 원인 표면화 | `DetectDiagnostics` |
| **3-scope 파라미터** | 검사(live)·학습(train)·재로딩(reload)을 UI에 노출·설정 | `parameters()` |
| **자족 단일 `.pt`** | teacher+student+AE+mean/std+4분위수+구조값 한 파일(포터블) | `efficientad/io.py` |
| **Graceful degradation** | torch/산출물 없으면 mock 자동 폴백(import 크래시 없음) | `run_detection`, 지연 import |

---

## 3. 사용 라이브러리 / 의존성 (어떻게 개발했나)

| 라이브러리 | 용도 | 필수성 |
|---|---|---|
| **torch / torchvision** | 모델 코어(PDN·AE)·forward·손실·캘리브레이션·augmentation | **필수**(추론·학습) |
| **numpy** | 이상맵/마스크 배열 연산·리사이즈·통계 | 필수(공통) |
| **Pillow(PIL)** | 이미지 변환·리사이즈(BILINEAR) | 필수(공통) |
| (학습) **ImageNette** | penalty loss용 외부 데이터(`--imagenet-dir`) | 학습 시 필수 |
| (학습·선택) **anomalib** | **teacher 사전학습 가중치 자동 다운로드만**(추론엔 불필요) | 선택(`--teacher-dir`로 대체 가능) |
| (재사용) **cv2 또는 scipy** | 연결요소 라벨링(`common.connected_components`) | 선택(둘 중 하나) |
| (측정) **cv2**(선택) | `measure_mask`/윤곽은 cv2 있으면 정밀, 없으면 numpy 폴백 | 선택 |

**추론 산출물**: 우리 단일 `.pt`(`efficientad/io.py`의 `save_efficientad`). `state_dict`에 teacher+student+AE
가중치와 캘리브레이션 buffer(채널 mean/std·4분위수)가 모두 포함되어 **추론은 torch + 이 파일만으로 자족**.
경로는 `EFFICIENTAD_MODEL_PATH`로 지정. `(net, meta)`는 `_INFERENCER_CACHE`로 1회 로드 후 캐시.

> 설치(GPU PC): `pip install torch torchvision`. teacher 가중치는 `--teacher-dir`(권장) 또는
> `pip install anomalib`(자동 다운로드). dev(미설치) 환경은 지연 import라 크래시 없음.

---

## 4. 아키텍처 / 통합 지점

EfficientAD는 **교체형 검출 레지스트리**의 기본 구현체다(DLVP-CLIP과 동일 인터페이스).

```
DetectionModel(ABC)                  ← base.py
   └ EfficientAdDetection            ← efficientad_model.py (엔진 래퍼)
        └ efficientad/ (raw 코어)    ← model.py·io.py·train.py (torch, 지연 import)
registry.py  _MODELS = [EfficientAd(기본), DlvpClip, Dinomaly2, Mock]
__init__.py  run_detection()         ← 가용성 검사 → detect() → 실패/미가용 시 mock 폴백
scripts/train_efficientad.py         ← 품목 학습(enrollment) → 우리 .pt (오프라인, GPU)
```

**계약(반드시 지킬 것)** — 이 인터페이스를 깨면 레지스트리/오케스트레이터/프런트가 영향:

- `DetectionModel` 상속, `id="efficient_ad"`, `is_available()`, `detect(image, roi, params) -> DetectResponse`.
- `note/model/model_label/fallback`은 **오케스트레이터가 채움**(엔진은 비움). 진단은 엔진이 채운다.
- `parameters()` → `ModelParameter` 리스트 → 프런트 **자동 UI 렌더**(단일 소스 스키마).
- `unavailable_reason()`로 미가용 사유 문자열 표면화(런처/드롭다운). **import만으로 크래시 금지**(torch 지연 import).

**공유 헬퍼**(`detection/common.py` — EfficientAD·DLVP-CLIP 공용):

| 심볼 | 출처 | 역할 |
|---|---|---|
| `measure_components` | `common.py` | 연결요소별 `Defect` + (found, kept) 카운트 |
| `normalize_for_display` | `common.py` | 히트맵 표시용 0~1 min-max |
| `connected_components` | `common.py` | cv2→scipy 폴백 라벨링 |
| `_roi_mask` | `mock_detection.py` | ROI(rect/polygon) 불리언 마스크 |
| `measure_mask` | `measurements.py` | 측정값 7종 산출(cv2→numpy 폴백) |
| `encode_heatmap` | `heatmap.py` | 흑백 base + jet 오버레이 → PNG data URL |
| `pget` | `model_params.py` | `params` 타입 변환·기본값 폴백 |
| `runtime_settings.get` | `runtime_settings.py` | override(파일) > env > 기본값 |

> `measure_components`·`normalize_for_display`·`connected_components`는 **DLVP-CLIP도 import**한다
> (`common.py`로 승격됨). 시그니처를 바꾸면 양쪽 동시 수정.

---

## 5. 추론 파이프라인 (`detect()` 기준)

입력 `image: PIL.Image`, `roi: Roi`, `params: dict|None` → 출력 `DetectResponse`.

1. **모델 로드** — `path=runtime_settings.get("EFFICIENTAD_MODEL_PATH")`, `_get_model(path, device)` (캐시,
   `io.load_efficientad`). `meta["image_size"]` 등 구조값은 **`.pt`를 따른다**(학습=추론 일치). `_device()`는
   `EFFICIENTAD_DEVICE` 우선, 없으면 cuda 자동.
2. **전처리** — `_to_input_tensor`: 입력 해상도로 resize → `(1,3,H,W)` float[0,1]. **ImageNet 정규화는
   모델 forward 내부에서 1회**(이중정규화 금지).
3. **추론(맵)** — `net.get_maps(x, normalize=True)` → 분위수 캘리브레이션·업샘플된 `(map_st, map_stae)`.
4. **맵 결합** — `map_weight = pget(params,"map_weight",0.5)`,
   `amap = map_weight·map_st + (1-map_weight)·map_stae` → 원본 해상도로 BILINEAR 업샘플.
5. **마스크** — `disp = normalize_for_display(amap)`, `thr = pget(params,"threshold", EFFICIENTAD_THRESHOLD)`,
   `anomaly_mask = disp >= thr`, `mask_source="calibrated-threshold"`.
6. **ROI 교집합** — `roi_mask=_roi_mask(roi,w,h)`, `report_mask = anomaly_mask & roi_mask`.
   **ROI는 측정·보고 범위**(검출 입력 크롭 아님 — 학습 분포 유지로 오탐↓, 기획서 §9.2).
7. **연결요소 측정** — `measure_components(report_mask, disp, min_component_size)` →
   `(defects, n_found, n_kept)`. 각 결함 confidence = 영역 평균 disp.
8. **진단·히트맵·응답** — `DetectDiagnostics(mask_source, threshold, flagged_px, roi_px, report_px,
   components_found/kept, amap_max/mean, image_px)`, `encode_heatmap(원본, disp)` → `DetectResponse`.

### 학습(enrollment) 파이프라인 (`efficientad/train.py`)

raw torch 루프(anomalib `Engine` 비의존):
teacher 가중치 로드·동결 → **train 정상셋에서 teacher 채널 mean/std 스트리밍 산출(학습 전 1회)** →
student/AE 초기화 → 반복 학습(hard ST loss[p_hard=0.999] + ImageNette penalty + AE + student-AE) →
**검증 정상셋에서 분위수 캘리브레이션(qa/qb × st/ae, 기본 0.9/0.995)** → 우리 `.pt` 저장.
Optimizer = Adam(student+AE), Scheduler = StepLR(step=0.95·iter, ×0.1).

> **학습 제약(논문/참조)**: batch_size=1, 전처리 Normalize 금지(ImageNet 정규화는 forward 내부 1회),
> ImageNette 필요(penalty loss). 정상이 매우 적으면(few-shot) Phase 2(보류) — `docs/EfficientAD-raw재구성-요구사항.md` §0.

---

## 6. 파라미터 레퍼런스 (`parameters()`) — 3 scope

**검사(scope=live)** — `POST /api/detect`의 `params`(JSON), 즉시 반영.

| id | 타입 | 기본 | 의미 / 기대효과 |
|---|---|---|---|
| `threshold` | number | 0.5 | 표시 정규화(0~1) 기준 결함 임계. ↑확실한 결함만/↓민감 |
| `min_component_size` | number(px) | 4 | 이보다 작은 연결요소 버림(잡음↓) |
| `map_weight` | number | 0.5 | 국소(ST)↔전역(AE) 결합 비중. ↑구조 결함 / ↓배치·논리 결함 |

**학습(scope=train)** — UI에 표시·설정, **다음 enrollment에 적용**(영속, 추론 캐시 비플러시).

| id | 기본 | 의미 |
|---|---|---|
| `EFFICIENTAD_MODEL_SIZE` | small | 백본 크기(small/medium). .pt에 저장·추론 고정 |
| `EFFICIENTAD_IMAGE_SIZE` | 256 | 정사각 입력 크기. .pt에 저장·추론 고정 |
| `EFFICIENTAD_ITERATIONS` | 70000 | 총 학습 스텝 |
| `EFFICIENTAD_LR` | 1e-4 | Adam 학습률(후반 95%에서 ×0.1) |
| `EFFICIENTAD_QUANTILE_A` / `_B` | 0.9 / 0.995 | 맵 정규화 분위수(q_a→0, q_b→0.1) |
| `EFFICIENTAD_PADDING` / `_PAD_MAPS` | off / on | ⚠ 구조값(기본 권장). .pt에 저장·추론 고정 |

**재로딩(scope=reload)** — `POST /api/settings`(저장 + 캐시 플러시·재적재).

| id | 기본 | 의미 |
|---|---|---|
| `EFFICIENTAD_MODEL_PATH` | "" | 품목별 우리 `.pt` 경로. 교체로 품목 전환(잘못된 경로→mock 폴백) |
| `EFFICIENTAD_DEVICE` | "" (자동) | cuda/cpu/자동 |

> 환경변수 `EFFICIENTAD_THRESHOLD`(기본 0.5)는 `threshold` 라이브 파라미터 기본값. 재로딩 키는
> `runtime_settings.RELOAD_KEYS`, 학습 키는 `TRAIN_KEYS`(영속하되 비플러시). `flush_caches()`가
> `_INFERENCER_CACHE`를 비운다. **구조값(model_size·image_size·padding·pad_maps)은 train에서 정하고
> `.pt`에 저장 → 추론 땐 파일값 고정**(train↔infer 불일치 방지).

---

## 7. 데이터 계약 (스키마)

DLVP-CLIP과 동일한 `DetectResponse`/`DetectDiagnostics`를 반환한다(엔진 간 형식 통일).

```python
DetectResponse: heatmap_data_url, heatmap_width/height, defects[Defect],
                note/model/model_label(오케스트레이터), fallback, diagnostics
DetectDiagnostics: mask_source("calibrated-threshold"), threshold,
                   flagged_px(ROI 전 전체 이상), roi_px, report_px(ROI∩),
                   components_found, components_kept(=결함 수),
                   amap_max/mean(결합 맵 통계), image_px
Defect: id, type="anomaly", confidence, measurements(width/height/length/area/diameter/perimeter/pixel_positions)
```

**폴백 의미론**: 실엔진 실행 ⟺ `fallback==False` ∧ `model=="efficient_ad"` ∧
`diagnostics.mask_source=="calibrated-threshold"`. mock 폴백은 `diagnostics=None`.

---

## 8. 가용성 게이트 & 캐시

- `efficientad_unavailable_reason()`: `torch 미설치` → `EFFICIENTAD_MODEL_PATH 미설정` →
  `체크포인트 파일 없음: <경로>` → None(가용). **추론에 anomalib 불필요**.
- `_device()`: `EFFICIENTAD_DEVICE` 우선, 없으면 `torch.cuda.is_available()` 자동.
- `_INFERENCER_CACHE[(path, device)]`: `(net, meta)` 1회 로드 캐시(매 요청 재로딩 금지).

---

## 9. 현재 한계 / 다음 단계

- ✅ **anomalib 강결합 해소** — 모델·손실·캘리브레이션을 raw torch로 직접 소유(이번 재구현으로 해결).
- ✅ **임계/캘리브레이션 노출** — 분위수(a,b)·임계·맵 가중을 파라미터로 노출.
- ⏳ **품목당 모델 1개(OCOM)** — 멀티품목 단일모델/라우팅은 미구현(Phase 2, 오케스트레이션 레이어).
- ⏳ **type 분류 부재** — 모든 결함 `type="anomaly"`(기획서 §9.4 후속).
- ⏳ **few-shot(정상 소량)** — Phase 1은 data-rich 전제. few-shot은 의도적 보류(§F 확장 seam만).
- ⏳ **다해상도/타일 추론** — 현재 단일 정사각 입력. 초고해상도 타일링은 후속.
- 측정 정밀도: `measure_mask` length는 공분산 등가타원 근사(cv2 유무 의존).

---

## 10. 확장 가이드 (자유도·확장성)

raw 코어를 소유하므로 다음을 코드로 직접 제어한다(외부 계약 §4·§7 유지하며 내부 확장):

- **손실/백본 실험** — `efficientad/model.py`에서 손실 항·PDN 변형을 직접 수정.
- **새 파라미터** — `parameters()`에 `ModelParameter`(scope live/train/reload) 추가 → UI 자동 노출.
  새 train 키는 `runtime_settings.TRAIN_KEYS`, 재로딩 키는 `RELOAD_KEYS`에 등록.
- **결함 type 분류** — `detect()` 측정 직후 분류 훅을 끼우고 `Defect.type` 채움(기획서 §9.4).
- **멀티품목 라우팅** — `object_id`로 `.pt` N개 중 선택하는 레이어(가용성 게이트 위).
- **확장성 체크리스트**: `DetectResponse`/`Defect.type`은 추가만(제거 금지) · `mask_source`로 전략 추적 ·
  torch 코드는 지연 import 유지(dev 크래시 금지) · 무거운 로드는 캐시 · **공유 헬퍼는 `common.py` 경유**.

---

## 11. 검증 방법

- **학습**: `python -m scripts.train_efficientad --normal-dir <train/good> --normal-test-dir <validation/good>
  --out models/<품목>.pt [--teacher-dir <pretrained_teacher_dir>]`.
- **추론 활성화**: `export EFFICIENTAD_MODEL_PATH=$(pwd)/models/<품목>.pt` (또는 ⚙ 재로딩 설정 UI).
- **API**: `GET /api/detect/models` → `efficient_ad` `available:true`.
- **UI**: 검출 드롭다운 `EfficientAD` → "확정 & 검사" → 히트맵 + 측정표 + 진단 줄(`판정원천: calibrated-threshold`).
- **"빨간데 0건" 진단**: `이상 0px(전체)`=모델 정상판정 / `ROI안 0px`=ROI 밖 / `통과 0`=최소크기 컷.
- **teacher 비트 일치(권장)**: teacher는 고정 가중치라 동일 입력에 대해 참조(anomalib) ↔ 우리 teacher 출력이
  부동소수점 오차 내 일치해야 한다 → 아키텍처·로딩 정확성을 학습 노이즈와 분리해 검증(GPU PC).
- **dev 단위테스트**: `backend/tests/test_detection.py`
  (`test_efficientad_unavailable_reason_branches`, `_falls_back_to_mock_in_dev`, `_exposes_scoped_params`,
  `_package_imports_without_torch`, `test_shared_helpers_promoted_to_common`).

---

## 12. 파일·심볼 인덱스

| 파일 | 핵심 심볼 |
|---|---|
| `backend/app/services/detection/efficientad/model.py` | `EfficientAdNet`, `SmallPDN`/`MediumPDN`, `_AutoEncoder`, `imagenet_norm_batch`, `reduce_tensor_elems`, `compute_losses`, `get_maps` |
| `backend/app/services/detection/efficientad/io.py` | `save_efficientad`, `load_efficientad`, `read_meta`, `FORMAT` |
| `backend/app/services/detection/efficientad/train.py` | `train_efficientad`, `resolve_teacher_state_dict`, `_teacher_channel_mean_std`, `_map_norm_quantiles` |
| `backend/app/services/detection/efficientad_model.py` | `EfficientAdDetection`, `efficientad_unavailable_reason`, `_get_model`, `_to_input_tensor`, `_device`, `_INFERENCER_CACHE` |
| `backend/app/services/detection/common.py` | `measure_components`, `normalize_for_display`, `connected_components` |
| `backend/scripts/train_efficientad.py` | `main`(raw 학습 CLI) |
| `backend/app/services/detection/base.py` | `DetectionModel`(ABC) |
| `backend/app/services/detection/registry.py` | `_MODELS`, `DEFAULT_MODEL="efficient_ad"` |
| `backend/app/services/runtime_settings.py` | `get`, `RELOAD_KEYS`, `TRAIN_KEYS`, `flush_caches` |
| `backend/app/schemas.py` | `DetectResponse`, `DetectDiagnostics`, `ModelParameter`(scope live/reload/train), `Defect` |

*근거: 소스코드 기반 분석. 설계 의도·학습 제약은 `docs/기획서.md` §9.2/§9.6, 재구성 이력은 `docs/EfficientAD-raw재구성-요구사항.md`.*
