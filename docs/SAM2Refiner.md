# SAM2Refiner — 기능·구현 명세 (재구성 핸드오프)

> 목적: 현재 구현된 **SAM2Refiner**(`backend/app/services/segmentation/sam2refiner_model.py`)이
> **무엇을 제공하는지 / 어떻게 만들어졌는지(라이브러리·알고리즘) / 어디에 끼워져 있는지**를 한 문서로
> 정리한다. 이 문서를 기준으로 **raw code 기반 재구성(자유도·확장성 강화)** 을 진행한다.
> 코드 근거 위치는 `파일:심볼` 형태로 표기한다.
>
> 정책 변경(이번 작업): 단독 **SAM2**·**SAM2Refiner(룰베이스)**·**SAM3**·**EdgeSAM** 드롭다운 모델은
> 제거됐다. 현재 세그멘테이션 실엔진은 **SAM2Refiner 하나**이며(+ 폴백용 mock), SAM2는
> 이 모델의 "1단계 분할 백본"으로만 남는다.
>
> 🔭 **진짜 SAM2Refiner(Alibaba, ICCV 2025) 재구성 진행 중** — §1~9는 현재의 SAMRefiner *substitute*
> 구현을 설명한다. 진짜 논문 알고리즘(학습형 LA/PR/MR)을 raw torch로 재구현·직접 학습하는 작업은
> **§13(Phase 1: MR)** 에 정리했다. 정밀화는 이제 **학습형 → SAMRefiner → 룰베이스**의 3단 폴백 레인이다.

---

## 1. 한 줄 정의 / 역할

**SAM2로 거친(coarse) 마스크를 얻은 뒤, SAMRefiner(ICLR 2025)로 각 마스크 경계를 딥러닝
정밀화하는 2단계 자동 분할 엔진.** 검사 이미지를 부품/배경 영역으로 자동 분할해 ROI 후보를
만들고, SAM2의 256×256 보간으로 뭉개진 경계를 실제 에지에 맞춰 정교하게 다듬는다.

- **상태**: `status="implemented"`, `id="sam2_refiner"`, `label="SAM2Refiner"`.
- **배경**: 진짜 **SAM2Refiner(Alibaba, ICCV 2025)** 는 소스 비공개라, **동일 목적의 공개 오픈소스
  SAMRefiner**(linyq2117/samrefiner, SAM v1/HQ-SAM 가이드, training-free)를 substitute로 사용한다.
  추후 Alibaba 코드 공개 시 정밀화 레인만 교체하면 된다.
- **자기-강등(self-degrade)**: SAMRefiner/체크포인트가 없으면 **추가 모델 없이 동작하는 룰베이스
  (OpenCV 가이디드 필터) 정밀화로 자동 폴백**해 항상 결과를 낸다(크래시·빈 결과 없음).

---

## 2. 제공 기능 (Capabilities)

| 기능 | 설명 | 근거 |
|---|---|---|
| **자동 다중영역 분할** | SAM2 자동 마스크 생성기로 프롬프트 없이 이미지 전체를 영역으로 분할 | `generate_sam2_masks` |
| **딥러닝 경계 정밀화** | 거친 마스크를 SAM v1/HQ-SAM 백본 특징 + 측지선 거리로 정교화(training-free) | `run_samrefiner` |
| **룰베이스 폴백 정밀화** | SAMRefiner 미설치/오류 시 OpenCV 가이디드 필터로 에지 스냅 | `refine_mask_edges` |
| **레인 표면화** | 실제 적용된 정밀화(딥러닝/폴백)를 채팅 note에 한 줄로 노출 | `refinement_note` |
| **룰 vs 딥러닝 IoU 비교** | 딥러닝 적용 시 같은 SAM2 마스크의 룰베이스 결과와 영역별 IoU·픽셀차 비교 리포트 | `comparison_report`, `_compare_lanes` |
| **초고해상도 안전 처리** | 추론 전 다운스케일(SAM2_MAX_SIDE) + CUDA OOM 재시도 | `generate_sam2_masks` |
| **원본 좌표 복원** | 추론 좌표 폴리곤을 원본 픽셀로 역스케일해 SegmentRegion 생성 | `_segment_from_polygon` |
| **라이브/재로딩 파라미터** | 격자밀도·정밀화 강도 등은 요청마다, 체크포인트·디바이스는 재적재 | `parameters()` |
| **Graceful degradation** | SAM2 미설치/추론 실패 시 mock 분할 자동 폴백 | `run_segmentation` |

---

## 3. 사용 라이브러리 / 의존성 (어떻게 개발했나)

| 라이브러리 | 용도 | 필수성 |
|---|---|---|
| **torch** | SAM2/SAM v1 추론, 텐서 연산, 디바이스(cuda/cpu), CUDA OOM 처리 | **필수**(없으면 미가용) |
| **sam2** (facebookresearch) | `build_sam2`, `SAM2AutomaticMaskGenerator` — 1단계 자동 분할 | **필수**(없으면 미가용) |
| **segment_anything** (SAM v1) | SAMRefiner 가이드 백본(`sam_model_registry[vit_h/l/b]`) | 선택(딥러닝 정밀화에 필요) |
| **sam_refiner** (linyq2117/samrefiner 클론) | `sam_refiner()` — 딥러닝 경계 정밀화 본체 | 선택(없으면 룰 폴백) |
| **FastGeodis** | SAMRefiner 내부 측지선 거리 맵 | 선택(SAMRefiner 의존) |
| **scipy** | SAMRefiner 내부 연산 | 선택(SAMRefiner 의존) |
| **opencv**(+ `cv2.ximgproc` contrib) | 룰베이스 폴백 정밀화(가이디드 필터·모폴로지) | 선택(없으면 정밀화 생략) |
| **numpy** | 마스크 불리언 연산, IoU 비교, 좌표 변환 | 필수(공통) |
| **Pillow(PIL)** | 이미지 변환·다운스케일·임시 PNG 저장 | 필수(공통) |

**SAM2 기본값**: cfg `configs/sam2.1/sam2.1_hiera_l.yaml`, `SAM2_MAX_SIDE=2048`.
**SAMRefiner 기본값**: `SAMREFINER_MODEL_TYPE=vit_h`, `iters=5`, `strength=30`, `gamma=4.0`.
모델은 `_GENERATOR_CACHE`(SAM2)·`_SAM_CACHE`(SAM v1)로 1회 로드 후 캐시.

> 설치(개념): `pip install torch` + SAM2(저장소) + 체크포인트, 선택적으로
> `segment_anything` + `sam_refiner`(클론) + `FastGeodis scipy` + SAM v1 체크포인트(sam_vit_h_4b8939.pth).
> 미설치 시 단계적으로 폴백한다(§8).

---

## 4. 아키텍처 / 통합 지점

SAM2Refiner은 **교체형 세그멘테이션 레지스트리**의 한 구현체다. SAM2 추론은 공용 백본
헬퍼를 재사용하고, 정밀화만 자체 레인(딥러닝/룰 폴백)으로 갖는다.

```
SegmentationModel(ABC)                     ← base.py: is_available/segment/parameters/refinement_note/comparison_report/info
   └ SAM2RefinerSegmentation             ← sam2refiner_model.py (본 문서 대상)
        ├─(1단계 분할) sam2_model.py        ← SAM2 백본(공용): generate_sam2_masks/sam2_available/sam2_param_specs/_segment_from_polygon
        └─(2단계 정밀화) samrefiner.py       ← run_samrefiner/samrefiner_available  (없으면 measurements.refine_mask_edges 폴백)
registry.py  _MODELS = [SAM2RefinerDL, Mock]   ← 등록(현재 실엔진은 DL 하나 + mock)
__init__.py  run_segmentation()            ← 오케스트레이터: 가용성 검사 → segment() → 실패/미가용 시 mock 폴백
```

**계약(반드시 지킬 것)** — 재구성 시 이 인터페이스를 깨면 레지스트리/오케스트레이터/프런트가 모두 영향:

- `SegmentationModel`를 상속하고 `id="sam2_refiner"`, `label`, `status`, `is_available()`, `segment()` 구현.
- `segment(image, max_regions, params) -> list[SegmentRegion]` 시그니처 유지. 반환의
  `note/model/model_label/fallback`은 **오케스트레이터(`run_segmentation`)가 채우므로** 엔진은 마스크만 만든다.
- `parameters()`가 `ModelParameter` 리스트를 반환 → 프런트가 **자동으로 UI 컨트롤 렌더**(단일 소스 스키마).
- `refinement_note()`/`comparison_report()`로 "실제 적용된 레인"과 진단을 채팅에 표면화(선택 오버라이드).
- 미가용 사유는 `unavailable_reason()`로 문자열 표면화(드롭다운 표시).

**재사용 헬퍼**(중복 구현 금지, 재구성에서도 그대로 쓸 것):

| 심볼 | 출처 | 역할 |
|---|---|---|
| `generate_sam2_masks` | `sam2_model.py` | SAM2 자동 분할 + 다운스케일/OOM 재시도/배경 제외/상위 N 선택(공용 백본) |
| `sam2_available`/`sam2_unavailable_reason` | `sam2_model.py` | SAM2 가용성 게이트(패키지+체크포인트) |
| `sam2_param_specs` | `sam2_model.py` | SAM2 분할 라이브/재로딩 파라미터 스키마(공용) |
| `_segment_from_polygon` | `sam2_model.py` | 추론 좌표 폴리곤 → 원본 픽셀 `SegmentRegion` 복원 |
| `run_samrefiner`/`samrefiner_available` | `samrefiner.py` | SAMRefiner 딥러닝 정밀화 + 가용성 게이트 |
| `refine_mask_edges` | `measurements.py` | 룰베이스(가이디드 필터/모폴로지) 폴백 정밀화 |
| `mask_to_polygon` | `measurements.py` | bool 마스크 → 폴리곤 윤곽(최대 N점) |
| `guided_param_specs` | `sam2refiner_model.py` | 룰 폴백 정밀화 파라미터(딥러닝 파일로 이동·동거) |
| `pget` | `model_params.py` | `params`에서 타입 변환·기본값 폴백 |
| `runtime_settings.get` | `runtime_settings.py` | override(파일) > env > 기본값 |

---

## 5. 추론 파이프라인 (단계별, `segment()` 기준)

입력 `image: PIL.Image`, `max_regions: int`, `params: dict|None` → 출력 `list[SegmentRegion]`.

1. **1단계 — SAM2 분할** — `generate_sam2_masks(image, max_regions, params)`:
   - 다운스케일(`max_side`, 기본 2048) → `SAM2AutomaticMaskGenerator.generate(arr)`.
   - CUDA OOM이면 `empty_cache()` 후 절반 크기로 1회 재시도.
   - 거의 전체를 덮는 배경 마스크(≥0.9·총픽셀) 제외 → 면적 상위 `max_regions`개 선택.
   - 반환 `(masks, infer_arr, inv_scale, orig_w, orig_h)` — `infer_arr`는 정밀화 guide 이미지(마스크와 동일 좌표계).
   - `init = [m["segmentation"] → bool]`.
2. **2단계 — 정밀화 레인 선택** (`samrefiner_available()` 기준):
   - **딥러닝**: `refined = run_samrefiner(infer_arr, init, iters, strength, gamma)`.
     `_last_refinement="SAMRefiner 딥러닝 정밀화 적용"`, `_last_comparison=_compare_lanes(init, refined, infer_arr)`.
   - **런타임 오류**: 예외 시 룰베이스(`refine_mask_edges`)로 폴백(원인은 서버 로그).
   - **미설치**: 곧장 룰베이스(`refine_mask_edges(m, infer_arr, radius, eps)`)로 폴백.
3. **폴리곤화** — 각 `refined` 마스크 → `mask_to_polygon`(≥3점만 채택).
4. **원본 좌표 복원·패키징** — `_segment_from_polygon(poly, inv, orig_w, orig_h, idx, color)` →
   `SegmentRegion(id, name="", is_roi=True, points, color)` 리스트.

`run_segmentation`(오케스트레이터)이 결과에 `note`(레인·IoU 리포트 포함)·`model`·`fallback`을 채워 응답한다.

> **SAMRefiner 입출력 우회**: `sam_refiner`는 `image_path`(파일)를 받으므로 `infer_arr`를 임시 PNG로
> 저장해 넘기고(끝나면 삭제), 반환 튜플 `(refined, iou, masks)`의 `[0]`을 사용한다(`run_samrefiner`).

---

## 6. 파라미터 레퍼런스 (`parameters()`)

`parameters()` = `sam2_param_specs()` + `_samrefiner_param_specs()` + `guided_param_specs()` (총 17개).

**라이브(scope=live, 요청마다 즉시·서버 무상태)** — `POST /api/segment`의 `params`(JSON)로 전달.

| id | 그룹 | 기본 | 의미 / 기대효과 |
|---|---|---|---|
| `max_side` | SAM2 | 2048 | 추론 전 긴 변 다운스케일(0=끔). ↑정밀·느림/↓빠름·뭉개짐 |
| `points_per_side` | SAM2 | 32 | 격자 점 밀도. ↑작은 영역多·느림/↓큰 영역·빠름 |
| `pred_iou_thresh` | SAM2 | 0.88 | 마스크 품질 하한. ↑확실한 것만/↓많이 검출(오탐↑) |
| `stability_score_thresh` | SAM2 | 0.95 | 경계 안정도 하한 |
| `min_mask_region_area` | SAM2 | 0 | 작은 영역/구멍 제거(0=끔) |
| `iters` | 정밀화(딥러닝) | 5 | SAMRefiner 반복. ↑정교·느림/↓빠름 |
| `strength` | 정밀화(딥러닝) | 30 | 측지선 가이드 강도. ↑강하게 에지로(과교정 위험) |
| `gamma` | 정밀화(딥러닝) | 4.0 | 측지선 감마. ↑날카로운 경계/↓부드러움 |
| `guided_radius` | 정밀화(룰 폴백) | 8 | 가이디드 필터 반경(폴백 시) |
| `guided_eps` | 정밀화(룰 폴백) | 0.001 | 가이디드 필터 평활 강도(폴백 시) |

**재로딩(scope=reload, 적용 시 캐시 플러시·파일 저장)** — `POST /api/settings`.

| id | 기본 | 의미 |
|---|---|---|
| `SAM2_CHECKPOINT` | "" | SAM2 체크포인트(.pt) 경로(필수) |
| `SAM2_MODEL_CFG` | "" | 모델 config(빈 값=기본 hiera_l) |
| `SAM2_DEVICE` | "" | cuda/cpu/자동 |
| `SAMREFINER_SAM_CHECKPOINT` | "" | SAM v1 체크포인트(.pth) — 없으면 룰 폴백 |
| `SAMREFINER_MODEL_TYPE` | vit_h | SAM v1 백본(체크포인트와 일치) |
| `SAMREFINER_DEVICE` | "" | 빈 값=SAM2_DEVICE 따름 |
| `SAMREFINER_USE_HQ` | false | HQ-SAM 사용(timm==0.6.13 필요) |

> 재로딩 키는 `runtime_settings.RELOAD_KEYS`에 포함되어야 `/api/settings`가 수용한다.
> SAM2 생성기·SAM v1 모델 캐시는 키 변경 시 다음 추론에 재적재된다.

---

## 7. 데이터 계약 (스키마)

```python
SegmentRegion:
  id: int                 # 1,2,3…
  name: str = ""          # 사용자 지정(초기 빈 값)
  is_roi: bool = True     # ROI / Background
  points: list[Point]     # 영역 윤곽(원본 픽셀 좌표)
  color: str              # 표시 색(PALETTE 순환)

SegmentResponse:          # run_segmentation이 패키징(엔진은 segments만 생성)
  segments: list[SegmentRegion]
  note: str               # 레인·IoU 리포트 포함(refinement_note/comparison_report 반영)
  model: str = "mock"     # 실제 사용 모델 id("sam2_refiner")
  model_label: str
  fallback: bool          # SAM2 미가용/실패로 mock 대체 시 True
```

**폴백 의미론**(재구성 후에도 유지):
- **실엔진 실행** ⟺ `fallback==False` ∧ `model=="sam2_refiner"`.
- **딥러닝 정밀화 실제 적용** ⟺ `refinement_note()`가 "SAMRefiner 딥러닝 정밀화 적용" ∧ `comparison_report()≠None`.
- SAM2 미설치·예외면 `run_segmentation`이 mock으로 대체하고 `note`에 사유 표기.

---

## 8. 가용성 게이트 & 폴백 (2단계)

이 모델은 **두 단계의 독립 게이트**를 가진다 — 선택 가능 여부(SAM2)와 정밀화 품질(SAMRefiner)을 분리.

1. **선택 가능 게이트 = SAM2 기준**: `is_available() == sam2_available()` →
   `torch 미설치` → `sam2 패키지 미설치` → `SAM2_CHECKPOINT 미설정` → `체크포인트 파일 없음` → None(가용).
   SAM2가 안 되면 상위에서 **mock 분할로 폴백**.
2. **정밀화 레인 게이트 = SAMRefiner 기준**: `samrefiner_available()` →
   `torch`+`segment_anything`+`sam_refiner` import + SAM v1 체크포인트 존재. 하나라도 없으면
   **룰베이스(OpenCV) 정밀화로 self-degrade**(미가용이 아니라 품질만 낮아짐).
   - 룰베이스도 `cv2`가 없으면(개발 컨테이너) `refine_mask_edges`가 입력 마스크를 그대로 반환(정밀화 생략).

> 즉, "SAM2 됨 + SAMRefiner 안 됨"이면 **선택은 되고 룰베이스로 동작**한다. 이 동작이
> 사용자에게 보이도록 `refinement_note()`가 적용 레인을 채팅에 명시한다.

---

## 9. 현재 한계 (재구성 동기)

1. **substitute 정밀화** — 진짜 SAM2Refiner(Alibaba)가 아니라 SAMRefiner(공개)를 쓴다. 알고리즘이 다르고
   원논문 성능과 동일하지 않을 수 있다.
2. **파일 I/O 우회** — `sam_refiner`가 `image_path`를 받아 매 호출 임시 PNG 저장/삭제. 디스크 I/O 오버헤드.
3. **SAM v1 별도 적재** — 정밀화에 SAM v1(vit_h)을 따로 올려 메모리·시간 비용이 SAM2 단독보다 크다.
4. **training-free** — 품목별 학습/적응이 없다(few-shot·도메인 적응 미지원).
5. **레인 분기 하드코딩** — 딥러닝/룰의 2분기만. 다른 정밀화기(예: HQ-SAM 단독, 학습형) 끼우기 어렵다.
6. **거친 마스크 의존** — SAM2가 영역 자체를 놓치면 정밀화로 복구 불가(1단계 품질이 상한).

> 재구성 1순위: **정밀화 레인의 plugin화**(substitute 교체·다중 정밀화기), **파일 I/O 제거(메모리 직결)**,
> **진짜 SAM2Refiner 공개 시 교체 경로** 확보.

---

## 10. 재구성 가이드 — raw code 기반(자유도·확장성)

목표: 현 2단계 엔진을 **모듈 분해**해 (a) 분할 백본/정밀화기/후처리를 독립 교체 가능하게 하고,
(b) substitute(SAMRefiner)를 진짜 SAM2Refiner나 자체 구현으로 점진 교체한다.
**외부 계약(§4·§7)은 유지**하고 내부만 raw하게 재설계.

### 10.1 권장 모듈 분해 (엔진 내부)

```
sam2refiner_dl/
  backbone.py     # SAM2 분할(거친 마스크) — generate_sam2_masks를 raw 래핑, 마스크/guide/좌표 노출
  refiner_base.py # Refiner 인터페이스: refine(infer_arr, masks, params) -> masks (전략 plugin)
  refiner_samrefiner.py   # SAMRefiner 래퍼(현재 substitute)
  refiner_rule.py         # OpenCV 가이디드 필터(현재 폴백)
  refiner_alibaba.py      # (예정) 진짜 SAM2Refiner 공개 시
  engine.py       # SAM2RefinerSegmentation: 백본+선택된 refiner 조립 + SegmentRegion 패키징(계약 유지)
```

각 정밀화기를 **전략(plugin) 인터페이스**로 두면 `params`로 런타임 선택 가능(예:
`refine_mode = samrefiner|rule|hqsam|alibaba`). 새 정밀화기 = 클래스 하나 추가 + `parameters()`에 토글.

### 10.2 업그레이드 로드맵 (난이도순)

1. **정밀화기 전략화** — 현 if/else 2분기를 `refine_mode` 파라미터 + 레지스트리로(저난이도, 즉효).
2. **파일 I/O 제거** — `sam_refiner`를 포크/패치해 ndarray 직접 입력(임시 PNG 제거) → 속도·동시성 개선.
3. **HQ-SAM 단독 레인** — SAM v1 대신 HQ-SAM 백본 옵션을 독립 정밀화기로.
4. **다중 정밀화 융합** — 룰+딥러닝 결과를 IoU/신뢰도로 영역별 선택(현재는 택일).
5. **진짜 SAM2Refiner** — Alibaba 코드 공개 시 `refiner_alibaba.py`로 교체(인터페이스 동일).
6. **few-shot 적응** — 정상 샘플 몇 장으로 정밀화 파라미터/프롬프트 보정.

### 10.3 확장성 체크리스트 (재구성 시)

- [ ] `parameters()`에 새 정밀화기 토글을 `ModelParameter`로 노출 → UI 자동 반영(코드 외 수정 0).
- [ ] 새 재로딩 키는 `runtime_settings.RELOAD_KEYS`에 추가하고 캐시 플러시 대상에 등록.
- [ ] `SegmentRegion`/`SegmentResponse` 필드는 추가만(기존 제거 금지) — 프런트 호환.
- [ ] `refinement_note()`로 적용 레인을 항상 표면화(딥러닝/룰/substitute 종류 구분).
- [ ] dev(미설치) 환경에서 **import만으로 크래시 금지**(지연 import 유지) — 테스트가 이를 검증.
- [ ] SAM2 생성기·SAM 모델은 캐시(`_GENERATOR_CACHE`/`_SAM_CACHE` 패턴) — 매 요청 재로딩 금지.
- [ ] SAM2 백본 헬퍼(`sam2_model.py`)는 공용 인프라 — 분할 로직 중복 구현 금지.

---

## 11. 검증 방법

- **스크립트**: `python -m scripts.compare_refiners <품목이미지> [--max-regions 10]`
  → `정밀화 레인` 출력 + (딥러닝 적용 시) 룰 vs 딥러닝 IoU 비교로 폴백 여부 판정(`scripts/compare_refiners.py`).
- **벤치마크**: `python -m scripts.bench_segment <이미지> --model sam2_refiner`(추론 시간·메모리).
- **API**: `GET /api/segment/models` → `sam2_refiner` `available` 여부 + `unavailable_reason`.
- **UI**: 세그 드롭다운 `SAM2Refiner` 선택 → ⚙ 파라미터 조정 → 분할 → 채팅 note의
  정밀화 레인/IoU 비교 확인. (또는 채팅 "딥러닝 리파이너로 분할")
- **dev 단위테스트**: `backend/tests/test_segmentation.py`의
  `test_dl_model_registered`/`test_dl_model_falls_back_to_mock_in_dev`/`test_dl_refinement_note_reports_fallback_in_dev`/`test_compare_lanes_formats_iou_report` 등(등록·게이팅·폴백·IoU 리포트).

---

## 12. 파일·심볼 인덱스

| 파일 | 핵심 심볼 |
|---|---|
| `backend/app/services/segmentation/sam2refiner_model.py` | `SAM2RefinerSegmentation`, `_samrefiner_param_specs`, `guided_param_specs`, `_compare_lanes` |
| `backend/app/services/segmentation/sam2_model.py` | **SAM2 백본(공용)**: `generate_sam2_masks`, `sam2_available`, `sam2_unavailable_reason`, `sam2_param_specs`, `_segment_from_polygon`, `_get_generator`, `_GENERATOR_CACHE` |
| `backend/app/services/segmentation/samrefiner.py` | `run_samrefiner`, `samrefiner_available`, `_get_sam_model`, `_SAM_CACHE` |
| `backend/app/services/segmentation/base.py` | `SegmentationModel`(ABC), `PALETTE` |
| `backend/app/services/segmentation/registry.py` | `_MODELS`, `get_model`, `DEFAULT_MODEL="sam2_refiner"` |
| `backend/app/services/segmentation/__init__.py` | `run_segmentation`, `_mock_fallback` |
| `backend/app/services/segmentation/commands.py` | `parse_segment_command`, `_MODEL_KEYWORDS` |
| `backend/app/services/measurements.py` | `refine_mask_edges`(룰 폴백), `mask_to_polygon`, `measure_mask` |
| `backend/app/services/model_params.py` | `pget` |
| `backend/app/services/runtime_settings.py` | `get`, `RELOAD_KEYS` |
| `backend/app/schemas.py` | `SegmentRegion`, `SegmentResponse`, `ModelParameter`, `Point` |
| `backend/scripts/compare_refiners.py` | 룰 vs 딥러닝 정밀화 작동 검증 |
| `backend/scripts/bench_segment.py` | 분할 성능 벤치마크 |

*근거: 소스코드 기반 분석. 원 설계 의도는 `docs/기획서.md`의 세그멘테이션 절, ROI 원칙은 §9.2 참고.*

---

## 13. 진짜 SAM2Refiner 재구성 (학습형) — Phase 1: MR

> 논문: **"Towards Fine-grained Interactive Segmentation in Images and Videos"** (Yao et al.,
> Alibaba Tongyi Lab, **ICCV 2025**, arXiv **2502.09660**). 공식 코드·가중치 **비공개** →
> 논문 + **HQ-SAM**(SysCV/sam-hq) 참조로 raw torch 재구현하고 **직접 학습**한다.

### 13.1 진짜 모델 구조 (FROZEN SAM2 + 학습 3모듈)

SAM2 파라미터를 **동결**하고 그 위에 학습 모듈을 얹어, (clicks/box/**coarse-mask**) 프롬프트로
**1024² fine 마스크**를 만드는 **interactive·학습형** 모델(현재 substitute의 training-free 후처리와 다름).

- **LA (Localization Augment)** [Phase 2]: 입력 2×2 4분할→업샘플→원본과 배치로 SAM2 encoder→
  global(F1)/local(F2..F5) 분리, multi-granularity avg pool(RF 2/4/8)→global-local cross-attn으로 정밀화.
- **PR (Prompt Retargeting)** [Phase 3]: 변형 RFB(1×n+n×1, n=3/5/7)→3채널 dense prompt map(±click/mask)→
  dense prompt encoder→retargeting(self/cross-attn) 으로 프롬프트 민감도 강화.
- **MR (Mask Refinement)** [**Phase 1 ✓**]: object embedding + SAM2 multi-scale(256/128/64)를 UNet 융합→
  transposed conv ×2→1024² mask→입력 저수준 feature 가산→conv→최종 분할맵.
- **학습**: BCE+Dice + 3 decoder block **중간 supervision**. `L = (BCE+Dice)_final + 0.3·Σ(BCE+Dice)_i`.

**Ablation(평균 mIoU/mBIoU)**: SAM2 78.5/71.5 → LA만 85.0/67.4 → **LA+MR 92.7/88.3** → 전체 93.1/88.9.
→ MR이 경계(mBIoU) 최대 기여. 우리 자동-마스크 정제엔 **MR이 가장 직접 유효**라 Phase 1로 선정.

### 13.2 단계 계획 (A — 단계적, 최종 joint = 논문 완전 재현)

`Phase 1(MR)` → `Phase 2(LA, +MR)` → `Phase 3(PR)` → `Phase 4(LA+PR+MR joint, 논문 20ep)`. 각 단계
독립 학습·검증(ablation 수치 재현)으로 구현 정합성을 수치로 확인하며 올라간다. 최종 도착지는 논문 전체 모델.

### 13.3 코드 구조 (신규 `sam2refiner_net/`)

| 파일 | 역할 |
|---|---|
| `sam2refiner_net/io.py` | 단일 `.pt`(학습 모듈만) 저장/로드 + **dev-safe 게이트** `trained_unavailable_reason()`(torch import 없이) |
| `sam2refiner_net/sam2_features.py` | FROZEN SAM2 래퍼: `set_image`(multi-scale feature 캐시)·`decode_with_mask`(coarse-mask 프롬프트→object embedding) ★SAM2 버전별 검증 |
| `sam2refiner_net/modules.py` | `MaskRefinement`(UNet, 중간 supervision) ✓ · `RFB` · `LocalizationAugment`/`PromptRetargeting`(Phase 2/3 골격) |
| `sam2refiner_net/net.py` | `SAM2RefinerNet`: SAM2(frozen)+활성 모듈 조립, `refine(rgb, coarse_mask)`→1024² 로짓, 학습 모듈만 state_dict |
| `sam2refiner_net/infer.py` | `run_trained_sam2refiner(infer_arr, init_masks)` 통합 contract(infer 해상도 bool, 같은 순서/개수) + `_NET_CACHE` |
| `sam2refiner_net/train.py` | HQSeg-44K 사전학습→자체 품목 파인튜닝, coarse-mask 합성, BCE+Dice+중간 supervision |
| `backend/scripts/train_sam2refiner.py` | 학습 CLI(`--image-dir/--mask-dir/--out/--init-from`) |
| `backend/scripts/verify_sam2refiner.py` | 게이트·forward shape·소규모 오버핏 검증(dev는 게이트만) |

**통합**: `sam2refiner_model.segment()`가 정밀화를 **3단 레인**으로 선택 —
학습형(`trained_available()`) → SAMRefiner(`samrefiner_available()`) → 룰베이스(`refine_mask_edges`).
상위 레인 미설치/오류 시 다음으로 self-degrade. 현 자동 N-ROI 워크플로우·좌표계 그대로 유지.

**재로딩 키**(UI ⚙ 파라미터 / `/api/settings`): `SAM2REFINER_TRAINED_CHECKPOINT`(학습 .pt 경로),
`SAM2REFINER_TRAINED_DEVICE`. `runtime_settings.RELOAD_KEYS`+`flush_caches()` 등록(설정 시 캐시 재적재).

### 13.4 학습·데이터 절차 (GPU PC) — HQSeg-44K로 학습 → 제품 zero-shot (경로 B, 확정)

> **진행 방침(확정)**: 논문 그대로 **HQSeg-44K(정밀 GT)로 학습 → 제품 이미지에 zero-shot 적용**한다.
> 제품별 GT가 필요 없다(제품 GT를 "아쉽게" 만들면 정밀화기도 아쉬워지는 순환을 우회). 데이터 준비·학습은
> §13.6 참고. 아래 1~5는 **임의의 (이미지, 정밀 마스크) 폴더**로 학습하는 일반 절차다(자체 품목 학습도 동일 틀).

1. **데이터 준비** — 품목 이미지 폴더 + **GT 마스크 폴더**(같은 파일명 stem):
   - GT 마스크 = 정제 목표가 되는 **정확한 객체/ROI 경계**(흰=객체 255, 검=배경 0). 1채널 PNG 권장.
   - 예: `datasets/item/images/part001.png` ↔ `datasets/item/masks/part001.png`
   - coarse 프롬프트는 **학습 중 GT를 자동 열화해 합성**하므로 별도 준비 불필요(`train._synth_coarse`).
   - **GT 마스크 제작** — GT는 자동분할보다 **정밀**해야 한다(거친 마스크를 베끼면 무의미). `annotate_masks.py`로
     SAM2 인터랙티브(박스/클릭) 마스크를 만들고 필요시 편집기로 보정한다:
     ```
     # 단일 박스       : python -m scripts.annotate_masks --image a.png --box "x,y,w,h" --out-dir datasets/item/masks
     # 폴더 일괄 박스   : python -m scripts.annotate_masks --image-dir <imgs> --box "x,y,w,h" --out-dir datasets/item/masks  (객체 위치 일정할 때 빠름)
     # 폴더 클릭(GUI)   : python -m scripts.annotate_masks --image-dir <imgs> --out-dir datasets/item/masks
     ```
     `--box "x,y,w,h"` = 좌상단(x,y)에서 너비 w·높이 h 사각형(객체를 넉넉히 감싸면 SAM2가 내부 경계를 찾음).
     출력: `out-dir/<stem>.png`(0/255) + `out-dir/preview/<stem>.png`(경계 오버레이 확인용).
2. **소규모 학습(파이프라인 검증)** — 몇 장만으로 loss 수렴 확인:
   ```
   python -m scripts.train_sam2refiner \
     --image-dir datasets/item/images --mask-dir datasets/item/masks \
     --out models/sam2refiner_item.pt --epochs 5 --max-pairs 20
   ```
3. **본 학습** — `--max-pairs` 제거 + `--epochs` 늘려 전체 품목으로.
4. **적용** — UI ⚙ 파라미터 "학습형 SAM2Refiner(재로딩)"에서 `SAM2REFINER_TRAINED_CHECKPOINT`를
   `models/sam2refiner_item.pt`로 설정(또는 env) → 검출 시 학습형 레인 자동 사용(SAMRefiner/룰보다 우선).
5. **검증** — `python -m scripts.verify_sam2refiner --image a.png --mask a_gt.png`(오버핏 손실 감소).

### 13.5 현재 상태 / 남은 일

- ✅ Phase 1 스캐폴드(io/sam2_features/modules-MR/net/infer/train) + 3단 폴백 통합 + 재로딩 키 + dev 테스트.
- ✅ **GPU PC 검증 완료**(`--smoke`): SAM2 feature 연결 정상(feat64=256/feat256=32/feat128=64 → MR 1024²).
- ✅ **프롬프트 조건화 수정**: MR이 SAM2 prompt-조건화 마스크를 입력으로 받아 마스크별로 다르게 정제.
- ✅ **학습 경로 = 경로 B 확정**: HQSeg-44K 학습 → 제품 zero-shot(제품 GT 불필요).
- ⏳ **HQSeg-44K 준비 → 학습**(진행 중, §13.6).
- ⏳ Phase 2(LA)·Phase 3(PR)·Phase 4(joint) 순차 진행 → 논문 완전 재현.

### 13.6 HQSeg-44K 준비 → 학습 (경로 B, 진행 중)

논문은 **HQSeg-44K**(DIS5K/ThinObject5K/FSS-1000/ECSSD/MSRA-10K/COIFT·HRSOD 조립, ~44k 이미지·정밀 GT)로
학습한다. 이 정밀 GT가 정밀화기 품질의 핵심이라, 제품별 학습 없이 **zero-shot**으로 일반화된다.

절차:
1. **다운로드**(GPU PC) — HF `sam-hq-team/sam-hq-training`의 `data/`(DIS5K.zip·cascade_psp.zip·
   thin_object_detection.zip, ~7.3GB). `hf download sam-hq-team/sam-hq-training --include "data/*.zip"
   --local-dir datasets/HQSeg44K_raw` → 압축 해제. 데이터셋마다 폴더 규칙이 다름(DIS5K=im/gt,
   ThinObject5K=images_train/masks_train, HRSOD=images/masks_max255, cascade_psp=평면 jpg+png …).
2. **정리(prepare)** — 폴더 규칙 차이·데이터셋 간 파일명 충돌을 해결해 평면 (images/, masks/)로 묶는다:
   ```
   python -m scripts.prepare_hqseg --data-root datasets/HQSeg44K_raw/data --out datasets/HQSeg44K
   # → 데이터셋별 pair 수 출력 + datasets/HQSeg44K/{images,masks}/<ds>__<stem>.{jpg,png} (심볼릭 링크)
   ```
3. **학습** — 정리된 평면 폴더로:
   ```
   # 먼저 소규모 검증: --max-pairs 50 --epochs 2 로 loss 수렴 확인
   python -m scripts.train_sam2refiner \
     --image-dir datasets/HQSeg44K/images --mask-dir datasets/HQSeg44K/masks \
     --out models/sam2refiner_hqseg.pt --epochs 20
   ```
4. **적용(zero-shot)** — UI ⚙ 파라미터 "학습형 SAM2Refiner(재로딩)"에서 `SAM2REFINER_TRAINED_CHECKPOINT`를
   `models/sam2refiner_hqseg.pt`로 설정 → **제품 이미지 검출 시 학습형 레인이 자동 적용**(제품 GT·학습 불필요).
5. **(선택) 제품 파인튜닝** — 나중에 제품 정밀 GT가 생기면 `--init-from models/sam2refiner_hqseg.pt`로 이어 학습.

> 단일 RTX3090 메모리: 1024² + SAM2-L은 무겁다. `--accum`으로 유효배치 조절, 부족하면 hiera_b+ 백본 고려.

> 참고 공개 레포(GPU PC 클론): `SysCV/sam-hq`(참조 구현·loss·HQSeg-44K), `GOATmessi8/RFBNet`(RFB, Phase 3),
> `facebookresearch/sam2`(기설치). 이 sandbox는 github 클론이 막혀 있어 GPU PC에서 받는다.
