# DLVP-CLIP — 기능·구현 명세 (재구성 핸드오프)

> 목적: 현재 구현된 **DLVP-CLIP**(`backend/app/services/detection/dlvp_clip_model.py`)이
> **무엇을 제공하는지 / 어떻게 만들어졌는지(라이브러리·알고리즘) / 어디에 끼워져 있는지**를 한 문서로
> 정리한다. 이 문서를 기준으로 **raw code 기반 재구성(자유도·확장성 강화)** 을 진행한다.
> 코드 근거 위치는 `파일:심볼` 형태로 표기한다.

---

## 1. 한 줄 정의 / 역할

**CLIP 기반 zero-shot(무학습) 이상탐지 베이스라인.** 품목별 학습이 필요한 EfficientAD와 달리,
**사전학습 CLIP과 텍스트 프롬프트만으로** 정상/이상을 판정한다. 학습 산출물이 없는 **미등록 신규 품목에
즉시 대응(콜드스타트)** 하는 폴백 엔진이 본래 역할이다.

- **상태**: `status="implemented"` (베이스라인). 국소 정밀도는 coarse(측정 수치 노이지)가 정상 특성.
- **배경**: 업로드 PDF("DLVP-CLIP 모델 구현 분석.pdf") 분석 결과 **공식 코드/가중치 미공개** →
  공개 API(OpenCLIP)만으로 동일 목적을 **실용 재현**한 버전이다. 원논문의 정밀맵 기법
  (SLFS/MLoP/patch-token)은 **미구현**이며 §10이 재구성 대상으로 다룬다.

---

## 2. 제공 기능 (Capabilities)

| 기능 | 설명 | 근거 |
|---|---|---|
| **무학습 이상탐지** | 품목별 enrollment 없이 CLIP 텍스트 유사도로 이상 점수 산출 | `_anomaly_prob`, `_text_prototypes` |
| **품목명 프롬프트** | UI에서 입력한 `object_name`을 정상/이상 문장 템플릿에 주입(zero-shot 핵심) | `_text_prototypes` |
| **윈도우 이상맵** | 이미지를 N×N 격자로 잘라 칸별 CLIP 점수 → coarse 국소화 맵 | `detect()` 격자 루프 |
| **HFD 고주파 강조(선택)** | 웨이블릿(db1) 고주파로 에지/텍스처 결함 가중(pywt 있을 때) | `_hfd_highfreq` |
| **ROI 교집합 측정** | 전체 이미지 추론 후 ROI와 교집합한 결함만 연결요소별 측정 | `_roi_mask`, `_measure_components` |
| **히트맵 + 측정표** | 다른 엔진과 동일 형식의 PNG 히트맵 + width/area 등 측정 | `encode_heatmap`, `measure_mask` |
| **검출 진단** | flagged/report px·amap 통계로 "빨간데 0건" 원인 표면화 | `DetectDiagnostics` |
| **라이브/재로딩 파라미터** | 임계·격자수 등은 요청마다, 디바이스·모델명은 재적재 | `parameters()` |
| **Graceful degradation** | torch/open_clip 미설치·추론 실패 시 mock 자동 폴백 | `run_detection` |

---

## 3. 사용 라이브러리 / 의존성 (어떻게 개발했나)

| 라이브러리 | 용도 | 필수성 |
|---|---|---|
| **open-clip-torch** (`import open_clip`) | 사전학습 CLIP 로드(`create_model_and_transforms`), 토크나이저, `encode_text`/`encode_image` | **필수**(없으면 미가용) |
| **torch** | 텐서 연산·`softmax`·`normalize`·`no_grad`·디바이스(cuda/cpu) | **필수** |
| **numpy** | 격자 맵 reshape, 리사이즈 배열, ROI/마스크 불리언 연산 | 필수(공통) |
| **Pillow(PIL)** | 이미지 변환·다운스케일·격자 crop(`Image.BILINEAR`) | 필수(공통) |
| **PyWavelets** (`import pywt`) | HFD 고주파 맵(`pywt.dwt2(..., "db1")`) | **선택**(없으면 HFD 생략) |
| (재사용) **cv2 또는 scipy** | 연결요소 라벨링(`_connected_components`) | 선택(둘 중 하나) |

**모델 기본값**: `ViT-L-14-336`, pretrained=`openai`. 코드 상수 `_DEFAULT_MODEL`, `_PRETRAINED`.
첫 실행 시 가중치 자동 다운로드(네트워크 필요). 모델·가중치는 `_MODEL_CACHE`로 1회 로드 후 캐시.

> 설치: `pip install open-clip-torch PyWavelets` (GPU venv는 `uv pip install`). torch는 별도 설치 가정.

---

## 4. 아키텍처 / 통합 지점

DLVP-CLIP은 **교체형 검출 레지스트리**의 한 구현체다. 새 엔진은 베이스 인터페이스만 지키면 된다.

```
DetectionModel(ABC)                      ← base.py: is_available/detect/parameters/unavailable_reason/info
   └ DlvpClipDetection                   ← dlvp_clip_model.py (본 문서 대상)
registry.py  _MODELS = [EfficientAd, DlvpClip, Dinomaly2, Mock]   ← 등록 한 줄(노출 순서=등록 순서)
__init__.py  run_detection()             ← 오케스트레이터: 가용성 검사 → detect() → 실패/미가용 시 mock 폴백
```

**계약(반드시 지킬 것)** — 재구성 시 이 인터페이스를 깨면 레지스트리/오케스트레이터/프런트가 모두 영향:

- `DetectionModel`를 상속하고 `id="dlvp_clip"`, `label`, `status`, `is_available()`, `detect()` 구현.
- `detect(image, roi, params) -> DetectResponse` 시그니처 유지. 반환의 `note/model/model_label/fallback`은
  **오케스트레이터가 채우므로** 엔진은 비워둔다(`base.py` docstring). 진단은 엔진이 채운다.
- `parameters()`가 `ModelParameter` 리스트를 반환 → 프런트가 **자동으로 UI 컨트롤 렌더**(단일 소스 스키마).
- 미가용 사유는 `unavailable_reason()`로 문자열 표면화(런처/드롭다운 표시).

**재사용 헬퍼**(중복 구현 금지, 재구성에서도 그대로 쓸 것):

| 심볼 | 출처 | 역할 |
|---|---|---|
| `EfficientAdDetection._measure_components` | `efficientad_model.py` | report_mask → 연결요소별 `Defect` + (found, kept) 카운트 |
| `_normalize_for_display` | `efficientad_model.py` | 히트맵 표시용 0~1 min-max(마스킹엔 미사용) |
| `_connected_components` | `efficientad_model.py` | cv2→scipy 폴백 라벨링 |
| `measure_mask` | `measurements.py` | width/height/length/area/diameter/perimeter/pixel_positions |
| `_roi_mask` | `mock_detection.py` | ROI(rect/polygon) 불리언 마스크 |
| `encode_heatmap` | `heatmap.py` | 흑백 base + jet 오버레이 → PNG data URL |
| `pget` | `model_params.py` | `params`에서 타입 변환·기본값 폴백 |
| `runtime_settings.get` | `runtime_settings.py` | override(파일) > env > 기본값 |

---

## 5. 추론 파이프라인 (단계별, `detect()` 기준)

입력 `image: PIL.Image`, `roi: Roi`, `params: dict|None` → 출력 `DetectResponse`.

1. **전처리·다운스케일** — `rgb=image.convert("RGB")`, 원본 `(w,h)`. 긴 변이 `max_side`(기본 1024)
   초과면 비율 유지 다운스케일 `(dw,dh)`. 격자 윈도우는 이 축소본 위에서 자른다.
2. **텍스트 프로토타입** — `_text_prototypes(model, tokenizer, object_name, device)`:
   - 정상 3문장(`"a photo of a normal {object_name}"`, `"a flawless … without any defect"`, `"a clean … in perfect condition"`)
   - 이상 3문장(`"… with a defect"`, `"a damaged … with scratches, cracks, or stains"`, `"… with a flaw"`)
   - 각각 `encode_text` → L2 정규화 → 평균 → 재정규화 → `(1,D)` 프로토타입 `n_proto`, `a_proto`.
3. **격자 윈도우 인코딩** — 축소본을 `grid×grid`(기본 8)로 균등 분할, 각 칸 `preprocess(crop)` →
   배치 `encode_image`(32개씩 청크, OOM 방지) → 칸별 임베딩.
4. **이상 확률** — `_anomaly_prob(feats, n_proto, a_proto, tau=0.07)`:
   `cos_n=f·n^T`, `cos_a=f·a^T` → `softmax([cos_n,cos_a]/tau)[...,1]` = **이상 확률(0~1)**.
   칸별 확률을 `(grid,grid)` 맵 `grid_map`으로 reshape.
5. **업샘플** — `_resize(grid_map, w, h)`(BILINEAR)로 원본 해상도 `amap`.
6. **HFD 강조(선택)** — `use_hfd`면 축소본 그레이의 `_hfd_highfreq`(db1 고주파 0~1)를 원본 크기로
   리사이즈해 `amap *= (0.5 + 0.5*hi)`. pywt 없으면 None → 생략.
7. **ROI 교집합** — `roi_mask=_roi_mask(roi,w,h)`, `report_mask=(amap>=threshold) & roi_mask`.
   **ROI는 측정·보고 범위**이지 입력 크롭이 아니다(전체 추론 후 교집합 — 기획서 §9.2 원칙).
8. **연결요소 측정** — `disp=_normalize_for_display(amap)`,
   `_measure_components(report_mask, disp, min_component_size)` → `(defects, n_found, n_kept)`.
   각 결함 confidence = 영역 평균 점수.
9. **진단·히트맵·응답** — `DetectDiagnostics(mask_source="clip-zeroshot", threshold, flagged_px,
   roi_px, report_px, components_found/kept, amap_max/mean, image_px)`,
   `encode_heatmap(원본, disp)` → `DetectResponse(heatmap_data_url, w, h, defects, diagnostics)`.

> `mask_source="clip-zeroshot"`는 **실엔진이 실제로 돌았다는 표식**(폴백 mock은 채우지 않음).
> 검증 스크립트·UI 진단 줄이 이 값으로 실동작을 확인한다.

---

## 6. 파라미터 레퍼런스 (`parameters()`)

**라이브(scope=live, 요청마다 즉시·서버 무상태)** — `POST /api/detect`의 `params`(JSON)로 전달.

| id | 타입 | 기본 | 의미 / 기대효과 |
|---|---|---|---|
| `object_name` | text | `"object"` | 프롬프트 품목명. 대상에 맞을수록 구분 정확도↑(zero-shot 핵심) |
| `threshold` | number | 0.5 | 이상 확률 임계. ↑확실한 결함만(놓침↑)/↓민감(오탐↑) |
| `min_component_size` | number(px) | 4 | 이보다 작은 연결요소 버림 |
| `window_grid` | number | 8 | 이상맵 해상도(N×N). ↑정밀·느림/↓거침·빠름 |
| `max_side` | number(px) | 1024 | 추론 전 긴 변 다운스케일(속도/메모리) |
| `use_hfd` | checkbox | true | 웨이블릿 고주파 강조(pywt 필요) |

**재로딩(scope=reload, 적용 시 캐시 플러시·파일 저장)** — `POST /api/settings`.

| id | 타입 | 기본 | 의미 |
|---|---|---|---|
| `DLVP_CLIP_DEVICE` | select | "" (자동) | cuda/cpu/자동 |
| `DLVP_CLIP_MODEL` | text | `ViT-L-14-336` | OpenCLIP 아키텍처(작은 모델=빠름·정확도↓) |

> 재로딩 키는 `runtime_settings.RELOAD_KEYS`에 포함되어야 `/api/settings`가 수용한다.
> `runtime_settings.flush_caches()`가 `_MODEL_CACHE`를 비워 다음 추론에 재적재한다.

---

## 7. 데이터 계약 (스키마)

```python
DetectResponse:
  heatmap_data_url: str        # "data:image/png;base64,..."
  heatmap_width/height: int
  defects: list[Defect]        # Defect{id, type="anomaly", confidence, measurements}
  note/model/model_label: str  # 오케스트레이터가 채움
  fallback: bool               # 미가용/실패로 mock 대체 시 True
  diagnostics: DetectDiagnostics | None

DetectDiagnostics:
  mask_source="clip-zeroshot"  # 실엔진 표식
  threshold, flagged_px, roi_px, report_px,
  components_found/kept, amap_max/mean, image_px

DefectMeasurements: width,height,length,area,diameter,perimeter, pixel_positions[Point]
```

**폴백 의미론**(재구성 후에도 유지): 실엔진 실행 ⟺ `fallback==False` ∧ `model=="dlvp_clip"`
∧ `diagnostics.mask_source=="clip-zeroshot"`. 미설치·예외면 `run_detection`이 mock으로 대체하고
`note`에 사유 표기.

---

## 8. 가용성 게이트 & 캐시

- `dlvp_clip_unavailable_reason()`: `torch 미설치` → `open_clip(open-clip-torch) 미설치` → None(가용).
  **pywt는 게이트에 미포함**(HFD는 선택).
- `_device()`: `DLVP_CLIP_DEVICE` 우선, 없으면 `torch.cuda.is_available()`로 자동.
- `_MODEL_CACHE[(model_name, "openai", device)]`: (model, preprocess, tokenizer) 1회 로드 캐시.

---

## 9. 현재 한계 (재구성 동기)

1. **Coarse 국소화** — 격자(8×8) 윈도우 점수의 BILINEAR 업샘플이라 경계·작은 결함 정밀도 낮음.
   측정 수치(area/perimeter)가 노이지.
2. **이미지/윈도우 단위 CLIP** — patch token의 dense feature를 안 써서 픽셀 정렬 이상맵이 없음.
3. **고정 프롬프트** — 정상/이상 문장이 하드코딩. 품목별 프롬프트 튜닝/학습 불가(MLoP 미구현).
4. **단일 스케일** — `window_grid` 하나로만 본다(다중 스케일 융합 없음).
5. **HFD가 사후 곱연산** — 별도 결함 신호가 아니라 가중치라 텍스처 결함 외엔 기여 제한.
6. **계산 비용** — 격자 칸마다 `encode_image` → 칸 수(grid²)에 비례. 고해상도·고격자에서 느림.

> 원논문(PDF) 대비 미구현: **SLFS**(어텐션 역추적 국소화), **MLoP**(학습형 프롬프트 주입),
> **patch-token dense anomaly map**. 이 셋이 정밀도 핵심이며 재구성 1순위.

---

## 10. 재구성 가이드 — raw code 기반(자유도·확장성)

목표: 현 베이스라인을 **모듈 분해**해 (a) 백본/프롬프트/스코어러/후처리를 독립 교체 가능하게 하고,
(b) 원논문 정밀맵 기법을 점진 도입한다. **외부 계약(§4·§7)은 유지**하고 내부만 raw하게 재설계.

### 10.1 권장 모듈 분해 (엔진 내부)

```
dlvp_clip/
  backbone.py     # CLIP 로드·encode_image/encode_text·patch token 추출(원시 토큰 노출)
  prompts.py      # 프롬프트 빌더(고정/템플릿/학습형 MLoP) — object_name 외 다중 프롬프트
  scorer.py       # 임베딩 → 이상맵: window | patch-token | attention(SLFS) 전략 plugin
  postprocess.py  # 다중스케일 융합·HFD·정규화 (raw numpy)
  engine.py       # DlvpClipDetection: 위 모듈 조립 + DetectResponse 패키징(계약 유지)
```

각 단계를 **전략(plugin) 인터페이스**로 두면 `params`로 런타임 선택 가능(예:
`score_mode = window|patch|attn`, `prompt_mode = fixed|template|learned`). 새 전략 = 함수 하나 추가.

### 10.2 정밀도 업그레이드 로드맵 (난이도순)

1. **다중 스케일 윈도우** — `window_grid`를 리스트로 받아 여러 격자 맵을 평균/최대 융합(저난이도, 즉효).
2. **Patch-token dense map** — `encode_image` 대신 **visual transformer의 패치 토큰**을 꺼내
   토큰별 텍스트 유사도 → 토큰 해상도 이상맵(업샘플 격자보다 조밀). OpenCLIP의 `visual.forward`
   후크/`output_tokens=True` 활용. → 측정 정밀도 직접 개선.
3. **SLFS(국소화)** — 이상 방향 텍스트와 patch token 간 어텐션/그라디언트 역추적으로 결함 위치 강조.
4. **MLoP(학습형 프롬프트)** — 소수 정상/이상 샘플로 프롬프트 임베딩 미세조정(few-shot). zero-shot
   유지하되 있으면 사용하는 선택 경로.
5. **Few-shot 메모리 뱅크** — 정상 이미지 몇 장의 patch feature를 저장해 거리 기반 보정(WinCLIP류).

### 10.3 확장성 체크리스트 (재구성 시)

- [ ] `parameters()`에 새 전략 토글을 `ModelParameter`로 노출 → UI 자동 반영(코드 외 수정 0).
- [ ] 새 재로딩 키는 `runtime_settings.RELOAD_KEYS`에 추가하고 `flush_caches()` 대상에 캐시 등록.
- [ ] `DetectResponse`/`DetectDiagnostics` 필드는 추가만(기존 제거 금지) — 프런트 호환.
- [ ] `mask_source` 값으로 전략을 구분 가능하게(예: `clip-patch`, `clip-slfs`) → 진단·검증 추적.
- [ ] dev(미설치) 환경에서 **import만으로 크래시 금지**(지연 import 유지) — 테스트가 이를 검증.
- [ ] 무거운 연산은 캐시(`_MODEL_CACHE` 패턴) — 매 요청 재로딩 금지.

---

## 11. 검증 방법

- **스크립트**: `python -m scripts.verify_dlvp_clip --image <품목이미지> --object "<품목>"`
  → `✓ 실엔진 실행 (clip-zeroshot)` + 프롬프트/임계 반응 확인(`scripts/verify_dlvp_clip.py`).
- **API**: `GET /api/detect/models` → `dlvp_clip` `available:true`.
- **UI**: 검출 드롭다운 `DLVP-CLIP` → ⚙ 파라미터 품목명 입력 → "확정 & 검사" → 진단 줄
  `판정원천: clip-zeroshot`.
- **dev 단위테스트**: `backend/tests/test_detection.py`의
  `test_dlvp_clip_registered_and_gated`/`test_dlvp_clip_exposes_object_name_param`(게이팅·파라미터).

---

## 12. 파일·심볼 인덱스

| 파일 | 핵심 심볼 |
|---|---|
| `backend/app/services/detection/dlvp_clip_model.py` | `DlvpClipDetection`, `dlvp_clip_unavailable_reason`, `_get_model`, `_text_prototypes`, `_anomaly_prob`, `_hfd_highfreq`, `_resize`, `_MODEL_CACHE`, `_DEFAULT_MODEL` |
| `backend/app/services/detection/base.py` | `DetectionModel`(ABC) |
| `backend/app/services/detection/registry.py` | `_MODELS`, `get_model`, `DEFAULT_MODEL` |
| `backend/app/services/detection/__init__.py` | `run_detection`, `_mock_fallback` |
| `backend/app/services/detection/efficientad_model.py` | `_measure_components`, `_normalize_for_display`, `_connected_components` |
| `backend/app/services/detection/heatmap.py` | `encode_heatmap` |
| `backend/app/services/mock_detection.py` | `_roi_mask`, `_jet` |
| `backend/app/services/measurements.py` | `measure_mask` |
| `backend/app/services/model_params.py` | `pget` |
| `backend/app/services/runtime_settings.py` | `get`, `RELOAD_KEYS`, `flush_caches` |
| `backend/app/schemas.py` | `DetectResponse`, `DetectDiagnostics`, `ModelParameter`, `Defect`, `DefectMeasurements` |
| `backend/scripts/verify_dlvp_clip.py` | 실동작 검증 |

*근거: 소스코드 기반 분석. 원 설계 의도는 `docs/기획서.md` §8.9(DLVP-CLIP v1), 검출 원칙은 §9.2 참고.*
