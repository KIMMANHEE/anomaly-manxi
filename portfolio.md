# anomaly-manxi — 포트폴리오

> **대화형 산업 이미지 결함 검사 로컬웹**
> 고해상도 산업 이미지에서, 사용자가 **대화(chat)** 로 검사 영역을 지정하면 딥러닝 분할로 정밀한 **ROI**를
> 잡고, 해당 영역에 **이상 검출(anomaly detection)** 을 수행해 결함의 **측정값**과 **히트맵**을 보고하는
> 풀스택 웹 애플리케이션.

설치·실행 상세는 [`README.md`](README.md), 설계 기획은 [`docs/기획서.md`](docs/기획서.md) 참고.

---

## 1. 프로젝트 개요

- **문제**: 산업 현장의 고해상도 검사 이미지는 (1) 검사할 영역(ROI)을 매번 정밀히 지정하기 번거롭고,
  (2) 결함 검출 모델은 환경(GPU·체크포인트·품목별 학습)에 따라 동작 여부가 갈려 운영이 까다롭다.
- **해결**: ① **대화 + 자동 분할**로 ROI 지정을 단순화하고, ② **교체형 모델 레지스트리 + graceful
  degradation**으로 어떤 환경에서도 (모델 미설치 시 mock으로) 끊김 없이 동작하며, ③ **모델 파라미터를
  UI에서 튜닝**하고 ④ **검출 결과를 측정값·히트맵·진단**으로 투명하게 보여준다.
- **형태**: 로컬웹(브라우저 UI ↔ 로컬 FastAPI). 추론은 결국 Python이라 백엔드가 직접 호출하는 단순한 구조.

---

## 2. 핵심 기능

| 기능 | 설명 |
|---|---|
| **대화형 ROI 워크플로우** | 이미지를 올리면 자동 분할 → 영역에 이름/ROI여부 부여 → 확정 → 검사. 채팅 명령으로도 조작 |
| **멀티모델 분할(교체형)** | SAM2(Segment-Everything), SAM2Refiner(룰베이스 경계 정밀화), SAM2Refiner(딥러닝, SAMRefiner 연동) |
| **결함 검출(EfficientAD)** | raw torch EfficientAD(anomalib 비의존)로 이상맵 → ROI 교집합 → 연결요소별 결함 + 측정값 + 히트맵 |
| **결함 측정** | width·height·length·area·diameter·perimeter·pixel_positions (OpenCV/numpy) |
| **모델 파라미터 컨트롤** | ⚙ 패널에서 라이브 파라미터(요청마다 즉시) + 재로딩 설정(체크포인트·디바이스, 서버 저장·재적재) 튜닝 |
| **검출 진단** | "히트맵은 빨간데 결함 0건"의 원인(정상 판정 / ROI 밖 / 최소크기)을 수치로 표면화 |
| **Graceful degradation** | torch/체크포인트/학습본 미설치 시 자동 **mock 폴백** + 사유 표시 → GPU 없이도 전 워크플로우 검증 |
| **채팅 명령** | "영역 6개로", "SAM2로 분할", "1번을 tab으로", "3번은 background야" 등 규칙 기반 파싱 |

---

## 3. 기술 스택

| 레이어 | 기술 (버전) |
|---|---|
| **프런트엔드** | React 18.3 · TypeScript 5.5 · Vite 5.3 · **Konva 9.3 / react-konva 18.2**(캔버스 렌더) · **Zustand 4.5**(상태) |
| **백엔드** | **FastAPI ≥0.111** · Uvicorn · **Pydantic 2.7** · python-multipart |
| **추론(선택 의존성)** | PyTorch ≥2.5 · **SAM2**(facebookresearch) · **EfficientAD**(raw torch 재구현·anomalib 비의존) · SAMRefiner(segment-anything/FastGeodis) · OpenCLIP(DLVP-CLIP) |
| **이미지 처리** | numpy · Pillow · OpenCV-contrib(guided filter) · scipy *(선택)* |
| **테스트/품질** | pytest · httpx(TestClient) · `tsc --noEmit`(strict) |

> **선택 의존성 전략**: torch·SAM2·anomalib은 무거운 GPU 의존성이라 `requirements-gpu.txt`로 분리.
> 없으면 백엔드가 자동으로 mock 분할/검출로 동작 → 개발 PC(GPU 무)에서도 UI·워크플로우 전체를 돌릴 수 있다.

### 핵심 기술 역할

| 기술 | 기능(무엇) | 이 프로젝트에서의 역할 |
|---|---|---|
| **React 18** | 상태에 따라 화면을 갱신하는 UI 라이브러리 | 4분할 화면(이미지·채팅·ROI·히트맵)과 패널/버튼 등 **UI 구성** |
| **TypeScript** | JavaScript에 타입을 더한 언어(컴파일 시 오류 검출) | API 응답·모델 파라미터 구조를 타입으로 고정해 **프런트 안정성** 확보 |
| **Vite** | 프런트 개발 서버 + 빌드 도구(빠른 핫리로드) | 개발(:5173)·`/api`→백엔드(:8000) **프록시**·배포용 **정적 빌드** |
| **FastAPI (Python)** | Python 기반 웹 API 프레임워크 | `/api/segment`·`/api/detect` 등 **API 제공** + 분할/검출 모델 **호출·오케스트레이션** |
| **PyTorch** | GPU 가속 딥러닝 추론 엔진 | SAM2·EfficientAD·DLVP-CLIP 등 **실제 AI 모델 구동(추론)** |

> 한 줄 흐름: **React + TypeScript**(UI) ↔ **Vite**(개발/빌드) ↔ **FastAPI**(API) ↔ **PyTorch**(모델 추론).

### 개발 환경

| 구분 | 내용 |
|---|---|
| **언어/런타임** | Python 3.11+ (백엔드) · Node.js 18+ (프런트엔드) |
| **프런트엔드** | React 18 · TypeScript 5 · Vite 5 · Konva(react-konva) · Zustand |
| **백엔드** | FastAPI · Uvicorn · Pydantic 2 · NumPy · Pillow |
| **딥러닝(선택 설치)** | PyTorch 2.x(CUDA) · SAM2 · OpenCLIP · OpenCV · (anomalib: EfficientAD teacher 다운로드 편의·선택) |
| **실행 방식** | 개발: Vite(:5173) ↔ FastAPI(:8000) 프록시 / 배포: 프런트 빌드 → 백엔드 단일 서버 서빙 |
| **테스트·품질** | pytest(백엔드 단위·API) · `tsc --noEmit`(프런트 타입체크) |
| **형상관리** | Git · GitHub (브랜치/PR 기반) |
| **개발 머신** | GPU 무: **mock 모드로 전 기능 개발·시연** / GPU PC(RTX 3090·Ubuntu·CUDA): 실제 모델 추론 검증 |

> 무거운 딥러닝 의존성은 **선택 설치**(`requirements-gpu.txt`)하고 미설치 시 **mock 자동 폴백** → GPU 없이도
> 전체 워크플로우를 개발·시연할 수 있어 **개발 생산성과 환경 독립성**을 함께 확보했다.

---

## 4. 소프트웨어 아키텍처

### 4.1 시스템 구성

```
┌─────────────────────────── 브라우저 (React + Konva + Zustand) ───────────────────────────┐
│  검사/학습 이미지 뷰어 · 채팅 패널 · ROI 뷰어(분할 편집) · 히트맵 뷰어 + 결함 측정표        │
└───────────────▲───────────────────────────────────────────────────────────────────────────┘
                │  /api/*  (Vite dev 서버가 :5173 → :8000 프록시, 또는 정적 빌드 단일 서빙)
┌───────────────┴───────────────────────── FastAPI (:8000) ─────────────────────────────────┐
│  api/  chat · roi · segment · detect · settings · health                                    │
│         │                                                                                   │
│  services/                                                                                  │
│   ├ segmentation/  base(ABC) · registry · __init__(run_segmentation, mock 폴백)             │
│   │     └ sam2 · sam2_refiner(룰) · sam2_refiner_dl(딥러닝) · mock · planned(sam3/edge_sam) │
│   ├ detection/     base(ABC) · registry · __init__(run_detection, mock 폴백) · heatmap      │
│   │     └ efficient_ad · mock · planned(dinomaly2/dlvp_clip)                                │
│   ├ measurements · runtime_settings · model_params · mock_detection · roi_refine            │
└───────────────┬───────────────────────────────────────────────────────────────────────────┘
                │  (선택) import 가능 시 실제 추론
        PyTorch · SAM2 · anomalib · SAMRefiner   +   체크포인트/학습본
```

### 4.2 디렉터리 구조

```
anomaly-manxi/
├ frontend/src/
│  ├ App.tsx · main.tsx · styles.css · types.ts
│  ├ components/  ImageViewer · RoiViewer · HeatmapViewer · ChatPanel
│  │             ModelSelector · DetectModelSelector · ModelParametersPanel
│  │             DefectResultTable · FileListBox
│  ├ lib/         api.ts · useSize · useHtmlImage · useZoomPan · folderDrop
│  └ store/       useAppStore.ts        (Zustand 전역 상태)
└ backend/
   ├ app/
   │  ├ main.py · schemas.py
   │  ├ api/        chat · roi · segment · detect · settings
   │  └ services/
   │     ├ segmentation/  base · registry · __init__ · sam2_model
   │     │                sam2refiner_model · sam2refiner_dl_model · samrefiner
   │     │                mock_model · planned_models · commands
   │     ├ detection/     base · registry · __init__ · efficientad_model
   │     │                mock_model · planned_models · heatmap
   │     ├ measurements.py · runtime_settings.py · model_params.py
   │     ├ mock_detection.py · roi_refine.py
   ├ scripts/  train_efficientad.py · bench_segment.py · compare_refiners.py
   └ tests/    test_api · test_segmentation · test_detection · test_measurements · test_settings
```

### 4.3 API 계약

| 엔드포인트 | 메서드 | 입력 | 출력 | 용도 |
|---|---|---|---|---|
| `/api/health` | GET | — | status·phase·detection | 헬스 + 기본 검출엔진 가용성 |
| `/api/chat` | POST | message·stage·이미지크기·rough_roi | reply·next_stage·proposed_roi?·segment_op? | 규칙기반 대화 + 세그먼트 명령 파싱 |
| `/api/roi/refine`·`/roi/auto` | POST | 대략 영역/크기 | 정밀/자동 ROI | 룰베이스 ROI 보정(스텁) |
| `/api/segment/models` | GET | — | `SegmentModelInfo[]`(가용성·파라미터 스키마) | 드롭다운·파라미터 패널 |
| `/api/segment` | POST | image·model·max_regions·**params(JSON)** | segments·note·model·fallback | 모델 선택 분할(미가용 시 mock) |
| `/api/detect/models` | GET | — | `DetectModelInfo[]` | 검출 모델 목록 |
| `/api/detect` | POST | image·roi·model·**params(JSON)** | heatmap·defects[]·**diagnostics**·fallback | ROI 기준 결함 검출(미가용 시 mock) |
| `/api/settings` | GET·POST | (POST) 재로딩 파라미터 값 | 현재값 + 갱신된 모델 가용성 | 체크포인트·디바이스 UI 설정(저장·재적재) |

### 4.4 핵심 설계 패턴

- **교체형 모델 레지스트리**: `SegmentationModel`/`DetectionModel` 추상 베이스(`is_available`/`segment|detect`/
  `parameters`/`unavailable_reason`/`info`) → `registry`에 등록 → 오케스트레이터(`run_segmentation`/`run_detection`).
  **새 모델 = 클래스 1개 + 레지스트리 한 줄.**
- **Graceful degradation**: 요청 모델이 미가용/추론 실패면 **mock으로 자동 폴백**하고 응답 `note`/`fallback`에
  사유를 표면화. → 어떤 환경에서도 UI가 끊기지 않는다.
- **단일 소스 파라미터 스키마**: 각 모델이 `ModelParameter`(타입·범위·기본·설명·기대효과·scope) 목록을
  `parameters()`로 노출 → 프런트가 그대로 컨트롤 렌더. 새 파라미터/모델이 **자동으로 UI에 표시**.
- **런타임 설정 우선순위**: `runtime_settings.get` = **override(파일) > env > 기본값**. UI(⚙ 재로딩 설정)에서
  바꾸면 JSON 저장 + 캐시 플러시 → 재시작 없이 모델 교체.
- **ROI = 측정·보고 범위**: 검출은 **전체 이미지에 추론** 후 ROI와 교집합해 보고(학습 분포 유지 → 오탐↓).
  ROI를 입력 크롭으로 쓰지 않는 것이 핵심 원칙.
- **측정 추상화·단계적 폴백**: `mask_to_polygon`/`refine_mask_edges`/`measure_mask`는 OpenCV(contrib→base)→
  numpy 순으로 폴백 → 의존성이 부족한 환경에서도 동작.

### 4.5 데이터 흐름

```
이미지 드롭(폴더 재귀) → 자동 분할(POST /segment, 모델·params) → 색상·번호 영역 표시
  → 각 영역 이름/ROI여부 지정·경계 편집(또는 채팅 명령) → "확정 & 검사"
  → ROI 합집합 bbox로 검출(POST /detect, 모델·params) → 히트맵 + 결함 측정표 + 진단
```

- 이미지 표시는 브라우저 **object URL**(바이트 전송 없음). **분할/검출 요청 시에만** 파일 바이트를 백엔드로 전송.
- 라이브 파라미터는 요청 `params`(JSON)로 매번 전달(서버 무상태), 재로딩 파라미터는 `/api/settings`로 영속.

---

## 5. 모델 카탈로그

**분할 (ROI 세그멘테이션)**

| id | 상태 | 특징 | 가용 조건 |
|---|---|---|---|
| `sam2` | 구현 | Meta SAM2, class-agnostic 자동 분할 | torch+sam2+체크포인트 |
| `sam2_refiner` | 구현 | SAM2 + 룰베이스 경계 정밀화(가이디드 필터·모폴로지) | SAM2와 동일(추가 모델 없음) |
| `sam2_refiner_dl` | 구현 | SAM2 + SAMRefiner(ICLR'25) 딥러닝 정밀화 + 룰 대비 IoU 비교 | +SAM v1 체크포인트(없으면 룰 폴백) |
| `sam3` / `edge_sam` | 예정 | 텍스트 개념 분할 / 경량 엣지 | — |

**검출 (이상 탐지)**

| id | 상태 | 특징 | 가용 조건 |
|---|---|---|---|
| `efficient_ad` | 구현(기본) | raw torch EfficientAD(OCOM·anomalib 비의존), ms급·픽셀 이상맵 | torch + 학습된 `.pt` |
| `mock` | 구현 | ROI 내 합성 블롭(결정적) | 항상 |
| `dlvp_clip` | 구현(베이스라인) | OpenCLIP zero-shot(무학습) — 정상/이상 텍스트 프롬프트(품목명) + 윈도우 이상맵(+선택 HFD) | torch+open_clip(첫 실행 시 가중치 다운로드) |
| `dinomaly2` | 예정 | DINOv2 few-shot 다품목 | — |

> **EfficientAD 판정 기준**: 모델 보정 `pred_mask`(없으면 정규화 이상맵 ≥ `threshold`) **∩ ROI** →
> 연결요소 중 `min_component_size` 이상 → 각각 결함(신뢰도 = 영역 평균 점수).

---

## 6. 사용 방법

1. **이미지 로드** — 좌측 뷰어에 이미지/폴더 드래그드롭(재귀 수집). 자동으로 분할되어 ROI 뷰어에 색상·번호 표시.
2. **영역 지정** — 각 영역에 이름·ROI/Background를 정하고, 폴리곤 꼭짓점을 드래그/삭제로 편집. 모델·영역 수는
   드롭다운/입력 또는 채팅(`"영역 8개로"`, `"리파이너로 분할"`).
3. **튜닝(선택)** — 툴바 **⚙ 파라미터**: 라이브(예: `pred_iou_thresh`, EfficientAD `threshold`,
   `min_component_size`)는 다음 검사부터 즉시, 재로딩(체크포인트·디바이스)은 "적용(재적재)".
4. **검사** — "확정 & 검사" → ROI 합집합으로 검출 → 우하단 히트맵 + 결함 측정표. 0건이면 **진단 줄**로 원인 확인.

**실행 모드**
- **mock(GPU 불필요)**: `uvicorn app.main:app` + `npm run dev` → UI·워크플로우 전체(분할/검출만 mock).
- **전체 기능(GPU)**: 체크포인트 경로를 `.env`에 두고 `./run_all.sh`(SAM2·Refiner·EfficientAD 일괄 + 가용성 출력).
  자세히는 [`README.md`](README.md)의 "실행 방법".

---

## 7. 품질·운영

- **검출 진단(DetectDiagnostics)**: `flagged_px(전체 이상)→report_px(ROI∩)→components(통과)` + `amap_max`·
  `판정원천(pred_mask/threshold)`을 응답·채팅에 노출 → "빨간데 0건"이 **정상 판정 / ROI 밖 / 최소크기** 중
  무엇인지 즉시 구분(히트맵은 이미지별 min-max 정규화라 정상도 빨갛게 보이는 착시를 분리).
- **미설치 이유 표면화**: 모델이 미가용이면 `unavailable_reason`("torch 미설치"·"체크포인트 파일 없음" 등)을
  드롭다운/런처(`run_all.sh`)에 표시 → 운영 진단 용이.
- **운영 견고성**: `.env` 플레이스홀더 자동 무시·`models/`의 단일 `.pt` 자동 선택, 런타임 설정 파일 영속.
- **테스트**: 백엔드 `pytest` 58 케이스(API·레지스트리·측정·설정·진단), 프런트 `tsc --noEmit` strict 통과.
- **배포**: 프런트 빌드(`npm run build`) → 백엔드 `app/static` 정적 서빙으로 **단일 서버(:8000)** 구동 가능.

---

## 8. 개발 단계 / 로드맵

- **Phase 1 (완료)** — 4-패널 UI·드래그드롭·다중 명명 세그먼트 ROI 워크플로우·채팅·mock. GPU 불필요.
- **Phase 2 (완료)** — ROI 분할 모델 선택: **SAM2 + SAM2Refiner(룰·딥러닝)** 구현·GPU 검증. (SAM3/EdgeSAM 예정)
- **Phase 3a (완료)** — **EfficientAD** 실엔진(raw torch 재구현·anomalib 비의존)·측정·히트맵·검출 진단. + 모델 파라미터 컨트롤 패널.
- **Phase 3c (베이스라인 구현)** — **DLVP-CLIP** zero-shot(OpenCLIP, 무학습 콜드스타트). SLFS/MLoP 정밀맵은 후속.
- **다음** — Dinomaly2(few-shot 다품목, 3b) · **결함 type 분류 모듈**(휴리스틱/VLM, 기획서 §9.4)
  · 히트맵에 ROI/판정 마스크 오버레이.

---

## 9. 기술적 의사결정 하이라이트

- **React + FastAPI**: 검출 로직이 결국 Python이라 FastAPI가 직접 호출하는 구조가 가장 단순. C++ 룰 함수도
  pybind11/ctypes로 Python 백엔드 한 곳에 흡수, 데스크톱은 동일 UI를 Electron으로 감싸면 됨(웹→데스크톱이 쉬움).
- **교체형 레지스트리 + mock 폴백**: 모델을 한 줄로 추가/교체하고, GPU·체크포인트 없이도 전체 UX를 검증
  (mock-first) → 개발 속도와 운영 안정성을 동시에 확보.
- **ROI = 측정·보고 범위**: 임의 위치·배율의 ROI 크롭을 검출 입력으로 쓰면 학습 분포와 어긋나 오탐 급증 →
  전체 추론 후 ROI 교집합으로 보고.
- **pred_mask 우선**: EfficientAD가 검증셋 분위수로 보정한 임계(pred_mask)를 신뢰하고, 임의 재정규화 임계는
  pred_mask가 없을 때만 폴백 → 모델 보정값 존중.
- **단일 소스 파라미터 스키마 + 런타임 설정**: 품질 튜닝을 코드 수정/재시작 없이 UI에서 수행 → 현장 튜닝 친화적.

---

*문서 생성: 소스코드 기반 분석. 상세 설치/트러블슈팅은 [`README.md`](README.md), 설계 의도는 [`docs/기획서.md`](docs/기획서.md).*
