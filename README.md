# anomaly-manxi

산업현장 고해상도 이미지의 **대화형 결함 검사 로컬웹**.

Claude chat처럼 **대화**로 검사 영역을 대략 지정하면, 시스템이 그 영역을
딥러닝 + 룰베이스 image processing으로 정밀한 **ROI**로 보정한다. 사용자가 ROI를
확인하면 해당 영역에 **anomaly detection**을 수행해 결함(defect)을 검출하고,
결함의 **type**과 측정값(width, height, roundness(원형도), length, area,
diameter, pixel positions)을 보고한다.

> 자세한 기획은 [`docs/기획서.md`](docs/기획서.md) 참고.

## 구성

```
anomaly-manxi/
  frontend/   React + TypeScript (Vite) — 4분할 뷰어 + ROI 캔버스 + 채팅
  backend/    FastAPI — chat / roi.refine / detect API (현재 mock)
  docs/       기획서
```

## 화면 레이아웃

```
┌──────────────┬───────────────────┬──────────────┐
│ 검사 이미지 뷰어 │                   │  ROI 뷰어     │
│ + 리스트박스   │     채팅 패널       ├──────────────┤
├──────────────┤                    │  히트맵 뷰어   │
│ 학습 이미지 뷰어 │                   │ + 결함 측정표  │
│ + 리스트박스   │                   │              │
└──────────────┴───────────────────┴──────────────┘
```

## 개발 단계

- **Phase 1 (현재)**: UI 전체 + 이미지/폴더 드래그드롭 + ROI 그리기/편집/확정 + 채팅 + **mock 검출**. GPU 불필요.
- **Phase 2**: ROI 정밀화(딥러닝 + 룰베이스) 실제 구현.
- **Phase 3**: 실제 anomaly detection(PyTorch) + OpenCV 측정 + C++ 룰 모듈(pybind11). GPU 필요.
- **Phase 4 (선택)**: Electron 데스크톱 패키징.

## 실행 방법

### 1) 백엔드 (FastAPI)

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2) 프론트엔드 (React)

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173 (백엔드 8000으로 프록시)
```

브라우저에서 `http://localhost:5173` 접속.

## 테스트

```bash
cd backend && pytest          # mock 측정 / roundness 계산 단위 테스트
```
