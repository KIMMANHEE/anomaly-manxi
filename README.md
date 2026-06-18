# anomaly-manxi

산업현장 고해상도 이미지의 **대화형 결함 검사 로컬웹**.

Claude chat처럼 **대화**로 검사 영역을 대략 지정하면, 시스템이 그 영역을
딥러닝 + 룰베이스 image processing으로 정밀한 **ROI**로 보정한다. 사용자가 ROI를
확인하면 해당 영역에 **anomaly detection**을 수행해 결함(defect)을 검출하고,
결함의 **type**과 측정값(width, height, length, area, diameter, perimeter,
pixel positions)을 보고한다.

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

## 사전 준비물 (Prerequisites)

처음 실행하는 PC라면 아래 도구가 필요합니다. (Debian/Ubuntu 기준)

- **Python 3.11 ~ 3.12 권장** + `venv`, `pip`
  - ⚠️ Python 3.14 등 너무 최신 버전에서는 `requirements.txt`의 고정 버전
    (numpy·pillow 등)에 맞는 미리 빌드된 휠이 없어 설치가 실패할 수 있습니다.
    그럴 땐 3.12 사용을 권장합니다.
  ```bash
  sudo apt update
  # 시스템 파이썬이 3.12인 경우:
  sudo apt install -y python3-venv python3-pip
  # 또는 3.12를 별도로 설치해서 사용:
  sudo apt install -y python3.12 python3.12-venv
  ```
- **Node.js 18+ (npm 포함)** — Vite 개발 서버용. 배포판 apt 버전이 오래됐을 수
  있어 nvm 사용을 권장합니다.
  ```bash
  curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
  export NVM_DIR="$HOME/.nvm"; [ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"
  nvm install 22
  # (간단히 가려면) sudo apt install -y nodejs npm
  ```

## 실행 방법

> 아래 경로는 **레포 루트**(`anomaly-manxi/`) 기준입니다. `backend`와 `frontend`는
> 서로 **형제 폴더**이므로, 한쪽 폴더 안에서 다른 쪽으로 바로 `cd` 하면 실패합니다.
> 항상 루트에서 시작하세요.

### 1) 백엔드 (FastAPI)

```bash
cd backend
python3 -m venv .venv          # 3.12 사용 시: python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2) 프론트엔드 (React) — 새 터미널

```bash
cd frontend                    # 레포 루트에서 시작 (backend 안이 아님)
npm install
npm run dev          # http://localhost:5173 (백엔드 8000으로 프록시)
```

브라우저에서 `http://localhost:5173` 접속.

## 테스트

```bash
cd backend
source .venv/bin/activate
pytest                         # mock 측정 계산 단위 테스트
```

## 문제 해결 (Troubleshooting)

| 증상 | 원인 / 해결 |
|---|---|
| `ensurepip is not available` (venv 생성 실패) | `venv` 패키지 누락 → `sudo apt install -y python3-venv` (3.14면 `python3.14-venv`). 깨진 `.venv`는 `rm -rf .venv` 후 다시 생성 |
| `명령어 'pip' 을(를) 찾을 수 없습니다` | venv를 `source .venv/bin/activate`로 활성화했는지 확인. 시스템 pip은 `sudo apt install -y python3-pip` |
| `명령어 'npm/uvicorn' 을(를) 찾을 수 없습니다` | npm: Node.js 미설치(위 nvm 설치). uvicorn: venv 활성화 후 `pip install -r requirements.txt` 했는지 확인 |
| `cd frontend: 그런 파일이나 디렉터리가 없습니다` | `backend/` 안에서 실행했기 때문. `frontend`는 레포 루트 아래 형제 폴더 |
| `pip install`에서 numpy/pillow 빌드 에러 | Python이 너무 최신(예: 3.14)이라 휠 없음 → Python 3.12로 venv 재생성 |
