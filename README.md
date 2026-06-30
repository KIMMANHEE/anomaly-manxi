# anomaly-manxi

산업현장 고해상도 이미지의 **대화형 결함 검사 로컬웹**.

Claude chat처럼 **대화**로 검사 영역을 대략 지정하면, 시스템이 그 영역을
딥러닝 + 룰베이스 image processing으로 정밀한 **ROI**로 보정한다. 사용자가 ROI를
확인하면 해당 영역에 **anomaly detection**을 수행해 결함(defect)을 검출하고,
결함의 **type**과 측정값(width, height, length, area, diameter, perimeter,
pixel positions)을 보고한다.

> 프로젝트 전체 소개(기술 스택·기능·아키텍처)는 [`portfolio.md`](portfolio.md), 자세한 기획은 [`docs/기획서.md`](docs/기획서.md) 참고.

## 구성

```
anomaly-manxi/
  frontend/   React + TypeScript (Vite) — 4분할 뷰어 + ROI 캔버스 + 채팅
  backend/    FastAPI — chat / segment(모델 선택) / roi.refine / detect API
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

- **Phase 1 (완료)**: UI 전체 + 이미지/폴더 드래그드롭 + 다중 명명 세그먼트 ROI 워크플로우 + 채팅 + **mock 검출**. GPU 불필요.
- **Phase 2 (완료)**: ROI 세그멘테이션 **모델 선택** — **SAM2 · SAM2Refiner(룰베이스+딥러닝) 구현·GPU 검증 완료**(아래 표). SAM3/EdgeSAM은 예정.
- **Phase 3 (진행 중)**: 실제 anomaly detection(PyTorch). **EfficientAD(raw torch 재구현, anomalib 비의존) 구현** — 품목별 정상 학습 → ms급 추론 → ROI 교집합 측정. 이후 Dinomaly2(few-shot)·결함 type 분류 예정. 아래 [결함 검출](#결함-검출--efficientad-phase-3a) 참고.
- **모델 파라미터 컨트롤 패널**: ROI 뷰어 **⚙ 파라미터**에서 각 모델(SAM2/Refiner/EfficientAD)의 튜닝 파라미터를 UI에서 확인·조정(라이브)하고 체크포인트·디바이스를 교체(재로딩)한다. 아래 [모델 파라미터 컨트롤](#모델-파라미터-컨트롤-패널) 참고.
- **Phase 4 (선택)**: Electron 데스크톱 패키징.

## ROI 세그멘테이션 모델

이미지를 로드하면 선택한 모델이 영역을 자동 분할하고, ROI 뷰어에 색상·번호로 표시한다.
ROI 뷰어 상단 드롭다운에서 모델을, 옆 입력란에서 **분할 영역 수**를 바꿀 수 있고,
채팅으로도 지시할 수 있다(예: `"영역 6개로"`, `"SAM2로 분할"`, `"1번을 tab으로 변경"`, `"3번은 background야"`).

| 모델 | 상태 | 특징 | 기대효과 |
|---|---|---|---|
| **SAM2** | 구현 | Hiera ViT 기반 class-agnostic 자동 분할(Segment-Everything) | GPU에서 빠른 추론·높은 일반화. ROI 후보를 빠르게 확보 |
| **SAM2Refiner (룰베이스)** | 구현 | SAM2 분할 후 각 마스크 경계를 원본 에지에 스냅(가이디드 필터·모폴로지)하는 룰베이스 정밀화 | SAM2의 256×256 보간으로 뭉개진 경계를 실제 에지에 정렬 → 경계 정확도 향상 |
| **SAM2Refiner (딥러닝)** | 구현 | SAM2 분할 후 SAMRefiner(ICLR'25, SAM v1/HQ-SAM 가이드)로 마스크 경계를 딥러닝 정밀화(training-free) | 복잡·미세 경계에서 룰베이스보다 정교. SAM v1 추가 적재로 비용↑. 미설치 시 룰베이스로 폴백 |
| **SAM3** | 예정 | 텍스트 개념 분할(PCS) — 이름으로 특정 영역 분할 | 개념 기반 선택적 분할 |
| **EdgeSAM** | 예정 | RepViT 경량·초고속 | 저전력·실시간 엣지 배포 |

> **동작 방식:** 모델 추론에 필요한 라이브러리(torch/sam2)·체크포인트가 없으면 `/api/segment`는
> 자동으로 **mock 분할로 fallback** 한다(개발 환경에서 워크플로우 확인용). 새 모델은
> `backend/app/services/segmentation/`에 클래스를 추가하고 `registry.py`에 등록하면 된다.

### SAM2 실제 사용 (GPU PC) — 검증된 설치 절차

RTX 3090 등 CUDA GPU가 있는 PC에서 실제 SAM2 추론을 켜는 전체 절차. (RTX 3090 24GB · Ubuntu 25.10에서 검증)

> **⚠️ 사전 체크 — Python 버전:** PyTorch는 **Python 3.11~3.13** 휠만 제공한다(현재 **3.14 미지원**).
> OS 기본 Python이 3.14(예: Ubuntu 25.10)이면 `apt`엔 3.12가 없으므로 아래처럼 **`uv`로 3.12 전용 venv**를 만든다.
> 시스템 Python이 이미 3.11~3.13이면 `python3 -m venv .venv-gpu` + 일반 `pip`로 진행해도 된다(이 경우 아래 `uv pip` → `pip`로 치환).

#### A. 백엔드 가상환경 (Python 3.12, `uv` 사용)

```bash
sudo apt install -y curl wget git
# uv 설치(sudo 불필요)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

cd backend
uv python install 3.12                 # 3.12 독립 빌드 다운로드
uv venv --python 3.12 .venv-gpu        # 3.12 전용 venv 생성
source .venv-gpu/bin/activate          # 프롬프트에 (.venv-gpu)
python --version                       # → Python 3.12.x 확인

# ⚠️ uv venv 에는 pip이 없다 → 일반 'pip install'은 시스템으로 새서 실패한다.
#    반드시 'uv pip install' 을 쓴다.
uv pip install -r requirements.txt
```

#### B. PyTorch · SAM2 설치

```bash
# nvidia-smi 의 CUDA 버전에 맞춰 cu124 / cu121 선택
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # → ... True

uv pip install "git+https://github.com/facebookresearch/sam2.git"   # CUDA extension 빌드 경고는 무시 가능
uv pip install -r requirements-gpu.txt
python -c "import sam2; print('sam2 ok')"
```

#### C. 체크포인트 다운로드 (24GB면 large 권장)

```bash
mkdir -p checkpoints
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

체크포인트 ↔ config는 **짝**을 맞춘다:

| 체크포인트 | `SAM2_MODEL_CFG` |
|---|---|
| `sam2.1_hiera_large.pt` | `configs/sam2.1/sam2.1_hiera_l.yaml` (기본값) |
| `sam2.1_hiera_base_plus.pt` | `configs/sam2.1/sam2.1_hiera_b+.yaml` |
| `sam2.1_hiera_small.pt` | `configs/sam2.1/sam2.1_hiera_s.yaml` |
| `sam2.1_hiera_tiny.pt` | `configs/sam2.1/sam2.1_hiera_t.yaml` |

#### D. 환경변수 + 백엔드 실행

> mock 백엔드(다른 venv)가 떠 있으면 먼저 `Ctrl+C`로 종료(포트 8000). 아래는 `.venv-gpu` 활성화된 터미널에서.

```bash
export SAM2_CHECKPOINT=$(pwd)/checkpoints/sam2.1_hiera_large.pt
export SAM2_MODEL_CFG=configs/sam2.1/sam2.1_hiera_l.yaml
uvicorn app.main:app --reload --port 8000
```

> `export`는 **현재 셸 세션에만** 적용된다. 새 터미널을 열면 다시 export 해야 한다(아래 헬퍼 스크립트/“매번 실행” 참고).

##### 초고해상도 이미지 — 다운스케일(`SAM2_MAX_SIDE`)

SAM2 자동 분할은 입력 해상도 그대로 처리하면 메모리가 급증한다. 예를 들어 **15552×2862**
이미지는 24GB GPU에서도 `CUDA out of memory`(≈31GB 할당 시도)가 나서 mock으로 fallback 됐다.
이를 막기 위해 **추론 전 긴 변을 `SAM2_MAX_SIDE`(기본 2048px)로 다운스케일**하고,
분할된 폴리곤 좌표는 **원본 픽셀 좌표로 자동 복원**한다(프런트 좌표계·ROI 계산 그대로 유지).

```bash
export SAM2_MAX_SIDE=2048   # 기본값. 메모리 부족 시 1536/1024로 낮추고, 경계 품질이 필요하면 3072로 올린다(0이면 리사이즈 안 함)
```

- 다운스케일 후에도 OOM이면 캐시를 비우고 **절반 크기로 1회 자동 재시도**한다.
- 트레이드오프: 리사이즈로 미세 에지가 다소 뭉개질 수 있다 → **드롭다운에서 `SAM2Refiner`를 고르면** 경계를 원본 에지에 다시 스냅해 보완한다(아래).

##### SAM2Refiner (룰베이스) — 경계 정밀화

`SAM2Refiner (룰베이스)`는 SAM2와 **같은 설치/체크포인트**를 쓰며 추가 다운로드가 없다. SAM2로 분할한 뒤
각 마스크 경계를 **원본 이미지 에지에 스냅**(가이디드 필터 → 모폴로지 → 최대 연결요소)해
SAM2의 256×256 보간으로 뭉개진 경계를 다듬는다. 드롭다운에서 모델을 택일한다.

- 가이디드 필터에는 `opencv-contrib`(ximgproc)가 필요해 `requirements-gpu.txt`가 `opencv-contrib-python-headless`를 설치한다. 일반 `opencv-python-headless`만 있으면 **모폴로지 평활로 자동 폴백**한다.
- 정밀화 강도 조정(선택):

```bash
export SAM2REFINER_GUIDED_RADIUS=8     # 가이디드 필터 반경(클수록 더 부드럽게). 기본 8
export SAM2REFINER_GUIDED_EPS=0.001    # 에지 보존 강도(작을수록 에지에 더 민감). 기본 1e-3
```

##### SAM2Refiner (딥러닝) — SAMRefiner(ICLR'25) 연동 (선택)

`SAM2Refiner (딥러닝)`은 SAM2 거친 마스크를 **SAMRefiner**(공개 오픈소스 `linyq2117/samrefiner`,
SAM v1/HQ-SAM 가이드 + 측지선 거리 맵, training-free)로 정밀화한다. 진짜 SAM2Refiner(Alibaba,
ICCV'25)는 **소스 비공개**라 동일 목적의 SAMRefiner를 substitute로 쓴다(추후 공개 시 교체).
**설치 안 하면 자동으로 룰베이스 정밀화로 폴백**하므로 선택 사항이다.

> **pip 주의**: `.venv-gpu`를 `uv venv`로 만들었다면 venv 안에 pip이 없어 `pip`이 시스템(3.14)으로
> 새어 `externally-managed-environment` 에러가 난다. 아래 설치는 **`uv pip install`** 로 한다.

```bash
# backend/ 에서 (BK=현재 backend 절대경로로 고정해두면 경로 꼬임 방지)
BK=$PWD

# 1) SAMRefiner + SAM v1 백본 설치(SAM2 venv 안에서)
git clone https://github.com/linyq2117/samrefiner.git
uv pip install -e samrefiner/segment-anything
uv pip install FastGeodis --no-build-isolation --no-cache-dir scipy matplotlib
#   sam_refiner의 utils.py가 matplotlib을 import하므로 함께 설치(누락 시 런타임 폴백)
#   'from sam_refiner import sam_refiner' 가 되도록 PYTHONPATH=$BK/samrefiner
#   (HQ-SAM 쓰면: uv pip install timm==0.6.13, SAMREFINER_USE_HQ=1)

# 2) SAM v1 체크포인트(~2.5GB)
wget -P samrefiner https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
export SAMREFINER_SAM_CHECKPOINT=$BK/samrefiner/sam_vit_h_4b8939.pth
export SAMREFINER_MODEL_TYPE=vit_h   # 메모리 부족 시 vit_l / vit_b
export PYTHONPATH=$BK/samrefiner:$PYTHONPATH
```

- **FastGeodis CUDA**: `uv pip install FastGeodis`가 빌드 시 nvcc(CUDA 툴킷)를 못 찾으면 **CPU 전용**으로
  빌드돼, 추론 때 `RuntimeError: Not compiled with CUDA support`가 난다. 가장 빠른 해결은 **`export
  SAMREFINER_DEVICE=cpu`**(정밀화만 CPU, 한 장 검증엔 충분). GPU 가속이 필요하면 nvcc 설치 후
  `uv pip install FastGeodis --no-build-isolation --no-cache-dir --force-reinstall`로 재빌드한다.
- **메모리 주의**: SAM2(Hiera-L)와 SAM v1(ViT-H)을 동시에 적재하므로 24GB GPU에서도 여유가 빡빡할 수
  있다. OOM 시 `SAMREFINER_MODEL_TYPE`를 낮추거나 `SAM2_MAX_SIDE`를 줄인다.
- 정밀화 강도 조정(선택): `SAMREFINER_ITERS`(5), `SAMREFINER_STRENGTH`(30), `SAMREFINER_GAMMA`(4.0).

#### E. 확인 · 성능 측정

```bash
curl -s http://localhost:8000/api/segment/models | python3 -m json.tool | head
#  → SAM2 항목의 "available": true 이면 성공. UI 드롭다운에서 SAM2 "(미설치)"가 사라진다.

python -m scripts.bench_segment <검사이미지.png> --model sam2 --max-regions 10 --runs 3
#  → 영역 수 · 추론 시간(ms) · GPU 최대 메모리 출력
#  --model sam2_refiner(룰베이스) / sam2_refiner_dl(딥러닝) 로 정밀화 포함 속도·경계 비교 가능

```

#### 매번 실행 (설치 후 일상 구동)

매번 두 터미널을 띄운다(env·venv는 셸마다 다시 설정해야 함):

```bash
# ── 터미널 1 — 백엔드 ──────────────────────────────────────────
cd ~/repo/anomaly_manxi/anomaly-manxi
git checkout main && git pull origin main        # 최신 코드 반영(선택)

cd backend
BK=$PWD

# SAM2Refiner(딥러닝)까지 켜려면 run_sam2.sh 전에 SAMRefiner env를 export
#   (SAM2 체크포인트 env는 run_sam2.sh가 자동 설정)
export SAMREFINER_SAM_CHECKPOINT=$BK/samrefiner/sam_vit_h_4b8939.pth
export SAMREFINER_MODEL_TYPE=vit_h
export PYTHONPATH=$BK/samrefiner:$PYTHONPATH      # 'from sam_refiner import sam_refiner' 가 되도록
export SAMREFINER_DEVICE=cpu                      # FastGeodis가 CPU 빌드면 필수(아니면 RuntimeError)
#   ↑ 위 4줄을 생략하면 sam2_refiner_dl 은 룰베이스 정밀화로 자동 폴백(서버는 정상 동작)

./run_sam2.sh                                     # .venv-gpu + 체크포인트 env + uvicorn(8000)
#   콘솔에 'SAM2Refiner(딥러닝) 활성'이 찍히면 정상

# ── 터미널 2 — 프런트엔드 ──────────────────────────────────────
cd ~/repo/anomaly_manxi/anomaly-manxi/frontend && npm run dev   # http://localhost:5173
```

> 새 터미널을 열면 `export`가 초기화되므로, 백엔드는 항상 **위 env export → `./run_sam2.sh`** 순서로 켠다.

##### 구현된 3개 모델 순차 확인

1. (선택) 가용성 확인 — `curl -s http://localhost:8000/api/segment/models | python3 -m json.tool`
   에서 `sam2`/`sam2_refiner`/`sam2_refiner_dl` 모두 `"available": true`.
2. `http://localhost:5173` 접속 → 검사 이미지를 좌측 뷰어에 드래그드롭.
3. ROI 뷰어 상단 드롭다운을 순서대로 바꿔가며 분할(바꿀 때마다 자동 재분할):
   - **① SAM2** — 기본 분할.
   - **② SAM2Refiner (룰베이스)** — 룰베이스 경계 정밀화.
   - **③ SAM2Refiner (딥러닝)** — 채팅에 `(SAMRefiner 딥러닝 정밀화 적용)`과 **룰베이스 대비 IoU 비교 블록**이
     자동 표시(`평균 IoU: 0.98xx · 다른 픽셀: …`). 첫 분할은 SAM v1을 CPU로 돌려 수십 초 걸릴 수 있다(정상).
   - 채팅으로도 가능: `"SAM2로 분할"`, `"리파이너로 분할"`, `"딥러닝 리파이너로 분할"`.
   - ③에서 IoU 블록이 없거나 `(룰베이스로 폴백)`이 뜨면 → 백엔드 콘솔 로그로 사유 확인(보통 `SAMREFINER_DEVICE=cpu`
     미설정 또는 새 셸이라 env 누락). 자세한 진단은 아래 [검증 절차](#검증-절차--세그멘테이션-모델-비교) 참고.


#### 검증 절차 — 세그멘테이션 모델 비교

브라우저에서 `http://localhost:5173` 접속 후:

1. **백엔드 가용성 확인** — `curl -s http://localhost:8000/api/segment/models | python3 -m json.tool`
   에서 `sam2`/`sam2_refiner`/`sam2_refiner_dl`의 `"available": true` 확인(딥러닝은 SAMRefiner 설치 시 true).
2. **이미지 로드** — 검사 이미지(또는 폴더)를 좌측 뷰어에 드래그드롭하면 ROI 뷰어에 색상·번호 영역이 표시된다.
3. **모델 전환·비교** — ROI 뷰어 상단 드롭다운에서 모델을 바꾸면 그 모델로 재분할된다. 같은 이미지로:
   - **SAM2** → **SAM2Refiner (룰베이스)** → **SAM2Refiner (딥러닝)** 순으로 경계를 육안 비교.
   - 채팅으로도 가능: `"SAM2로 분할"`, `"리파이너로 분할"`(룰베이스), `"딥러닝 리파이너로 분할"`(딥러닝), `"영역 8개로"`.
   - 딥러닝 모델은 응답 note에 적용된 정밀화 레인이 표시된다 — `(SAMRefiner 딥러닝 정밀화 적용)`이면
     실작동, `(SAMRefiner 미설치 → 룰베이스 정밀화로 폴백)`이면 폴백이다(로그를 보지 않아도 화면에서 확인).
   - 딥러닝이 실제 적용되면 **채팅에 룰베이스 대비 IoU 비교가 자동으로 함께 표시**된다(육안 비교 불필요):
     ```
     SAM2Refiner (딥러닝) 모델로 4개 영역을 분할했습니다. (SAMRefiner 딥러닝 정밀화 적용)

     영역별 IoU(룰베이스 vs 딥러닝):
       영역 1: IoU=0.9902
       ...
     평균 IoU: 0.9855 · 다른 픽셀: 8,436
     ```
     `IoU<1.0`·`다른 픽셀>0`이면 딥러닝이 룰베이스와 다른 결과를 낸다는 증거다(폴백 시엔 이 블록이 없다).
4. **(CLI 대안) 딥러닝 실작동 검증** —
   `cd backend && python -m scripts.compare_refiners <이미지.png>` 로 룰베이스 vs 딥러닝 마스크를 수치 비교한다.
   폴백 시 둘은 같은 정밀화를 쓰므로 **IoU=1.000·diff=0(동일) ⇒ 딥러닝 미작동**, 조금이라도 다르면 ⇒ 실작동이다.
5. **속도·메모리 측정** — `python -m scripts.bench_segment <이미지.png> --model sam2_refiner_dl --runs 3`.
   딥러닝은 SAM2+SAM v1 동시 적재라 가장 느리고 메모리가 크다(룰베이스는 추가 모델 없음).
6. **폴백 원인 점검** — 폴백으로 판정되면 서버 로그의 `SAMRefiner 미설치 → 룰베이스 정밀화로 폴백` 경고와 함께,
   아래 셋이 모두 충족됐는지 확인: `import torch / segment_anything / sam_refiner` 가능 + `SAMREFINER_SAM_CHECKPOINT` 파일 존재.

> GPU 없이 UI/워크플로우만 보려면 위 [실행 방법](#실행-방법)의 mock 실행으로 충분하다(분할은 mock).

#### 트러블슈팅

| 증상 | 원인 / 해결 |
|---|---|
| `error: externally-managed-environment` (pip install 시) | `uv venv`엔 pip이 없어 **시스템 pip(3.14)** 으로 샌 것. `pip` 대신 **`uv pip install`** 사용 |
| torch 설치 `no matching distribution` | Python이 3.14 → torch 휠 없음. 위 **A**의 `uv`로 **3.12 venv** 생성 |
| `torch.cuda.is_available()` → `False` | 드라이버/CUDA 불일치 → `nvidia-smi`의 CUDA 버전에 맞는 `cuXXX` 인덱스로 torch 재설치 |
| 초고해상도 이미지에서 `CUDA out of memory`(수십 GB 할당 시도) | 입력이 너무 큼. `SAM2_MAX_SIDE`를 낮춘다(예: `export SAM2_MAX_SIDE=1536`). 위 [초고해상도 이미지 다운스케일](#초고해상도-이미지--다운스케일sam2_max_side) 참고 |
| 첫 분할에서 `CUDA out of memory` | large 대신 `sam2.1_hiera_base_plus.pt` + `SAM2_MODEL_CFG=...sam2.1_hiera_b+.yaml`, 또는 `SAM2_MAX_SIDE`를 낮춤 |
| SAM2를 골랐는데 채팅에 "SAM2를 사용할 수 없어 … mock 분할로 대체" | (1) `.venv-gpu`가 아닌 mock용 `.venv`로 실행, 또는 (2) `SAM2_CHECKPOINT` 미설정/파일 없음. `./run_sam2.sh`로 실행하고 `/api/segment/models`에서 sam2 `available:true` 확인 |
| `SAM2Refiner (딥러닝)`을 골랐는데 룰베이스처럼 보임 | SAMRefiner 미설치/체크포인트 없음 → 의도된 룰베이스 폴백. 서버 로그의 `룰베이스 정밀화로 폴백` 확인 후, `SAMREFINER_SAM_CHECKPOINT`와 `from sam_refiner import sam_refiner` import 경로(PYTHONPATH)를 점검. `compare_refiners`로 `IoU<1.0`이면 실작동 |
| 딥러닝 정밀화에서 `ModuleNotFoundError: No module named 'matplotlib'`(또는 다른 모듈) | SAMRefiner가 의존성을 명시하지 않아 누락된 것. `uv pip install matplotlib`(필요 모듈명) 후 재시도 |
| 딥러닝 정밀화에서 `RuntimeError: Not compiled with CUDA support`(FastGeodis) | FastGeodis가 nvcc 부재로 **CPU 전용** 빌드됨. 빠른 해결 `export SAMREFINER_DEVICE=cpu`(정밀화만 CPU). GPU 가속은 nvcc 설치 후 `uv pip install FastGeodis --no-build-isolation --no-cache-dir --force-reinstall`로 재빌드 |
| 딥러닝 note가 `(딥러닝 정밀화 적용)`인데 결과가 룰베이스와 같음 | 런타임 폴백이 직전엔 설정 기준 예측으로 표시됐을 수 있음 → 현재는 실행 후 `(런타임 오류 → 룰베이스로 폴백)`으로 정정 표시. 서버 로그 `SAMRefiner 정밀화 실패`의 스택트레이스로 원인(예: 위 FastGeodis) 확인 |
| 딥러닝 정밀화 중 `CUDA out of memory` | SAM2+SAM v1 동시 적재. `export SAMREFINER_MODEL_TYPE=vit_l`(또는 `vit_b`)로 낮추거나 `SAM2_MAX_SIDE`를 줄임 |
| sam2 설치 중 CUDA extension 빌드 경고 | 선택 기능이라 **무시 가능**(없어도 동작) |

## 결함 검출 — EfficientAD (Phase 3a)

ROI를 확정하고 **"확정 & 검사"** 를 누르면 선택된 검출 엔진이 이상(anomaly)을 찾아 **히트맵 + 결함 측정표**를
돌려준다. 세그멘테이션과 동일한 교체형 레지스트리(`backend/app/services/detection/`)이며, 엔진이 미설치/미학습이면
**mock으로 자동 폴백**한다(개발 환경 워크플로우 확인용).

| 모델 | 상태 | 특징 |
|---|---|---|
| **EfficientAD** | 구현(기본) | raw torch student-teacher + AE(anomalib 비의존). 품목당 모델 1개(OCOM), ms급 추론·픽셀 이상맵 |
| **DLVP-CLIP** | 구현(베이스라인) | OpenCLIP(ViT-L-14-336) zero-shot(무학습). 정상/이상 텍스트 프롬프트(품목명) 유사도 + 윈도우 이상맵(+선택 HFD). 미등록 신규 품목 콜드스타트 |
| **mock** | 구현 | GPU 없이 워크플로우/측정 검증 |
| Dinomaly2 | 예정 | few-shot 다품목 |

### DLVP-CLIP zero-shot 검증 (Phase 3c)

품목별 학습 없이 CLIP만으로 동작한다(첫 실행 시 가중치 자동 다운로드, 네트워크 필요). 설치 후
**실엔진이 도는지(mock 폴백 아님)** 를 한 명령으로 확인한다:

```bash
pip install open-clip-torch PyWavelets    # PyWavelets는 선택(HFD). GPU venv는 uv pip install
python -m scripts.verify_dlvp_clip --image <품목이미지.png> --object "metal sheet"
#  → "✓ 실엔진 실행 (clip-zeroshot)" + 프롬프트/임계 반응이 보이면 실동작.
#     "✗ mock 폴백"이면 출력된 사유(torch/open_clip 미설치 등)를 따라 설치.
#  --image 생략 시 합성 정상/이상 쌍으로 (A)실엔진 여부만 확인(실신호는 실이미지 권장).
export DLVP_CLIP_DEVICE=cuda              # 선택(기본 자동) · UI ⚙ 재로딩 설정에서도 변경 가능
```

> 가용성은 `GET /api/detect/models`의 `dlvp_clip`가 `available:true`. UI에서는 검출 드롭다운
> **DLVP-CLIP** 선택 → ⚙ 파라미터의 **품목명**을 대상에 맞게 적은 뒤 "확정 & 검사" → 진단 줄의
> `판정원천: clip-zeroshot`로 실동작을 확인한다. 국소 정밀도는 coarse(측정 노이지)가 정상 특성이다.

- **ROI = 측정·보고 범위**: 전체(정렬) 이미지에 검출 → 이상맵(분위수 캘리브레이션·local↔global 결합) →
  `EFFICIENTAD_THRESHOLD`(표시 정규화 0~1) 임계 → ROI 마스크와 교집합한 결함만 연결요소별 측정.
- **학습(enrollment)**: raw torch 루프. 품목 정상 이미지로 `python -m scripts.train_efficientad ...` → 우리 단일 `.pt`.
  teacher 가중치는 `--teacher-dir`(권장) 또는 anomalib 자동 다운로드. batch=1·Normalize 금지·ImageNette 필요.
  상세 `docs/EfficientAD.md` §5·§11, 설계 의도 `docs/기획서.md` §9.6.
- **실행(GPU PC)**: 산출물 경로만 지정하면 된다. 가용성은 `GET /api/detect/models`의 `efficient_ad`가 `available:true`.

```bash
export EFFICIENTAD_MODEL_PATH=$(pwd)/models/battery_tab.pt   # train_efficientad --out 로 만든 .pt(품목별)
export EFFICIENTAD_DEVICE=cuda          # 선택(기본: cuda 가능 시 cuda)
```

> **EfficientAD/SAM이 ✗(미설치)로 뜨면** → 아래 "실행 방법"의 [모델이 미설치(✗)로 뜰 때 — 체크리스트](#모델이-미설치로-뜰-때--체크리스트)
> 를 따른다(경로 · `runtime_settings.json` 우선순위 · 의존성 점검).

> 위 환경변수는 아래 **모델 파라미터 컨트롤 패널의 "재로딩 설정"** 에서 UI로도 바꿀 수 있다(env 없이 모델 교체).

## 모델 파라미터 컨트롤 패널

ROI 뷰어 툴바의 **⚙ 파라미터** 버튼을 누르면 선택된 분할/검출 모델의 파라미터를 한 패널에서 확인·조정한다.
각 항목에 **의미(무엇인지)와 기대효과(바꾸면 어떻게 되는지)** 가 함께 표시된다. 두 종류로 나뉜다:

- **라이브 파라미터**(요청마다·즉시 반영, 서버 무상태): 슬라이더/입력으로 바꾸면 다음 분할/검사부터 적용된다
  (값은 브라우저에 모델별 저장). 전송 경로는 `POST /api/segment`·`/api/detect`의 `params`(JSON) 폼.
  - SAM2: `points_per_side` · `pred_iou_thresh` · `stability_score_thresh` · `min_mask_region_area` · `max_side`
  - SAM2Refiner(룰): `guided_radius` · `guided_eps` / (딥러닝): `iters` · `strength` · `gamma`
  - EfficientAD: `threshold`(pred_mask 없을 때) · `min_component_size`
- **재로딩 설정**(적용 버튼·전역·모델 재적재): 체크포인트·디바이스·`model_type`·`model_path`를 UI에서 바꿔
  **적용**하면 서버가 설정을 파일에 저장하고(재시작 후 유지) 해당 캐시를 비워 다음 추론에 재적재한다.
  - 즉 `SAM2_CHECKPOINT` · `EFFICIENTAD_MODEL_PATH` · `*_DEVICE` · `SAMREFINER_MODEL_TYPE` 등을 **env 대신 UI에서** 바꿀 수 있다.
  - 저장: `backend/runtime_settings.json`(.gitignore). 우선순위는 **UI 설정 > env > 기본값**.
  - API: `GET /api/settings`(현재값) · `POST /api/settings`(적용 후 갱신된 모델 가용성 반환).

## 사전 준비물 (Prerequisites)

처음 실행하는 PC라면 아래 도구가 필요합니다. (Debian/Ubuntu 기준)

- **Python 3.11 이상** + `venv`, `pip`
  - `requirements.txt`는 버전 하한만 고정(`>=`)하므로 Python 3.11~3.14에서
    각 버전용 최신 휠을 받아 설치됩니다(소스 빌드 없이).
  ```bash
  sudo apt update
  # 시스템 파이썬 버전에 맞는 venv 패키지 설치 (예: 3.14면 python3.14-venv)
  sudo apt install -y python3-venv python3-pip
  ```
- **Node.js 18+ (npm 포함)** — Vite 개발 서버용.
  ```bash
  # 가장 간단: apt (설치 후 node -v 가 18 이상인지 확인)
  sudo apt install -y nodejs npm
  # node가 너무 오래됐다면 nvm 사용 (curl 필요: sudo apt install -y curl)
  curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
  export NVM_DIR="$HOME/.nvm"; [ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"
  nvm install 22
  ```

## 실행 방법

이 절은 **새 PC에서 이 소스가 제공하는 모든 기능을 실행**하기 위한 종합 가이드입니다. 먼저
[사전 준비물](#사전-준비물-prerequisites)을 설치한 뒤, 아래 **0) 기능 → 실행 방법** 표에서 켜려는 기능의
경로(Path)를 고릅니다. 무거운 설치/체크포인트/트러블슈팅 상세는 위의
[SAM2 실제 사용 (GPU PC)](#sam2-실제-사용-gpu-pc--검증된-설치-절차) ·
[결함 검출 — EfficientAD](#결함-검출--efficientad-phase-3a) ·
[모델 파라미터 컨트롤 패널](#모델-파라미터-컨트롤-패널) 절을 참고합니다(여기서는 실행 흐름만 정리).

> 아래 경로는 **레포 루트**(`anomaly-manxi/`) 기준입니다. `backend`와 `frontend`는 서로 **형제 폴더**이므로
> 한쪽 폴더 안에서 다른 쪽으로 바로 `cd` 하면 실패합니다. 항상 루트에서 시작하세요.

### 0) 기능 → 실행 방법 한눈에

| 기능 | 동작 조건 | 켜는 법 | 확인 |
|---|---|---|---|
| UI·ROI 워크플로우·측정·표시 | 항상(GPU 불필요) | **Path A** | 화면 동작 |
| mock 분할 / mock 검출 | 항상 | **Path A** | 드롭다운에서 `mock` |
| SAM2 자동 분할 | torch+sam2+체크포인트 | **Path B** | `/api/segment/models` → `sam2` `available:true` |
| SAM2Refiner (룰베이스) | SAM2와 동일(추가 설치 없음) | **Path B** | `sam2_refiner` `available:true` |
| SAM2Refiner (딥러닝) | +segment_anything+sam_refiner+SAM v1 ckpt | **Path B** + SAMRefiner 설치 | `sam2_refiner_dl` `available:true` |
| EfficientAD 결함 검출 | torch + 학습된 `.pt`(추론은 anomalib 불필요) | **Path B** + 품목 학습 | `/api/detect/models` → `efficient_ad` `available:true` |
| 모델 파라미터 패널(라이브/재로딩) | 항상(백엔드+프런트만) | 추가 실행 없음 | ROI 뷰어 **⚙ 파라미터** |
| 단일 서버 배포(dev 서버 없이) | 프런트 빌드 | **Path C** | `http://localhost:8000` 단독 |

> 선택한 모델이 미설치/미가용이면 **자동으로 mock으로 폴백**하고 응답 note에 사유를 표시합니다(어느 PC에서도 안전).

### Path A — 기본 실행 (mock, GPU 불필요)

UI·ROI 워크플로우·측정/표시·**파라미터 패널**까지 그대로 동작하고, **분할/검출만 mock**입니다.

**1) 백엔드 (FastAPI)** — 터미널 1
```bash
cd backend
python3 -m venv .venv          # 3.12 사용 시: python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**2) 프론트엔드 (React)** — 터미널 2 (레포 루트에서 시작)
```bash
cd frontend
npm install
npm run dev          # http://localhost:5173 (백엔드 8000으로 프록시)
```
브라우저에서 `http://localhost:5173` 접속.

### Path B — 전체 기능 실행 (GPU PC)

실제 **SAM2 / SAM2Refiner(룰·딥러닝) / EfficientAD**를 켭니다. venv(`.venv-gpu`)·torch·딥러닝 의존성
**설치 상세는 위 절**을 따르고(중복 방지), 여기서는 **실행 명령**만 정리합니다. 프런트는 Path A의 2)와 동일합니다.

> **한 번에 다 켜기(권장): `./run_all.sh`** — 체크포인트 경로를 `.env`에 한 번만 적어두면 한 명령으로
> 모든 모델 env를 세팅하고 서버를 실행하며, 각 모델 가용성(✓/✗)을 콘솔에 출력합니다.
> ```bash
> cd backend
> cp .env.example .env       # ⚠ 한 번만! (다시 실행하면 편집 내용이 덮어써짐)
> #   체크포인트가 표준 위치(backend/checkpoints, backend/models)에 있으면 .env 편집 없이 그대로 동작.
> #   다른 위치면 .env 의 경로만 절대경로로 수정.
> ./run_all.sh               # .venv-gpu 활성화 + 모든 env + 가용성 출력 + uvicorn(8000)
> # 다른 터미널: cd frontend && npm run dev
> ```
> 콘솔의 `✓ sam2 …`, `✓ sam2_refiner_dl …`, `✓ efficient_ad …` 가 모두 ✓면 전체 기능이 켜진 것입니다
> (✗는 옆에 사유가 표시됨 → 그 모델만 mock·룰베이스로 폴백). `.env`에 `/abs/path/to/...` 예시 경로가 그대로
> 남아 있으면 런처가 자동 무시하고 표준 위치를 찾으며, `backend/models`에 `.pt`가 하나뿐이면 EfficientAD를
> 자동 선택합니다. 아래는 `run_all.sh` 없이 직접 켜는 방법입니다.

- **공통 설치**: `.venv-gpu`(Python 3.12) + `torch`(CUDA 인덱스 URL) + `uv pip install -r requirements-gpu.txt`.
  자세히 → [SAM2 실제 사용 (GPU PC)](#sam2-실제-사용-gpu-pc--검증된-설치-절차).
- **SAM2 (+ 룰베이스 리파이너)** — 체크포인트만 받으면 둘 다 켜집니다(룰 리파이너는 추가 설치 없음):
  ```bash
  cd backend
  export SAM2_CHECKPOINT=$(pwd)/checkpoints/sam2.1_hiera_large.pt
  export SAM2_MODEL_CFG=configs/sam2.1/sam2.1_hiera_l.yaml
  ./run_sam2.sh        # .venv-gpu 활성화 + env + uvicorn(8000)
  ```
- **SAM2Refiner (딥러닝)** — SAMRefiner 설치 후, `run_sam2.sh` 전에 env 추가 export(미설치 시 룰베이스로 폴백):
  ```bash
  export SAMREFINER_SAM_CHECKPOINT=$(pwd)/samrefiner/sam_vit_h_4b8939.pth
  export SAMREFINER_MODEL_TYPE=vit_h            # 메모리 부족 시 vit_l/vit_b
  export PYTHONPATH=$(pwd)/samrefiner:$PYTHONPATH
  export SAMREFINER_DEVICE=cpu                  # FastGeodis가 CPU 빌드면 필수
  ./run_sam2.sh
  ```
- **EfficientAD 결함 검출** — 품목 정상 이미지로 모델을 학습한 뒤 경로를 지정:
  ```bash
  # 1) 품목 학습(enrollment) → models/<품목>.pt
  python -m scripts.train_efficientad --normal-dir <정상이미지폴더> --out models/battery_tab.pt
  # 2) 추론에 사용(실제 .pt 파일 경로 — 디렉터리 아님)
  export EFFICIENTAD_MODEL_PATH=$(pwd)/models/battery_tab.pt
  export EFFICIENTAD_DEVICE=cuda               # 선택(기본 자동)
  ```
  > 위 체크포인트·디바이스 env는 **⚙ 파라미터 → 재로딩 설정**에서 UI로도 바꿀 수 있습니다(env 없이 모델 교체).

### Path C — 단일 서버 배포 (프런트 빌드 → 백엔드 정적 서빙)

Vite dev 서버 없이 **백엔드 하나(8000)** 로 UI까지 서빙합니다.
```bash
cd frontend && npm install && npm run build    # dist/ 생성
cp -r dist/* ../backend/app/static/            # 백엔드 정적 폴더로 복사
cd ../backend && uvicorn app.main:app --port 8000   # 또는 ./run_sam2.sh
# → http://localhost:8000 (app/static 가 있으면 프런트까지 단독 서빙)
```

### CLI 스크립트 (학습·검증)

```bash
cd backend     # .venv 또는 .venv-gpu 활성화 상태에서
```
| 스크립트 | 용도 | 실행 |
|---|---|---|
| `train_efficientad` | 품목 정상 학습 → `model.pt`(enrollment) | `python -m scripts.train_efficientad --normal-dir <폴더> --out <model.pt>` |
| `bench_segment` | 분할 속도·GPU 메모리 측정 | `python -m scripts.bench_segment <이미지> --model sam2 --runs 3` |
| `compare_refiners` | 룰 vs 딥러닝 정밀화 IoU 비교 | `python -m scripts.compare_refiners <이미지>` |

### 가용성·동작 확인

```bash
curl -s http://localhost:8000/api/health
curl -s http://localhost:8000/api/segment/models | python3 -m json.tool   # sam2 / sam2_refiner / sam2_refiner_dl
curl -s http://localhost:8000/api/detect/models  | python3 -m json.tool   # efficient_ad
curl -s http://localhost:8000/api/settings       | python3 -m json.tool   # 재로딩 설정 현재값
```

### 모델이 미설치(✗)로 뜰 때 — 체크리스트

`./run_all.sh` 콘솔이나 UI 드롭다운에 `✗ <모델> → <사유>`가 보이면 **사유에 따라** 조치한다.

1. **`체크포인트 파일 없음: /abs/path/to/...`** — `.env`가 예시 경로 그대로다.
   - `backend/.env`를 **실제 경로로 한 번만** 설정한다. ⚠ **`cp .env.example .env`를 다시 실행하지 말 것** —
     매번 `.env`를 예시값(`/abs/path/to/...`)으로 덮어쓴다. (표준 위치에 파일이 있으면 최신 런처는 예시 경로를
     자동 무시하고 표준 위치를 찾는다.)
2. **`.env`는 올바른데도 `/abs/path/to/...`(또는 옛 경로)가 계속 뜬다** — `backend/runtime_settings.json`이
   `.env`보다 **우선**한다(전에 UI ⚙ 재로딩 설정에서 적용한 값이 저장됨). 우선순위:
   **`runtime_settings.json`(UI) > `.env`(env) > 기본값**.
   ```bash
   cd backend
   cat runtime_settings.json      # 어떤 경로가 우선되는지 확인(/abs/path/to 등)
   rm -f runtime_settings.json    # 삭제하면 .env 값이 쓰임 (또는 UI에서 올바른 경로로 다시 적용)
   ```
3. **`torch 미설치` / `sam2 패키지 미설치`** — 그 `.venv-gpu`에 의존성이 없다.
   EfficientAD 추론은 `torch`(+학습된 `.pt`)만 필요(anomalib 불필요), SAM2는 `torch`+`sam2` 필요(설치는 위 GPU 설치 절 참고).
4. **`구현 예정입니다.`** (sam3 / edge_sam / dinomaly2 / dlvp_clip) — 아직 미구현(정상). mock으로 폴백된다.

> `sam2_refiner_dl`은 SAM2만 되면 ✓(사용 가능)지만, **실제 딥러닝 정밀화**는 SAM v1 체크포인트
> (`SAMREFINER_SAM_CHECKPOINT`) + SAMRefiner 설치가 있을 때만이고, 없으면 룰베이스로 동작한다(미설치 아님).

### "히트맵은 빨간데 결함 0건"일 때

히트맵은 `anomaly_map`을 **이미지별 min-max로 정규화**해 그리므로 정상 이미지도 늘 빨갛게 보인다(절대 이상
아님). 결함 판정은 **보정 `pred_mask`(없으면 임계) ∩ ROI → 연결요소(≥`min_component_size`)** 로 별개로 한다.
검사하면 채팅에 **진단 줄**이 떠 원인을 수치로 구분해 준다:

- `이상 0px(전체) …` → **모델이 정상으로 판정**(빨강은 상대 대비 착시) → 학습셋/임계 점검
- `이상 N>0px → ROI안 0px` → **이상영역이 ROI 밖** → ROI/분할(SAM) 재설정
- `ROI안 >0px → 통과 0` → **최소 결함크기로 걸러짐** → ⚙ 파라미터의 `min_component_size`↓

### 모델 파라미터 패널 (추가 실행 없음)

백엔드+프런트만 떠 있으면 ROI 뷰어 툴바의 **⚙ 파라미터**에서 분할/검출 모델의 파라미터를 조정합니다 — 별도
프로세스가 필요 없습니다. **라이브**(슬라이더, 다음 검사부터 즉시)와 **재로딩 설정**(체크포인트·디바이스 교체 →
적용 시 재적재·파일 저장)을 한 패널에서 다룹니다. 상세는 [모델 파라미터 컨트롤 패널](#모델-파라미터-컨트롤-패널) 참고.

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
| `pip install`에서 numpy/pillow 빌드 에러 | 구버전 핀이 최신 Python(예: 3.14)용 휠이 없어 발생. 현재 `requirements.txt`는 `>=`로 완화되어 해결됨. 여전히 난다면 `pip install --upgrade pip` 후 재시도하거나 Python 3.12로 venv 재생성 |
