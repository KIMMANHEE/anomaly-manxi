#!/usr/bin/env bash
# 전체 기능 한 번에 켜는 백엔드 런처.
#   사용: backend/.env 에 체크포인트 경로를 적어두고  ->  backend/ 에서  ./run_all.sh
# - .venv-gpu(Python 3.12) 활성화
# - backend/.env 로드(있으면) → SAM2 / SAM2Refiner(룰·딥러닝) / EfficientAD env 일괄 설정
# - 각 모델 가용성(체크포인트/모델 파일 존재)을 콘솔에 출력
# - uvicorn 실행 (포트 8000). 프런트는 별도 터미널: cd frontend && npm run dev
# 사전 설치(최초 1회)는 README "SAM2 실제 사용 (GPU PC)" + "결함 검출 — EfficientAD" 참고.
set -euo pipefail

cd "$(dirname "$0")"
BK="$(pwd)"

VENV=".venv-gpu"
if [[ ! -f "$VENV/bin/activate" ]]; then
  echo "[run_all] $VENV 가 없습니다. README의 'SAM2 실제 사용 (GPU PC) > A' 를 먼저 진행하세요." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# backend/.env 로드(있으면). KEY=값 라인을 모두 export.
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
  echo "[run_all] .env 로드됨"
else
  echo "[run_all] .env 없음 → 기본값/현재 env 사용 ('.env.example' 복사해 경로를 채우면 편함)"
fi

# .env.example 의 자리표시 경로(/abs/path/to/...)가 그대로 남아 있으면 무시 →
# 아래 기본값/자동탐지가 적용되도록 한다(cp .env.example .env 만 하고 안 고친 경우 자동 복구).
for _v in SAM2_CHECKPOINT SAM2_MODEL_CFG SAMREFINER_SAM_CHECKPOINT EFFICIENTAD_MODEL_PATH; do
  case "${!_v:-}" in
    */abs/path/to/*)
      unset "$_v"
      echo "[run_all] $_v 의 예시 경로(/abs/path/to/...) 무시 → 기본값/자동탐지 사용"
      ;;
  esac
done

# 기본값(이미 export/.env 로 설정돼 있으면 그 값 유지)
export SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-$BK/checkpoints/sam2.1_hiera_large.pt}"
export SAM2_MODEL_CFG="${SAM2_MODEL_CFG:-configs/sam2.1/sam2.1_hiera_l.yaml}"
export SAMREFINER_MODEL_TYPE="${SAMREFINER_MODEL_TYPE:-vit_h}"
# SAMRefiner 클론이 있으면 import 경로 추가('from sam_refiner import sam_refiner')
if [[ -d "$BK/samrefiner" ]]; then
  export PYTHONPATH="$BK/samrefiner:${PYTHONPATH:-}"
fi

# EfficientAD 경로가 미설정/없음이고 models/ 에 .pt 가 하나뿐이면 자동 선택(편의).
if [[ -z "${EFFICIENTAD_MODEL_PATH:-}" || ! -f "${EFFICIENTAD_MODEL_PATH:-}" ]]; then
  mapfile -t _pts < <(ls -1 "$BK"/models/*.pt 2>/dev/null || true)
  if [[ ${#_pts[@]} -eq 1 ]]; then
    export EFFICIENTAD_MODEL_PATH="${_pts[0]}"
    echo "[run_all] EfficientAD 모델 자동 선택: $EFFICIENTAD_MODEL_PATH"
  fi
fi

# 가용성 점검: 앱이 실제로 판정하는 가용성(미설치 이유 포함)을 그대로 출력 — UI와 100% 일치.
# (find_spec/isfile만 보므로 torch 적재 없이 가볍다. import 실패 시 조용히 생략하고 서버는 그대로 시작.)
echo "[run_all] ───────── 모델 가용성 ─────────"
python - <<'PY' 2>/dev/null || echo "[run_all] (가용성 자동 점검 생략 — /api/segment/models 로 확인)"
from app.services.segmentation import list_model_infos as seg
from app.services.detection import list_model_infos as det
for m in [*seg(), *det()]:
    mark = "✓" if m.available else "✗"
    extra = "" if m.available else f"  → {m.unavailable_reason}"
    print(f"[run_all] {mark} {m.id}{extra}")
PY
# EfficientAD 경로가 비었거나 파일이 없으면, 실제 존재하는 .pt 후보를 알려준다.
if [[ -z "${EFFICIENTAD_MODEL_PATH:-}" || ! -f "${EFFICIENTAD_MODEL_PATH:-}" ]]; then
  cands="$(ls -1 "$BK"/models/*.pt "$BK"/checkpoints/*.pt 2>/dev/null || true)"
  if [[ -n "$cands" ]]; then
    echo "[run_all]   ↳ 발견된 .pt 후보 — 이 중 하나를 .env 의 EFFICIENTAD_MODEL_PATH 에 지정하세요:"
    while IFS= read -r f; do echo "[run_all]       $f"; done <<< "$cands"
  else
    echo "[run_all]   ↳ backend/models, backend/checkpoints 에 .pt 가 없습니다 → 먼저 학습(scripts.train_efficientad)하세요."
  fi
fi
echo "[run_all] ────────────────────────────────"
echo "[run_all] 프런트는 별도 터미널에서: cd frontend && npm run dev"
echo "[run_all] 확인: curl -s http://localhost:8000/api/segment/models | python3 -m json.tool"

exec uvicorn app.main:app --reload --port 8000
