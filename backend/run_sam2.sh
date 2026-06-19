#!/usr/bin/env bash
# SAM2 백엔드 실행 헬퍼.
#   사용: backend/ 에서  ./run_sam2.sh
# - .venv-gpu(Python 3.12) 활성화
# - SAM2 체크포인트/Config 환경변수 기본값 설정(미리 export 했으면 그 값 우선)
# - uvicorn 실행 (포트 8000)
# 사전 준비(최초 1회)는 README의 "SAM2 실제 사용 (GPU PC)" 참고.
set -euo pipefail

cd "$(dirname "$0")"

VENV=".venv-gpu"
if [[ ! -f "$VENV/bin/activate" ]]; then
  echo "[run_sam2] $VENV 가 없습니다. README의 'SAM2 실제 사용 (GPU PC) > A' 를 먼저 진행하세요." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# 환경변수 기본값(이미 export 되어 있으면 유지)
export SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-$(pwd)/checkpoints/sam2.1_hiera_large.pt}"
export SAM2_MODEL_CFG="${SAM2_MODEL_CFG:-configs/sam2.1/sam2.1_hiera_l.yaml}"

if [[ ! -f "$SAM2_CHECKPOINT" ]]; then
  echo "[run_sam2] 체크포인트가 없습니다: $SAM2_CHECKPOINT" >&2
  echo "[run_sam2] README의 'C. 체크포인트 다운로드'를 진행하거나 SAM2_CHECKPOINT 를 export 하세요." >&2
  echo "[run_sam2] (체크포인트 없이도 서버는 뜨지만 SAM2 는 mock 으로 fallback 됩니다.)" >&2
fi

# SAM2Refiner(딥러닝) 선택 의존성 — SAMREFINER_SAM_CHECKPOINT 가 설정돼 있으면 그대로 쓰고,
# 없으면 'sam2_refiner_dl' 모델은 룰베이스 정밀화로 폴백한다(서버는 정상 동작).
export SAMREFINER_MODEL_TYPE="${SAMREFINER_MODEL_TYPE:-vit_h}"
if [[ -n "${SAMREFINER_SAM_CHECKPOINT:-}" ]]; then
  if [[ -f "$SAMREFINER_SAM_CHECKPOINT" ]]; then
    echo "[run_sam2] SAMREFINER_SAM_CHECKPOINT=$SAMREFINER_SAM_CHECKPOINT (type=$SAMREFINER_MODEL_TYPE) → SAM2Refiner(딥러닝) 활성"
  else
    echo "[run_sam2] SAMREFINER_SAM_CHECKPOINT 경로에 파일이 없습니다: $SAMREFINER_SAM_CHECKPOINT → 딥러닝 정밀화는 룰베이스로 폴백" >&2
  fi
else
  echo "[run_sam2] (SAMREFINER_SAM_CHECKPOINT 미설정 → SAM2Refiner(딥러닝)은 룰베이스 정밀화로 폴백)"
fi

echo "[run_sam2] SAM2_CHECKPOINT=$SAM2_CHECKPOINT"
echo "[run_sam2] SAM2_MODEL_CFG=$SAM2_MODEL_CFG"
exec uvicorn app.main:app --reload --port 8000
