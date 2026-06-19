# backend — FastAPI

대화형 결함 검사 백엔드. Phase 1은 **mock 검출**(GPU 불필요).

## 실행

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

- API 문서: http://localhost:8000/docs
- 헬스체크: http://localhost:8000/api/health

## 엔드포인트

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/api/health` | 상태 확인 |
| POST | `/api/chat` | 대화 워크플로우 + 세그먼트 조작 명령 파싱 |
| GET | `/api/segment/models` | 세그멘테이션 모델 목록(+가용 여부/설명) |
| POST | `/api/segment` | 이미지(multipart) + model + max_regions → 영역 분할(미가용 시 mock fallback) |
| POST | `/api/roi/refine` | 대략 영역 → 정밀 ROI (룰베이스 stub) |
| POST | `/api/detect` | 이미지(multipart) + ROI → 히트맵 + 결함 측정값 |

> 실제 SAM2 추론은 선택 의존성(`requirements-gpu.txt` + 체크포인트). 설치/체크포인트가 없으면
> `/api/segment`는 자동으로 mock 분할로 fallback 한다. 설치 가이드는 루트 `README.md` 참고.

## 테스트

```bash
pytest
```

## 구조

```
app/
  main.py              # FastAPI 앱 + 라우터 + (프로덕션) 정적 서빙
  schemas.py           # Pydantic 데이터 계약
  api/                 # chat / roi / segment / detect 라우터
  services/
    roi_refine.py      # ROI 정밀화 (룰베이스 stub)
    mock_detection.py  # mock 검출 (Phase 3에서 PyTorch로 교체)
    measurements.py    # 측정 계산 + mask→polygon
    segmentation/      # ROI 세그멘테이션 모델 레지스트리
      base.py          #   SegmentationModel 추상 인터페이스 + 색상 팔레트
      mock_model.py    #   numpy mock 분할(항상 가용)
      sam2_model.py    #   SAM2 실제 추론(optional: torch/sam2/체크포인트)
      planned_models.py#   SAM2Refiner/SAM3/EdgeSAM 메타데이터(구현 예정)
      registry.py      #   모델 등록/조회 (새 모델 추가 지점)
      commands.py      #   채팅 명령 → SegmentOp 파싱
scripts/
  bench_segment.py     # 세그멘테이션 성능 벤치마크(GPU PC용)
run_sam2.sh            # SAM2 백엔드 실행 헬퍼(.venv-gpu 활성화 + env + uvicorn)
```

> SAM2 실제 사용(GPU) 설치·실행 절차는 루트 `README.md`의 "SAM2 실제 사용 (GPU PC)" 참고.
