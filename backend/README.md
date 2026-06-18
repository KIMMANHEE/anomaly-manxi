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
| POST | `/api/chat` | 대화 워크플로우 진행 |
| POST | `/api/roi/refine` | 대략 영역 → 정밀 ROI (Phase 2에서 딥러닝/룰베이스) |
| POST | `/api/detect` | 이미지(multipart) + ROI → 히트맵 + 결함 측정값 |

## 테스트

```bash
pytest
```

## 구조

```
app/
  main.py            # FastAPI 앱 + 라우터 + (프로덕션) 정적 서빙
  schemas.py         # Pydantic 데이터 계약
  api/               # chat / roi / detect 라우터
  services/
    roi_refine.py    # ROI 정밀화 (Phase 2 자리)
    mock_detection.py# mock 검출 (Phase 3에서 PyTorch로 교체)
    measurements.py  # 측정 계산 (width/height/length/area/diameter/perimeter)
```
