"""Mock 세그멘테이션 — GPU/모델 없이 numpy만으로 N개 타원 영역 생성.

실제 모델(SAM2 등)이 설치되지 않은 개발 환경에서 워크플로우를 검증하는 fallback.
"""
from __future__ import annotations

import math

from PIL import Image

from app.schemas import Point, SegmentRegion
from app.services.segmentation.base import PALETTE, SegmentationModel


def _ellipse_polygon(cx: float, cy: float, rx: float, ry: float, n: int = 28) -> list[Point]:
    pts: list[Point] = []
    for i in range(n):
        t = 2 * math.pi * i / n
        pts.append(Point(x=cx + rx * math.cos(t), y=cy + ry * math.sin(t)))
    return pts


def mock_segments(image_width: int, image_height: int, max_regions: int = 3) -> list[SegmentRegion]:
    """가로로 균등 배치된 max_regions개의 타원 영역을 결정적으로 생성한다."""
    n = max(1, int(max_regions))
    w = float(image_width)
    h = float(image_height)
    cy = h * 0.5
    ry = h * 0.30
    rx = min(w * 0.12, (w / n) * 0.4)
    segments: list[SegmentRegion] = []
    for i in range(n):
        fx = (i + 0.5) / n          # 균등 분포 중심
        segments.append(
            SegmentRegion(
                id=i + 1,
                name="",
                is_roi=True,
                points=_ellipse_polygon(w * fx, cy, rx, ry),
                color=PALETTE[i % len(PALETTE)],
            )
        )
    return segments


class MockSegmentation(SegmentationModel):
    id = "mock"
    label = "Mock (개발용)"
    status = "implemented"
    features = "딥러닝 모델 없이 numpy로 생성하는 가짜 분할(개발/테스트용)."
    use_cases = "GPU가 없는 개발 환경에서 UI·워크플로우 확인."
    expected_effects = "실제 검출력 없음. 실제 분할은 SAM2 등 모델을 설치하세요."

    def is_available(self) -> bool:
        return True

    def segment(
        self, image: Image.Image, max_regions: int, params: dict | None = None
    ) -> list[SegmentRegion]:
        w, h = image.size
        return mock_segments(w, h, max_regions)
