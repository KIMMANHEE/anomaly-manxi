from PIL import Image

from app.services.segmentation import (
    auto_segment,
    mock_segments,
    parse_segment_command,
    run_segmentation,
)
from app.services.segmentation.registry import get_model, known_model_ids
from app.services.segmentation.samrefiner import samrefiner_available


def test_auto_segment_returns_multiple_regions():
    segs = auto_segment(1000, 800)
    assert len(segs) >= 2
    # 인덱스는 1부터 연속
    assert [s.id for s in segs] == list(range(1, len(segs) + 1))
    for s in segs:
        assert s.is_roi is True
        assert s.name == ""
        assert len(s.points) >= 8          # 폴리곤 윤곽
        assert s.color.startswith("#")


def test_auto_segment_respects_max_regions():
    assert len(auto_segment(1000, 800, 6)) == 6
    assert len(auto_segment(1000, 800, 1)) == 1


def test_parse_rename():
    op = parse_segment_command("1번 영역을 'tab'이라는 이름으로 변경해줘")
    assert op is not None
    assert op.op == "rename"
    assert op.target_id == 1
    assert op.name == "tab"


def test_parse_reclassify_background():
    op = parse_segment_command("3번 영역은 ROI가 아니고 background야")
    assert op is not None
    assert op.op == "reclassify"
    assert op.target_id == 3
    assert op.is_roi is False


def test_parse_adjust_left_grow():
    op = parse_segment_command("1번 영역을 왼쪽으로 3px 키워줘")
    assert op is not None
    assert op.op == "adjust"
    assert op.target_id == 1
    assert op.dx < 0          # 왼쪽 이동
    assert op.scale > 1.0     # 확대


def test_parse_resegment():
    op = parse_segment_command("영역 8개로 나눠줘")
    assert op is not None
    assert op.op == "resegment"
    assert op.max_regions == 8


def test_parse_set_model():
    # SAM2/리파이너 계열 표현은 모두 유일 실엔진 sam2_refiner_dl로 매핑된다.
    op = parse_segment_command("SAM2Refiner로 분할해줘")
    assert op is not None
    assert op.op == "set_model"
    assert op.model == "sam2_refiner_dl"

    op2 = parse_segment_command("mock 모델 사용")
    assert op2 is not None and op2.op == "set_model" and op2.model == "mock"


def test_parse_set_model_dl():
    op = parse_segment_command("SAM2Refiner 딥러닝으로 분할해줘")
    assert op is not None
    assert op.op == "set_model"
    assert op.model == "sam2_refiner_dl"
    # '리파이너'·'sam2'만 있어도 유일 실엔진 딥러닝 리파이너로 흡수
    op2 = parse_segment_command("리파이너로 분할")
    assert op2 is not None and op2.model == "sam2_refiner_dl"
    op3 = parse_segment_command("sam2로 분할")
    assert op3 is not None and op3.model == "sam2_refiner_dl"


def test_dl_model_registered():
    ids = known_model_ids()
    assert "sam2_refiner_dl" in ids
    m = get_model("sam2_refiner_dl")
    assert m.status == "implemented"
    assert m.label == "SAM2Refiner (딥러닝)"


def test_samrefiner_unavailable_in_dev():
    # torch/segment_anything/sam_refiner/체크포인트 없는 개발 환경 → False, 크래시 없음
    assert samrefiner_available() is False


def test_dl_model_falls_back_to_mock_in_dev():
    # dev에선 SAM2 미설치 → is_available()=False → run_segmentation이 mock fallback
    assert get_model("sam2_refiner_dl").is_available() is False
    img = Image.new("RGB", (200, 150), "white")
    res = run_segmentation(img, "sam2_refiner_dl", max_regions=3)
    assert res.fallback is True
    assert res.model == "mock"
    assert len(res.segments) == 3


def test_dl_refinement_note_reports_fallback_in_dev():
    # dev엔 SAMRefiner 미설치 → 정밀화 레인 설명에 '폴백'이 드러나야 한다(로그 없이 확인 가능).
    note = get_model("sam2_refiner_dl").refinement_note()
    assert note is not None
    assert "폴백" in note


def test_dl_refinement_note_prefers_last_run_outcome():
    # segment() 실행 후엔 '실제로' 적용된 레인을 반영해야 한다(런타임 폴백까지 표면화).
    from app.services.segmentation.sam2refiner_dl_model import SAM2RefinerDLSegmentation

    m = SAM2RefinerDLSegmentation()
    m._last_refinement = "SAMRefiner 런타임 오류 → 룰베이스 정밀화로 폴백(서버 로그 참조)"
    assert "런타임 오류" in m.refinement_note()
    # 실행 전(상태 없음)이면 설정 기준 예측(dev=미설치)으로 폴백
    m._last_refinement = None
    assert "폴백" in m.refinement_note()


def test_compare_lanes_formats_iou_report():
    import numpy as np

    from app.services.segmentation.sam2refiner_dl_model import _compare_lanes

    infer = np.zeros((10, 10, 3), dtype=np.uint8)
    init = [np.zeros((10, 10), dtype=bool)]
    init[0][2:8, 2:8] = True
    # 딥러닝 결과가 살짝 다른 마스크 → IoU<1, 다른 픽셀>0
    refined = [init[0].copy()]
    refined[0][2:8, 8] = True
    report = _compare_lanes(init, refined, infer)
    assert report is not None
    assert "영역별 IoU(룰베이스 vs 딥러닝):" in report
    assert "평균 IoU:" in report and "다른 픽셀:" in report


def test_dl_comparison_report_none_before_run():
    # 분할 실행 전/폴백 시엔 비교 리포트가 없어야 한다(오해 소지 방지).
    from app.services.segmentation.sam2refiner_dl_model import SAM2RefinerDLSegmentation

    assert SAM2RefinerDLSegmentation().comparison_report() is None
    # mock 등 분기 없는 모델은 기본 None.
    assert get_model("mock").comparison_report() is None


def test_non_dl_models_have_no_refinement_note():
    # 정밀화 레인 분기가 없는 모델(mock)은 기본 None.
    assert get_model("mock").refinement_note() is None
    # 제거된 모델 id는 mock으로 폴백 → 역시 None.
    assert get_model("sam2").refinement_note() is None


def test_run_segmentation_appends_refinement_note(monkeypatch):
    # 가용 모델이 refinement_note를 주면 성공 note 끝에 괄호로 붙는다.
    import app.services.segmentation as seg

    class _FakeModel:
        id = "fake"
        label = "Fake"
        status = "implemented"

        def is_available(self):
            return True

        def segment(self, image, max_regions, params=None):
            return mock_segments(image.width, image.height, 2)

        def refinement_note(self):
            return "테스트 정밀화"

        def comparison_report(self):
            return None

    monkeypatch.setattr(seg, "get_model", lambda _id: _FakeModel())
    res = run_segmentation(Image.new("RGB", (200, 150), "white"), "fake", 2)
    assert res.fallback is False
    assert res.note.endswith("(테스트 정밀화)")


def test_parse_no_command():
    assert parse_segment_command("안녕하세요 검사 시작할게요") is None
    # 번호가 없으면 명령 아님
    assert parse_segment_command("왼쪽으로 옮겨줘") is None
