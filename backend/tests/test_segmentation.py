from app.services.segmentation import auto_segment, parse_segment_command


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
    op = parse_segment_command("SAM2Refiner로 분할해줘")
    assert op is not None
    assert op.op == "set_model"
    assert op.model == "sam2_refiner"

    op2 = parse_segment_command("EdgeSAM 모델 사용")
    assert op2 is not None and op2.op == "set_model" and op2.model == "edge_sam"


def test_parse_no_command():
    assert parse_segment_command("안녕하세요 검사 시작할게요") is None
    # 번호가 없으면 명령 아님
    assert parse_segment_command("왼쪽으로 옮겨줘") is None
