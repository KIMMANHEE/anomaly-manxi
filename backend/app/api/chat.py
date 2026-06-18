"""대화 API.

Phase 1은 규칙 기반 mock 대화로 워크플로우(영역 질문 → 대략 영역 → ROI 제안 →
확인 → 검출 안내)를 진행한다. Phase 2/3에서 LLM/도구 호출로 교체한다.
"""
from __future__ import annotations

from fastapi import APIRouter

from app.schemas import ChatRequest, ChatResponse, Roi, RoiShape
from app.services.roi_refine import adjust_roi, has_adjust_intent, refine_roi
from app.services.segmentation import parse_segment_command

router = APIRouter()

_OP_REPLY = {
    "adjust": "{id}번 영역의 경계를 조정했습니다. ROI 뷰어에서 확인하세요.",
    "rename": "{id}번 영역의 이름을 '{name}'(으)로 변경했습니다.",
    "reclassify": "{id}번 영역을 {kind}(으)로 설정했습니다.",
}


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    stage = req.stage

    # 세그먼트 조작 명령("N번 …")이면 단계와 무관하게 우선 처리
    op = parse_segment_command(req.message)
    if op is not None:
        if op.op == "rename":
            reply = _OP_REPLY["rename"].format(id=op.target_id, name=op.name)
        elif op.op == "reclassify":
            kind = "ROI" if op.is_roi else "Background(not ROI)"
            reply = _OP_REPLY["reclassify"].format(id=op.target_id, kind=kind)
        else:
            reply = _OP_REPLY["adjust"].format(id=op.target_id)
        return ChatResponse(reply=reply, next_stage=stage, segment_op=op)

    if stage == "await_region":
        iw = req.image_width or 1024
        ih = req.image_height or 1024
        has_roi = req.rough_roi and (req.rough_roi.width > 0 or req.rough_roi.points)

        # 이미 ROI가 있고 메시지가 '조정' 의도면 프롬프트로 ROI를 옮기/키우/줄인다
        if has_roi and has_adjust_intent(req.message):
            adjusted = adjust_roi(req.rough_roi, req.message, iw, ih)
            return ChatResponse(
                reply=(
                    "요청하신 대로 ROI를 조정했습니다. ROI 뷰어에서 확인하시고, "
                    "더 조정하려면 말씀해 주세요. 맞으면 '확정 & 검사'를 눌러 주세요."
                ),
                next_stage="await_region",
                proposed_roi=adjusted,
            )

        # 사용자가 대략 영역을 그려두었으면 ROI 제안으로, 아니면 안내
        if has_roi:
            refined = refine_roi(req.rough_roi, iw, ih)
            return ChatResponse(
                reply=(
                    "지정하신 대략 영역을 딥러닝·룰베이스로 보정해 ROI를 제안했습니다. "
                    "우측 상단 ROI 뷰어에서 확인/편집하시고, 맞으면 '확정'을 눌러 주세요."
                ),
                next_stage="await_confirm",
                proposed_roi=refined,
            )
        return ChatResponse(
            reply=(
                "검사할 영역을 알려 주세요. 예) '좌측 상단 커넥터 부위', "
                "'중앙 원형 부품'. 또는 ROI 뷰어에 대략적인 박스를 직접 그려 주세요."
            ),
            next_stage="await_region",
        )

    if stage == "await_confirm":
        text = req.message.strip().lower()
        positive = any(k in text for k in ["맞", "확정", "네", "yes", "ok", "좋"])
        if positive:
            return ChatResponse(
                reply="ROI를 확정했습니다. 해당 영역에 대해 결함 검사를 실행합니다…",
                next_stage="detected",
            )
        return ChatResponse(
            reply="알겠습니다. ROI 뷰어에서 영역을 조정하신 뒤 다시 확정해 주세요.",
            next_stage="await_confirm",
        )

    if stage == "detected":
        return ChatResponse(
            reply="검사가 완료되었습니다. 우측 하단에서 히트맵과 결함 측정값을 확인하세요.",
            next_stage="detected",
        )

    # roi_proposed 등 기타
    return ChatResponse(
        reply="ROI 뷰어에서 영역을 확인하고 확정해 주세요.",
        next_stage="await_confirm",
    )
