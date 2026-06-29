# EfficientAD raw 재구성 — 필요 요소·요구사항 명세

> 목적: EfficientAD의 **모델 본체(teacher–student PDN + autoencoder)를 anomalib 의존 없이 순수
> torch(raw code)로 재구현**하기 위해 **무엇이 필요한지**를 빠짐없이 정리한다. 이 문서는 "준비물·자료·
> 구현 스펙·결정 포인트·검증" 체크리스트다. 실제 구현 전 자료 확보와 의사결정을 끝내기 위한 것.
>
> 짝 문서: `docs/EfficientAD.md`(현재 구현 명세·통합 계약), `docs/DLVP-CLIP.md`(zero-shot 엔진).

---

## 0. 목적 · 범위 · 제약 (합의된 의도)

- **핵심 목표**: 모델 본체를 **raw torch로 대체**(anomalib 제거). 이유 = **자유도·확장성**(손실·백본·임계
  캘리브레이션을 직접 제어).
- **주변 골격(엔진 래퍼·후처리·통합)**: *모델 코어에 직접 닿아 필요한 경우에만* 변경. 불필요하면 유지.
- **절대 조건(회귀 금지)**: 변경 과정에서 **프로그램의 기존 모든 기능이 그대로 동작**해야 한다(§G·§H).
- **이 문서의 산출 기준**: 아래 [A]~[K]를 채우고 결정하면 raw 구현을 **착수**할 수 있다.

> **✅ 결정 확정(2026): Teacher = A안 — 공식 사전학습 teacher 가중치 재사용.**
> student/AE만 품목별로 학습한다. teacher는 **가중치만 로드(고정)**, 구조·forward·손실·캘리브레이션은
> 우리 raw torch 코드로 구현. → from-scratch distillation(B안) 관련 자료(WideResNet·ImageNet distillation
> 절차)는 **불필요**. 남은 핵심 준비물은 **B1 teacher 가중치 + A1 논문 + A2 참조구현**.

---

## 1. 재구성 대상 구조 개요 (무엇을 다시 만드는가)

EfficientAD(WACV 2024, Batzner et al.)의 본체는 세 모듈 + 두 이상맵이다 (검색 확인 사실 + 정본 대조 필요):

- **PDN(Patch Description Network)** — **conv 4층**의 경량 특징추출기. 각 출력 뉴런의 **수용영역 33×33**
  (= 33×33 패치를 기술), **출력 384 채널**. conv1·conv2 뒤 **strided average-pooling**. ✔검색확인
- **Teacher** — 깊은 사전학습 분류기(WideResNet 계열)에서 **distillation으로 사전학습된 PDN**. 학습 중 **고정**.
- **Student** — PDN(출력 채널 확장). 정상 이미지에서 teacher를 모사하도록 학습 → **국소(local) 이상맵** =
  student–teacher 특징 불일치.
- **Autoencoder** — teacher 출력을 전역적으로 재구성. student의 일부 채널이 AE 출력을 예측 → **전역(global)
  이상맵** = AE와 student-AE예측의 차이(논리적/전역 결함).
- **EfficientAD-M 변형** — teacher/student의 hidden conv **커널 수 2배** + 2번째 pooling 후·마지막 conv 후
  **1×1 conv 삽입**. ✔검색확인
- **추론**: 국소맵·전역맵을 각각 **검증셋 분위수로 정규화**해 결합 → 최종 anomaly map.
- **지연/처리량**: ~2ms, ~600 img/s (참고). ✔검색확인

> 우리가 `detect()`에서 쓰던 `anomaly_map`/`pred_mask`는 위 "결합 anomaly map"과 "분위수 캘리브레이션
> 결과"에 해당한다. raw 구현에서는 **이 둘을 우리가 직접 산출**해야 한다.

---

## 2. [A] 필요 자료 — 논문 · 참조 구현

| # | 자료 | 무엇을 푸는가 | 우선순위 |
|---|---|---|---|
| A1 | **EfficientAD 원논문**(WACV 2024 / arXiv 2303.14535) + **보충자료** | 아키텍처 표·손실·캘리브레이션·하이퍼파라미터 1차 출처 | **필수** |
| A2 | **참조 구현 소스** — anomalib `EfficientAd`, 그리고/또는 공식·유명 재현 repo(예: `nelson1425/EfficientAD`) | 논문이 모호한 디테일을 코드로 대조(채널·분위수·전처리) | **필수** |
| A3 | **Uninformed Students**(Bergmann et al., CVPR 2020) | teacher–student distillation 개념의 전신(teacher 사전학습 이해) | 있으면 좋음 |
| ~~A4~~ | ~~**WideResNet** 참조(teacher distillation 소스)~~ | ~~teacher를 from-scratch로 만들 경우에만~~ | **A 채택 → 불필요** |

---

## 3. [B] 필요 사전학습 가중치 · 자산

| # | 자산 | 설명 | 비고 |
|---|---|---|---|
| B1 | **사전학습 teacher 가중치(PDN-S / PDN-M)** | teacher는 ImageNet 특징 distillation 산출물. **재학습은 매우 무거움** → 공식/anomalib 배포 가중치 재사용 | **⭐가장 중요(A안 확정 — 남은 단일 필수 자산)** |
| ~~B2~~ | ~~(선택) WideResNet-101 ImageNet 가중치~~ | ~~teacher를 직접 distillation(B안)할 때만~~ | **A 채택 → 불필요** |
| B3 | (선택) **기존 anomalib `model.pt`(품목 1개)** | 새 raw 출력의 **회귀 비교 기준**(이상맵·결함 일치도) | 검증용 권장 |

---

## 4. [C] 필요 데이터셋

| # | 데이터 | 용도 |
|---|---|---|
| C1 | **ImageNette**(ImageNet 소형 서브셋) | **penalty loss**(student가 OOD에서 teacher를 모사하지 않도록) |
| C2 | **품목별 정상 이미지**(train/good) | enrollment 학습(품목당 1모델, OCOM) |
| C3 | **품목별 정상 검증 이미지**(validation/good) | **분위수 캘리브레이션**(맵 정규화 q값 계산) |
| C4 | (선택) **품목별 결함 이미지** | 임계/성능 평가 |
| C5 | (선택) **MVTec AD / VisA** | 구현 정합성 벤치마크(논문 수치 재현 확인) |

---

## 5. [D] 구현할 모델 스펙 (논문/참조로 채울 표)

아래 값은 **정본 확인 필요**(✔는 검색 확인). raw 구현 전 A1/A2로 정확히 채운다.

**PDN-S / PDN-M (conv 4층)**

| 항목 | PDN-S | PDN-M | 출처 |
|---|---|---|---|
| conv 층 수 | 4 ✔ | 4(+1×1 conv) ✔ | 논문 |
| 출력 채널 | 384 ✔ | 384 ✔ | 논문 |
| 수용영역 | 33×33 ✔ | 33×33 ✔ | 논문 |
| pooling | conv1·conv2 뒤 strided avg-pool ✔ | 동일 + 2nd pool·last conv 뒤 1×1 conv ✔ | 논문 |
| 각 층 커널/채널/stride/padding | (정본 확인) | (정본 확인, hidden 커널 2배) | A1/A2 |

**Student / Autoencoder**

| 항목 | 값 | 출처 |
|---|---|---|
| student 출력 채널(teacher 384 대비 확장: ST용 + AE예측용) | (정본 확인, 통상 2×384=768) | A1/A2 |
| autoencoder 구조(encoder/decoder 채널·해상도) | (정본 확인) | A1/A2 |
| teacher 채널별 정규화(mean/std) 계산 시점·대상 | 학습 시작 시 train 정상셋에서 채널 mean/std 산출 | A1/A2 |

---

## 6. [E] 구현할 알고리즘 스펙 (손실 · 캘리브레이션 · 추론)

| # | 요소 | 내용 | 확인 |
|---|---|---|---|
| E1 | **Student–Teacher hard loss** | L2 거리 중 **상위 분위수(hard) 픽셀만 backprop**(student가 이상까지 모사하는 것 방지) | 분위수 p_hard 값 **정본 확인** |
| E2 | **Penalty loss** | ImageNette 이미지에서 student–teacher 모사를 **억제**하는 항 | 가중·샘플링 **정본 확인** |
| E3 | **Autoencoder loss** | AE 출력 ↔ teacher 출력 L2 | 정본 확인 |
| E4 | **Student–AE loss** | student의 AE예측 채널 ↔ AE 출력 L2 | 정본 확인 |
| E5 | **맵 정규화(캘리브레이션)** | 검증 정상셋에서 국소/전역맵의 **분위수(q_a, q_b 등)** 산출 → [0,1] 정규화 | q값·분위수 **정본 확인** |
| E6 | **맵 결합** | 정규화된 local + global 결합(통상 평균) → 최종 anomaly map | 가중 **정본 확인** |
| E7 | **pred_mask 산출** | 캘리브레이션 임계로 boolean 마스크 생성(우리가 직접) | 설계 자유(자유도↑ 지점) |

> E5~E7이 **anomalib가 내부에서 해주던 `pred_mask`/정규화를 대체**하는 핵심. 여기서 **임계·분위수를
> 파라미터로 노출**하면 곧바로 자유도·확장성이 생긴다(§G 파라미터 추가).

---

## 7. [F] 학습(enrollment) 절차 재구성

현재 `scripts/train_efficientad.py`는 anomalib `Engine.fit`/`export`에 의존 → **raw torch 학습 루프로 대체**.

- 입력: 품목 정상 폴더(C2) + 검증 정상(C3) + ImageNette(C1).
- 절차: teacher(고정, B1) 로드 → student/AE 초기화 → 반복 학습(E1~E4) → **검증셋 분위수 캘리브레이션(E5)** →
  **우리 포맷 가중치(state_dict + 캘리브레이션 상수)** 저장.
- 산출물: 기존 `EFFICIENTAD_MODEL_PATH`와 **호환되는 경로 규약 유지**(파일 포맷은 우리 것으로 바꿔도, 가용성
  게이트가 같은 env/경로를 보게).
- 하이퍼파라미터(정본 확인): iteration 수(통상 ~70k), optimizer(Adam), lr(1e-4)·스케줄(후반 ×0.1),
  weight decay(1e-5), 입력(256²), batch(1). — **A1로 확정**.

---

## 8. [G] 보존할 통합 계약 + 변경/유지 매트릭스

모델만 바꾸고 **배선은 필요한 곳만** 바꾼다. (`docs/EfficientAD.md` §4·§7과 연동)

| 구성요소 | 방침 | 비고 |
|---|---|---|
| `DetectionModel` 인터페이스 | **유지** | id/ is_available/ detect/ parameters/ info |
| `detect()` 시그니처 | **유지** | (image, roi, params) → DetectResponse |
| `DetectResponse` 스키마 | **유지**(필드 추가만) | 프런트 호환 |
| `DetectDiagnostics` 스키마 | **유지/확장** | `mask_source`에 새 값(예: `quantile`) 추가 가능 |
| 재사용 헬퍼 `_roi_mask`·`measure_mask`·`encode_heatmap`·연결요소 | **유지** | 후처리 그대로 |
| 파이프라인 후반(ROI 교집합→측정→히트맵→진단) | **유지** | §5의 7~8단계 |
| 가용성 게이트 | **변경** | "anomalib 미설치" → "torch + 우리 가중치/캘리브레이션 유무" |
| `_get_inferencer`/`_predict`/`_extract_*` | **대체** | anomalib 추론 → 우리 forward + 맵 추출 |
| 임계/캘리브레이션 | **신설(우리 구현)** | E5~E7 |
| 학습 스크립트 | **대체** | §F raw 루프 |
| 파라미터(`parameters()`) | **확장** | model_size·image_size·quantile·map_weight 등 추가 → ⚙ 패널 자동 노출 |

> ⚠ **DLVP-CLIP 공유 헬퍼 주의**: `dlvp_clip_model.py`가 `EfficientAdDetection._measure_components`·
> `_normalize_for_display`·`_connected_components`를 **import해서 재사용**한다. 모델 코어를 들어내며 이들을
> 옮기거나 시그니처를 바꾸면 **DLVP-CLIP도 깨진다** → 보존하거나 **공용 모듈(`detection/common.py`)로
> 안전 이전 후 양쪽 import 갱신**. (회귀 금지 핵심)

---

## 9. [H] 회귀 금지 체크리스트 (모두 동작 유지)

- [ ] 분할(SAM2 / SAM2Refiner 룰·딥러닝 / mock) 정상.
- [ ] ROI 워크플로우 + **ALL(전체 이미지 Rect)** 정상.
- [ ] EfficientAD(새 raw) 검출 → 히트맵·측정표·진단 정상.
- [ ] **DLVP-CLIP** 검출 정상(공유 헬퍼 보존 확인).
- [ ] mock 폴백(미설치/실패 시) 정상 + 사유 표시.
- [ ] ⚙ 파라미터 패널(라이브/재로딩)·`/api/settings` 재적재 정상.
- [ ] 측정값(width/area/…)·히트맵 PNG·검출 진단 수치 정상.
- [ ] 백엔드 `pytest` 전부 통과(시그니처 변경 시 테스트 동반 수정).
- [ ] 프런트 `tsc --noEmit` 통과(스키마 필드 추가만, 제거 금지).

---

## 10. [I] 결정 포인트 (착수 전 확정)

1. **Teacher 전략** — **✅ A) 공식 사전학습 teacher 재사용 — 확정.** (B안=from-scratch distillation은 폐기)
   → 필요 자산은 **B1 teacher 가중치**뿐. student/AE만 품목별 학습.
2. **모델 크기** — PDN-S vs PDN-M 기본값.
3. **가중치 포맷** — 우리 `state_dict + 캘리브레이션 상수` 단일 `.pt`(권장) / 기존 anomalib 포맷 병행 지원 여부.
4. **캘리브레이션 노출 범위** — 분위수·임계·맵 가중을 파라미터로 어디까지 열지(자유도 vs 단순성).
5. **결함 type** — 지금 placeholder("anomaly") 유지 / 이번에 분류 훅(§9.4) 자리만 마련.

---

## 11. [J] 검증 계획

1. **단위**: PDN/AE forward 출력 shape·채널 = 스펙 일치(§D).
2. **정합성**: 동일 품목·이미지에서 **기존 anomalib `model.pt`(B3) 대비** 이상맵·결함 위치/개수 비교(IoU·오차).
3. **벤치(선택)**: MVTec AD 일부 카테고리로 논문 수치 근접 확인.
4. **회귀**: §H 체크리스트 + `pytest`/`tsc`.
5. **UI 종단**: 검출 드롭다운 EfficientAD → 확정&검사 → 히트맵·측정·진단(`판정원천` 표기) 확인.

---

## 12. [K] 제공물 체크리스트 (형 제공 vs 내가 확보)

**형이 주시면 좋은 것(우선순위순)**
- [ ] **A1 논문 PDF/링크**(+ 가능하면 보충자료) — 정본 수치 확정.
- [ ] **B1 사전학습 teacher 가중치**(PDN-S/M) — A안 핵심.
- [ ] **A2 참조 구현 위치**(anomalib 버전 또는 repo 링크).
- [ ] **C1 ImageNette** 경로/링크.
- [ ] (검증) **B3 기존 `model.pt`** 1개.
- [ ] (있다면) **EfficientAD 분석 PDF**(DLVP-CLIP 때처럼) — 있으면 1차 기준으로 사용.
- [x] **§10 결정 1. Teacher 전략 = A(확정)**. 나머지 결정(모델 크기·가중치 포맷·캘리브레이션 노출·결함 type)은 자료 수령 후 함께 확정.

**내가 확보/처리**
- [ ] 코드 베이스의 통합 계약·재사용 헬퍼·테스트(이미 파악, `docs/EfficientAD.md`).
- [ ] 자료 수령 후 §D/§E 표의 "정본 확인" 칸 채우기.
- [ ] raw 모델·학습·추론·캘리브레이션 구현 + 회귀 검증(§H/§J).

---

## 13. 미해결/확인 필요 (정본 수치 — A1/A2로 확정)

- PDN-S/M 각 층 커널·채널·stride·padding(§D).
- student 확장 채널 수, AE 채널·해상도(§D).
- hard loss 분위수 p_hard(E1), penalty 가중·샘플링(E2).
- 맵 정규화 분위수 q값·결합 가중(E5/E6).
- 학습 iteration·lr 스케줄·augmentation(§F).
- ~~teacher distillation 소스/절차~~ — A 채택으로 해당 없음(teacher는 B1 가중치 로드).

---

## 출처

- EfficientAD (WACV 2024): [openaccess 논문 페이지](https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html) · [PDF](https://openaccess.thecvf.com/content/WACV2024/papers/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.pdf)
- 참고 리뷰(코드 설명): [Medium — EfficientAD review with code](https://medium.com/@yangbosung82/efficientad-the-research-paper-review-with-code-explanation-07a690477410) · [techbless 논문 리뷰(KR)](https://techbless.github.io/2024/06/22/efficient-ad/)
- 구현 참고(요청 시 확인): anomalib `EfficientAd`, `nelson1425/EfficientAD`

*근거: 소스코드 분석(`docs/EfficientAD.md`) + EfficientAD 논문 공개정보. 정밀 수치는 A1/A2 수령 후 확정.*
