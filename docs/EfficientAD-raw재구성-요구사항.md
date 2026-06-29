# EfficientAD raw 재구성 — 필요 요소·요구사항 명세

> 목적: EfficientAD의 **모델 본체(teacher–student PDN + autoencoder)를 anomalib 의존 없이 순수
> torch(raw code)로 재구현**하기 위해 **무엇이 필요한지**를 빠짐없이 정리한다. 이 문서는 "준비물·자료·
> 구현 스펙·결정 포인트·검증" 체크리스트다. 실제 구현 전 자료 확보와 의사결정을 끝내기 위한 것.
>
> 짝 문서: `docs/EfficientAD.md`(현재 구현 명세·통합 계약), `docs/DLVP-CLIP.md`(zero-shot 엔진).

---

## 변경 이력 (이번 개정 · 2026)

이번 개정에서 다음이 확정/추가/조정되었다. (검토 협의 결과 반영)

- **정본 값 확정**: 논문 본문 + 참조 구현으로 확인된 값으로 §D/§E/§F/§13의 "정본 확인" 칸 상당수를 닫음.
  - 맵 정규화 분위수는 **맵마다 2개씩 총 4개**(qᴬᵀ_a/qˢᵀ_b/qᴬᴱ_a/qᴬᴱ_b), 기본 **a=0.9, b=0.995**.
    정규화는 min-max가 아니라 **q_a→0, q_b→0.1 선형변환** 후 두 맵 **평균**.
  - hard loss **p_hard = 0.999**.
  - PDN-S/M 구조·channel, student 출력 **2×384=768**, 학습 하이퍼파라미터, teacher 채널 mean/std 산출 시점.
- **신규 구현 함정 추가**(이번에 명시): `torch.quantile` 원소 수 한계, 최종 맵 입력 해상도 업샘플,
  forward 내부 정규화 1회(이중정규화 금지), `pad_maps`/padding 결정, 이미지 단위 점수(맵 max).
- **검증 강화**(§J): **teacher 출력 비트 일치 단위테스트** 추가, B3 정확 일치 불가 caveat 명시.
- **단계(Phase) 전략 확정**(§0): 데이터 레짐 = **"충분(full-shot)"** 가정으로 **Phase 1 착수**.
  "중간"·"few-shot" 대응은 **의도적 보류(Phase 2)**, §F·§E5에 확장 seam만 남김.
- **우선순위 재조정**: A3(Uninformed Students) → 구현 불필요(배경 독서),
  **⑥ 기존 `model.pt` → 선택적 smoke test로 격하**(정답 아님 + 정확 비교 불가).
- **확보 주체 재정리**(§K): ①③④는 공개 자산이라 **Claude Code가 직접 fetch 가능**(git clone / 자동 다운로드),
  실제 제공 필수는 **⑤(품목 정상 이미지)**뿐. ②는 공개 링크로 해결.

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

> **✅ 결정 확정(2026): 데이터 레짐 = "충분(full-shot)" — Phase 1.**
> 이번 raw 작업은 **품목당 정상 이미지가 수십~수백 장 있고 검증용(validation/good)을 따로 떼어낼 수 있는**
> data-rich 레짐을 가정한다. 이는 EfficientAD가 원래 튜닝·검증된 구간(MVTec 등)이라 §F의 70k iteration
> 레시피·분위수 캘리브레이션이 논문 의도대로 작동한다.
>
> **"중간"(수십~100장)·"few-shot"(~8장)은 의도적 보류(Phase 2).** 근거: 이 둘은 **모델 코어가 아니라
> §F(학습 루프)·§G(라우팅)에만 얹히는 델타**다. 아키텍처(§D)·손실/맵 결합/분위수 정규화(§E)·추론
> 메커니즘은 데이터 양과 무관하게 동일하므로, "충분" 버전이 곧 토대 자체이고 나중에 모듈을 더 다는 일이라
> 재작업이 생기지 않는다. 단, deferral 비용을 0에 가깝게 두려면 §F의 **iteration 수·lr 스케줄·augmentation을
> 하드코딩하지 말고 주입 가능(파라미터)하게** 두고, §E5의 **분위수 계산 대상 이미지를 명시적 입력**으로 둔다.
> (few-shot은 EfficientAD 내부에서 §F를 재설계해 푸는 길과, 시스템 레벨에서 "정상 N장 미만이면 다른 엔진으로
> 라우팅"하는 길이 있는데, 후자는 **오케스트레이션 레이어 결정**이라 이 raw 작업 범위 밖이다. §13 참조.)
>
> **Phase 1 완료 정의**: §H 회귀 체크리스트 전부 통과 + §J 검증(특히 **teacher 출력 비트 일치**) 통과.

---

## 1. 재구성 대상 구조 개요 (무엇을 다시 만드는가)

EfficientAD(WACV 2024, Batzner et al.)의 본체는 세 모듈 + 두 이상맵이다 (✔ = 검색/논문 확인):

- **PDN(Patch Description Network)** — **conv 4층**의 경량 특징추출기. 각 출력 뉴런의 **수용영역 33×33**
  (= 33×33 패치를 기술), **출력 384 채널**. conv1·conv2 뒤 **strided average-pooling**. ✔
- **Teacher** — 깊은 사전학습 분류기(WideResNet 계열)에서 **distillation으로 사전학습된 PDN**. 학습 중 **고정**.
- **Student** — PDN(출력 채널 확장: **2×384=768**, 앞 384 = ST 매칭 / 뒤 384 = AE 예측). 정상 이미지에서
  teacher를 모사하도록 학습 → **국소(local) 이상맵** = student–teacher 특징 불일치. ✔
- **Autoencoder** — teacher 출력을 전역적으로 재구성. student의 **뒤쪽 384채널**이 AE 출력을 예측 →
  **전역(global) 이상맵** = AE와 student-AE예측의 차이(논리적/전역 결함). ✔
- **EfficientAD-M 변형** — teacher/student의 hidden conv **커널 수(채널) 증가** + 2번째 pooling 후·마지막 conv
  후 **1×1 conv 삽입**. ✔
- **추론**: 국소맵·전역맵을 각각 **검증셋 분위수로 정규화(q_a→0, q_b→0.1)**해 **평균 결합** → 최종 anomaly
  map → **입력 해상도로 bilinear 업샘플**. ✔
- **지연/처리량**: ~2ms, ~600 img/s (참고). ✔

> 우리가 `detect()`에서 쓰던 `anomaly_map`/`pred_mask`는 위 "결합 anomaly map(업샘플 후)"과 "분위수
> 캘리브레이션 결과"에 해당한다. raw 구현에서는 **이 둘을 우리가 직접 산출**해야 한다.
> 이미지 단위 판정 점수가 필요하면 = **결합 맵의 max**.

---

## 2. [A] 필요 자료 — 논문 · 참조 구현

| # | 자료 | 무엇을 푸는가 | 우선순위 |
|---|---|---|---|
| A1 | **EfficientAD 원논문**(WACV 2024 / arXiv 2303.14535) + **보충자료** | 아키텍처 표·손실·캘리브레이션·하이퍼파라미터 1차 출처 | **필수** |
| A2 | **참조 구현 소스** — anomalib `EfficientAd`, 그리고/또는 공식·유명 재현 repo(예: `nelson1425/EfficientAD`) | 논문이 모호한 디테일을 코드로 대조(채널·분위수·전처리·AE 디코더 크기) | **필수** |
| A3 | **Uninformed Students**(Bergmann et al., CVPR 2020) | teacher–student distillation 개념의 전신 | ~~있으면 좋음~~ → **구현엔 불필요**(A안에서 distillation을 직접 안 하므로 코드 한 줄도 안 바뀜. 관심 시 배경 독서) |
| ~~A4~~ | ~~**WideResNet** 참조(teacher distillation 소스)~~ | ~~teacher를 from-scratch로 만들 경우에만~~ | **A 채택 → 불필요** |

> ⓘ A2 참고: `nelson1425/EfficientAD`는 논문 수치를 거의 그대로 재현(EfficientAD-M MVTec AD 99.1 = 공식,
> EfficientAD-S 98.8 → 99.0 등)하므로 정규화 상수·전처리 디테일 대조에 신뢰 가능. **단, PDN/AE 정의·AE 디코더의
> 업샘플 목표 크기는 retype 말고 `common.py`에서 그대로 복사**(오타 시 shape는 맞아도 성능만 미세 손상).

---

## 3. [B] 필요 사전학습 가중치 · 자산

| # | 자산 | 설명 | 비고 |
|---|---|---|---|
| B1 | **사전학습 teacher 가중치(PDN-S / PDN-M)** | teacher는 ImageNet 특징 distillation 산출물. **재학습은 매우 무거움** → 공식/anomalib 배포 가중치 재사용 | **⭐가장 중요(A안 확정 — 남은 단일 필수 자산)**. `nelson1425/EfficientAD` clone 시 `models/teacher_small.pth`·`teacher_medium.pth` 포함, 또는 anomalib이 학습 시작 시 자동 다운로드 |
| ~~B2~~ | ~~(선택) WideResNet-101 ImageNet 가중치~~ | ~~teacher를 직접 distillation(B안)할 때만~~ | **A 채택 → 불필요** |
| B3 | (선택) **기존 anomalib `model.pt`(품목 1개)** | ~~새 raw 출력의 회귀 비교 기준~~ → **선택적 smoke test 보조 참고**로 격하 | **§J 참조. 이걸 위해 일부러 학습시킬 필요 없음.** 결함 정답 라벨이 있으면 **완전 제거 가능** |

> ⚠ **B3 격하 사유**: ① `model.pt`는 **정답이 아니라 "예전 모델의 출력"**일 뿐 → 새 모델과 달라도 어느 쪽이
> 맞는지 알 수 없음. ② student/AE를 **새로 학습**하므로(random init·데이터 순서 차이) 아키텍처·손실이 같아도
> 가중치·이상맵 숫자가 정확히는 안 맞음 → 정밀 비교 불가, "대략 비슷한 위치냐" 수준만 가능.
> 따라서 §H 회귀(기능 생존 확인)에는 **전혀 불필요**하고, 닿는 곳은 §J의 느슨한 정합성 체크 하나뿐.

---

## 4. [C] 필요 데이터셋

| # | 데이터 | 용도 |
|---|---|---|
| C1 | **ImageNette**(ImageNet 소형 서브셋, fast.ai 공개) | **penalty loss**(student가 OOD에서 teacher를 모사하지 않도록). anomalib 사용 시 자동 다운로드 |
| C2 | **품목별 정상 이미지**(train/good) | enrollment 학습(품목당 1모델, OCOM). **Phase 1 = data-rich 전제(수십~수백 장)** |
| C3 | **품목별 정상 검증 이미지**(validation/good) | **분위수 캘리브레이션**(맵 정규화 q값 계산). **train과 깨끗이 분리**(Phase 1 전제). ⚠ Phase 2(few-shot)에서는 분리 불가 → 보류 |
| C4 | (선택) **품목별 결함 이미지 + 정답 라벨(마스크/위치)** | 임계/성능 평가. **라벨이 있으면 §J 검증의 핵심 신호이자 B3를 대체**(아래 §11) |
| C5 | (선택) **MVTec AD / VisA** | 구현 정합성 벤치마크(논문 수치 재현 확인). 단 **사내 도메인을 대변하지 못함**에 유의(sanity 용도) |

---

## 5. [D] 구현할 모델 스펙 (✔ 확정 — 정밀 kernel/pad는 `common.py` 대조)

> 아래 **고수준 스펙(층 수·채널·pool/1×1 위치·출력 384·student 768·RF 33×33)은 논문/참조로 확정**.
> **각 conv의 정확한 kernel/stride/padding과 AE 디코더의 업샘플 목표 크기는 참조 `common.py`에서 그대로 복사**한다
> (직접 타이핑 금지 — 오타 위험). 아래는 그 복사가 맞는지 대조하는 기준표다.

**PDN-S / PDN-M (conv 층)**

| 항목 | PDN-S | PDN-M | 출처 |
|---|---|---|---|
| conv 구성 | 4 conv ✔ | 채널 증가 + 1×1 conv 추가(실제 6~7 conv) ✔ | 논문/코드 |
| 출력 채널 | 384 ✔ | 384 ✔ | 논문 |
| 수용영역 | 33×33 ✔ | 33×33 ✔ | 논문 |
| pooling | conv1·conv2 뒤 strided avg-pool ✔ | 동일 + 2nd pool 후·마지막 conv 후 1×1 conv ✔ | 논문 |
| 채널 흐름(참조) | 3→128→(pool)→256→(pool)→256→384 | 3→256→(pool)→512→(pool)→512(1×1)→512→384→384(1×1) | `common.py` 대조 |
| 각 층 kernel/stride/padding | **`common.py` 그대로 복사** | **`common.py` 그대로 복사** | A2 |

> 참조(PDN-S, `common.py` 기준 — 최종 확인용): Conv(3→128,k4)→ReLU→AvgPool(k2,s2)→Conv(128→256,k4)→ReLU
> →AvgPool(k2,s2)→Conv(256→256,k3)→ReLU→Conv(256→384,k4). padding 사용 여부는 §10 결정에 따름(pad_maps).

**Student / Autoencoder**

| 항목 | 값 | 출처 |
|---|---|---|
| student 출력 채널 | **768 = 2×384** ✔ (앞 384 = ST 매칭, 뒤 384 = AE 예측) | 논문/코드 |
| autoencoder 구조 | stride-2 conv 인코더 → bottleneck → **bilinear-upsample 디코더**(중간 Dropout) → 64×64·384채널. **디코더 업샘플 목표 크기는 `common.py` 그대로 복사** | A2 |
| teacher 채널별 정규화(mean/std) 계산 시점·대상 | **학습 시작 전(첫 epoch 전) train 정상셋에서 채널별 mean/std 산출 → 고정**. ST 손실/맵 계산에 이 정규화 적용 | ✔ 논문/코드 |

---

## 6. [E] 구현할 알고리즘 스펙 (손실 · 캘리브레이션 · 추론) — ✔ 정본 확정

| # | 요소 | 내용 | 확인 |
|---|---|---|---|
| E1 | **Student–Teacher hard loss** | L2 거리(제곱)에서 **p_hard 분위수 dhard 이상인 픽셀만 평균/backprop**(student가 이상까지 모사 방지). `d_hard = quantile(distance, p_hard); loss = mean(distance[distance >= d_hard])` | **p_hard = 0.999** ✔ |
| E2 | **Penalty loss** | ImageNette 이미지를 student에 통과 → **앞 384채널(ST 채널)** 제곱 평균. `loss_penalty = mean(student(img_penalty)[:, :384]**2)`. **별도 가중치 없음(=1, 단순 합산)**, **penalty 이미지 batch=1 샘플링** | ✔ (anomalib: imagenet loader batch 1) |
| E3 | **Autoencoder loss** | AE 출력 ↔ (정규화된) teacher 출력 L2 | ✔ |
| E4 | **Student–AE loss** | student의 **뒤 384채널**(AE 예측) ↔ AE 출력 L2 | ✔ |
| E5 | **맵 정규화(캘리브레이션)** | 검증 정상셋(C3)에서 **국소/전역 맵 각각** 픽셀 점수 모아 **2개 분위수**씩 계산 → 총 **4개**: qˢᵀ_a, qˢᵀ_b, qᴬᴱ_a, qᴬᴱ_b. **선형변환으로 q_a→0, q_b→0.1 매핑**(min-max 아님). 기본 **a=0.9, b=0.995** | ✔ q값/방식 확정 |
| E6 | **맵 결합 + 업샘플** | 정규화된 local + global을 **평균**(0.5/0.5) → **결합 맵을 입력 해상도(256²)로 bilinear 업샘플** | ✔ (업샘플 누락 금지) |
| E7 | **pred_mask 산출** | 캘리브레이션 임계로 boolean 마스크 생성(우리가 직접). 임계·분위수·맵 가중을 파라미터로 노출 | 설계 자유(자유도↑ 지점) |

> **E5~E7이 anomalib 내부 `pred_mask`/정규화를 대체하는 핵심.** 여기서 임계·분위수를 파라미터로 노출하면
> 곧바로 자유도·확장성(§G 파라미터 추가).

> ⚠ **구현 함정 (이번에 명시)**
> - **`torch.quantile` 원소 수 한계**: E5에서 검증셋 전 픽셀(64×64 × 수백~천 장)을 한 번에 넣으면 PyTorch가
>   *"quantile() input tensor is too large"* 에러를 낸다. → **픽셀 서브샘플링 또는 청크 처리** 로직을 E5에
>   미리 넣을 것. (안 넣으면 학습 다 끝나고 캘리브레이션에서 죽음.)
> - **이중정규화 금지**: EfficientAD는 **ImageNet 정규화(mean/std)를 forward 내부에서 1회** 적용한다.
>   data transform 쪽에서 **또** 정규화하면 안 됨(흔한 버그). §F 전처리에 "정규화는 forward 내부 1회만" 못박기.
> - **최종 맵 업샘플(E6 재강조)**: 결합 맵은 64×64 → 측정·히트맵·pred_mask가 원본 좌표계여야 하므로
>   **입력 해상도로 resize 필수**.

---

## 7. [F] 학습(enrollment) 절차 재구성

현재 `scripts/train_efficientad.py`는 anomalib `Engine.fit`/`export`에 의존 → **raw torch 학습 루프로 대체**.

- 입력: 품목 정상 폴더(C2) + 검증 정상(C3) + ImageNette(C1).
- 절차: teacher(고정, B1) 로드 → **train 정상셋에서 teacher 채널 mean/std 산출(첫 epoch 전, §D)** →
  student/AE 초기화 → 반복 학습(E1~E4) → **검증셋 분위수 캘리브레이션(E5, 4개 q값)** →
  **우리 포맷 가중치(state_dict + 캘리브레이션 상수[4 q값, 채널 mean/std])** 저장.
- 산출물: 기존 `EFFICIENTAD_MODEL_PATH`와 **호환되는 경로 규약 유지**(파일 포맷은 우리 것으로 바꿔도, 가용성
  게이트가 같은 env/경로를 보게).
- **하이퍼파라미터(✔ 확정)**: iteration ~**70k**, optimizer **Adam**, lr **1e-4**(후반 ~95% 지점에서 **×0.1**),
  weight decay **1e-5**, 입력 **256²**, **batch_size = 1**(강제 전제 — anomalib도 1을 체크). augmentation 정책은
  참조 코드 기준으로 확정(특히 AE 입력 경로).
- **⚙ Phase 2 확장 seam (지금 하드코딩 금지)**: **iteration 수 · lr 스케줄 · augmentation 설정 · 조기종료**를
  루프에 리터럴로 박지 말고 **주입 가능(파라미터)**하게 둔다(§G `parameters()` 확장과 결 맞춤). E5의 **분위수
  계산 대상 이미지를 명시적 입력**으로 둔다 → Phase 2에서 "별도 val 분할 → augmentation 복제본"으로 데이터
  출처만 교체, 분위수 로직 불변.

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
| 파라미터(`parameters()`) | **확장** | model_size·image_size·quantile(a,b)·map_weight·iteration·lr·early-stop 등 추가 → ⚙ 패널 자동 노출 |

> ⚠ **DLVP-CLIP 공유 헬퍼 주의**: `dlvp_clip_model.py`가 `EfficientAdDetection._measure_components`·
> `_normalize_for_display`·`_connected_components`를 **import해서 재사용**한다. 모델 코어를 들어내며 이들을
> 옮기거나 시그니처를 바꾸면 **DLVP-CLIP도 깨진다** → 보존하거나 **공용 모듈(`detection/common.py`)로
> 안전 이전 후 양쪽 import 갱신**. (회귀 금지 핵심)

> ⓘ **Phase 2(few-shot) 라우팅은 이 작업 범위 밖**: "정상 N장 미만이면 EfficientAD 비활성/다른 엔진 권유"는
> **오케스트레이션 레이어 결정**이다. 이 raw 작업에서는 가용성 게이트의 *형태*만 위처럼 바꾸고, 구체 임계 N·
> 라우팅 정책은 Phase 2에서 별도 확정. (EfficientAD는 data-rich 엔진으로 자리매김 권장 — few-shot은 Dinomaly2,
> cold-start는 DLVP-CLIP 분업.)

---

## 9. [H] 회귀 금지 체크리스트 (모두 동작 유지) — `model.pt` 불필요

> 이 절은 **"기능이 살아있나"**를 보는 것이지 "점수가 똑같나"가 아니다. → **B3/`model.pt` 전혀 필요 없음.**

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

1. **Teacher 전략** — **✅ A) 공식 사전학습 teacher 재사용 — 확정.** (B안=from-scratch distillation 폐기)
   → 필요 자산은 **B1 teacher 가중치**뿐. student/AE만 품목별 학습.
2. **데이터 레짐** — **✅ "충분(full-shot)" — 확정(Phase 1).** "중간"·"few-shot"은 Phase 2 보류(§0).
3. **모델 크기** — PDN-S vs PDN-M 기본값. *(미확정 — 자료 수령 후)*
4. **가중치 포맷** — 우리 `state_dict + 캘리브레이션 상수(4 q값·채널 mean/std)` 단일 `.pt`(권장) / 기존
   anomalib 포맷 병행 지원 여부. *(미확정)*
5. **캘리브레이션 노출 범위** — 분위수(a,b)·임계·맵 가중을 파라미터로 어디까지 열지(자유도 vs 단순성). *(미확정)*
6. **`pad_maps` / conv padding** — *(신규)* padding 사용 여부가 **출력 맵 크기와 ST·AE 맵 정렬**에 영향.
   anomalib 기본은 `padding=False` + `pad_maps=True`(출력 맵을 padding=True 케이스 크기에 맞춰 패딩). → 어느
   조합으로 갈지 확정. *(미확정 — 참조 구현 따라가는 것 권장)*
7. **결함 type** — 지금 placeholder("anomaly") 유지 / 이번에 분류 훅(§9.4) 자리만 마련. *(미확정)*

---

## 11. [J] 검증 계획

> 검증의 **진짜 기둥**: (1) teacher 비트 일치, (2) 결함 정답 라벨이 있으면 직접 평가, (3) 선택적 MVTec sanity.

1. **단위 — 구조**: PDN/AE forward 출력 shape·채널 = 스펙 일치(§D). student 768채널·맵 64×64 확인.
2. **단위 — teacher 비트 일치 (신규·강력 권장)**: teacher는 고정 가중치라 **아키텍처만 정확하면** 동일 입력에
   대해 **기존(anomalib) ↔ raw 양쪽의 teacher 출력이 부동소수점 오차 내로 일치**해야 한다. → "가중치·아키텍처
   로딩이 정확한가"를 학습 노이즈와 **분리**해 검증하는 깔끔한 게이트. **공개 teacher 가중치(①)만 있으면 됨**
   (`model.pt` 불필요).
3. **정합성 (조건부)**:
   - **결함 정답 라벨(C4)이 있으면** → 그 라벨로 **새 모델을 직접 평가**(IoU/검출률). 이게 가장 정확한 신호이며
     **B3를 대체**.
   - **라벨이 없으면** → (보조) 기존 `model.pt`(B3)와 동일 품목·이미지에서 이상맵·결함 위치/개수를 **느슨하게**
     비교(대략 위치). ⚠ **정확 일치 기대 금물**(student/AE 재학습 → 비트 비교 불가). `model.pt`가 굴러다니면
     5분짜리 smoke test로만 활용, 없으면 이걸 위해 학습 금지.
4. **벤치(선택)**: MVTec AD 일부 카테고리로 논문 수치 근접 확인(도메인 대변 못 함에 유의).
5. **회귀**: §H 체크리스트 + `pytest`/`tsc`.
6. **UI 종단**: 검출 드롭다운 EfficientAD → 확정&검사 → 히트맵·측정·진단(`판정원천` 표기) 확인.

---

## 12. [K] 제공물 체크리스트 (Claude Code가 직접 fetch vs 내가 제공)

> 7개 자료를 **출처 기준**으로 나누면, 실제로 사람이 손으로 넘겨야 하는 건 **⑤(필수)** 와 **⑥(선택)** 뿐이다.

**Claude Code가 터미널에서 직접 받을 수 있는 것 (공개 자산)**
- [ ] **① teacher 가중치** — `git clone https://github.com/nelson1425/EfficientAD` → `models/teacher_small.pth`·
      `teacher_medium.pth` 포함. (또는 anomalib이 학습 시작 시 자동 다운로드)
- [ ] **③ 참조 구현** — 위 clone이 곧 확보(`common.py` 등). anomalib 참조 시 `pip install`.
- [ ] **④ ImageNette** — fast.ai 공개 데이터. anomalib 사용 시 자동 다운로드.
- ⚠ **네트워크 주의**: Claude Code가 ② 논문에서 **403**을 만났다는 건 그쪽 egress가 제한적일 수 있다는 신호.
      혹시 `git clone`/`wget`/`pip`도 막히면 → 해당 자산은 사람이 받아 전달.

**내가(사람이) 제공해야 하는 것**
- [ ] **⑤ 품목 정상 이미지** (train/good + validation/good) — **도메인/사내 데이터, 외부에 없음. 필수 핸드오프.**
- [ ] (선택) **⑥ 기존 `model.pt`** 1개 — smoke test용. **결함 정답 라벨(C4)이 있으면 생략 가능.**
- [ ] (선택) **C4 결함 정답 라벨**(마스크/위치) — 있으면 §J 검증의 핵심.

**② 논문 — 공개 링크로 해결(브라우저 403 없음)**
- arXiv PDF: <https://arxiv.org/pdf/2303.14535>
- CVF(WACV 2024) PDF: <https://openaccess.thecvf.com/content/WACV2024/papers/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.pdf>

**불필요 / 격하**
- [x] **§10 결정 1·2 확정**(Teacher=A, 데이터 레짐=충분).
- ~~A4·B2 (WideResNet/ImageNet distillation)~~ → A 채택으로 불필요.
- A3 → 구현 불필요(배경 독서).
- (있다면) ⑦ EfficientAD 분석 PDF → 1차 기준으로 좋으나, ②+③ 및 본 문서의 확정 정본값(분위수 0.9/0.995,
  p_hard 0.999, PDN-S/M 구조 등)이 상당 부분 대체.

---

## 13. 미해결/확인 필요 (대부분 이번 개정에서 확정됨)

- [x] PDN-S/M 채널·pool/1×1 위치(§D) — 확정(정밀 kernel/pad는 `common.py` 복사).
- [x] student 확장 채널 = 768(§D) — 확정. AE 64×64·384채널(디코더 크기는 `common.py` 복사).
- [x] hard loss 분위수 **p_hard = 0.999**(E1) — 확정. penalty: 앞 384채널 제곱평균, 가중 1, batch 1(E2) — 확정.
- [x] 맵 정규화 분위수 **a=0.9 / b=0.995**, **4개 q값**, q_a→0·q_b→0.1 선형변환 후 평균(E5/E6) — 확정.
- [x] 학습 iteration ~70k · Adam · lr 1e-4(후반 ×0.1) · wd 1e-5 · 256² · batch 1(§F) — 확정.
- [ ] **augmentation 정확한 종류·확률**(특히 AE 입력 경로) — 참조 `common.py`/학습 스크립트에서 최종 확정.
- [ ] **`pad_maps`/padding 조합**(§10-6) — 참조 구현 따라 확정.
- [ ] **결함 정답 라벨(C4) 유무** — §J 정합성 분기 및 ⑥ 제거 여부 결정. *(미응답 — 회신 시 §J·⑥ 단정형으로 확정)*
- ~~teacher distillation 소스/절차~~ — A 채택으로 해당 없음(teacher는 B1 가중치 로드).
- **Phase 2(중간/few-shot)** — 의도적 보류. §F·§E5 확장 seam만 남기고, 라우팅 정책은 오케스트레이션 레이어에서
  별도 확정(§0·§8).

---

## 출처

- EfficientAD (WACV 2024): [openaccess 논문 페이지](https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html) · [PDF](https://openaccess.thecvf.com/content/WACV2024/papers/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.pdf) · [arXiv PDF](https://arxiv.org/pdf/2303.14535)
- 참조 구현: [`nelson1425/EfficientAD`](https://github.com/nelson1425/EfficientAD) (논문 수치 근접 재현) · anomalib `EfficientAd`([문서](https://anomalib.readthedocs.io/))
- 참고 리뷰(코드 설명): [Medium — EfficientAD review with code](https://medium.com/@yangbosung82/efficientad-the-research-paper-review-with-code-explanation-07a690477410) · [techbless 논문 리뷰(KR)](https://techbless.github.io/2024/06/22/efficient-ad/)
- 정본 값 근거: 논문 §3.4(맵 정규화) + Table 3(a=0.9·b=0.995·p_hard=0.999 기본값) + anomalib 구현(4 q값·forward 내부 정규화·batch 1·`pad_maps`).

*근거: 소스코드 분석(`docs/EfficientAD.md`) + EfficientAD 논문 공개정보 + 참조 구현 대조. 정밀 layer 수치(kernel/pad·AE 디코더 크기)는 `common.py`에서 그대로 복사하여 확정.*
