# 2×2 커널 기반 Subpixel 관계 수치화 — 구현 및 개념 정리

## 1. 목표

- 입력: 16384(W) × 1000(H) 그레이스케일 이미지
- 2×2 커널을 이미지 전체에 슬라이딩(stride=1)하며 가로/세로 방향 픽셀 간 관계(subpixel)를 수치화
- 결과: 원본과 동일한 16384×1000 크기의 재구성 이미지

### 핵심 개념
2×2 커널이 픽셀 `(x,y), (x+1,y), (x,y+1), (x+1,y+1)`을 덮을 때, 이 4개 픽셀의 "중심"은 정수 좌표가 아니라 `(x+0.5, y+0.5)` — 즉 원본 그리드의 **subpixel 위치**다. 여기서 계산한 값은 원래 그리드가 아니라 이 half-integer 그리드에 위치하는 값이 된다.

### 크기(shape) 처리
2×2 커널을 padding 없이 valid하게 슬라이딩하면 출력 크기는 `(H-1)×(W-1)`이 된다. 원본 크기(1000×16384)를 유지하기 위해 마지막 행/열을 **edge 복제(replicate padding)** 로 채웠다.

---

## 2. 구현한 3가지 연산

### 2-1. 가로/세로 단순 차분 (Gradient, dx/dy)

```
dx(x,y) = I(x+1,y) - I(x,y)   # 가로 방향 밝기 변화량
dy(x,y) = I(x,y+1) - I(x,y)   # 세로 방향 밝기 변화량
```

- 부호가 있는 방향 정보(어느 쪽이 밝아지는지)를 보존
- 처리 시간(1000×16384 기준): 약 **0.77s**

### 2-2. Roberts Cross (대각선 차분 magnitude)

```
g1(x,y) = I(x+1,y+1) - I(x,y)     # 우하향 대각선 차분
g2(x,y) = I(x+1,y)   - I(x,y+1)   # 좌하향 대각선 차분
magnitude = sqrt(g1^2 + g2^2)
```

- 방향 없이 변화량의 크기만 표현
- 제곱/제곱근 연산 때문에 상대적으로 느림: 약 **2.45s**

### 2-3. Bilinear Subpixel 보간값

```
I_sub(x,y) = ( I(x,y) + I(x+1,y) + I(x,y+1) + I(x+1,y+1) ) / 4
```

- 차분이 아니라 subpixel 위치에서 **보간된 밝기값 자체**
- 가장 빠름: 약 **0.11s**

### 전체 코드

```python
import numpy as np


def compute_dxdy(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    dx(x,y) = I(x+1,y) - I(x,y)   : 가로 방향 밝기 변화량
    dy(x,y) = I(x,y+1) - I(x,y)   : 세로 방향 밝기 변화량
    반환: dx, dy 각각 원본과 동일한 shape (H, W), dtype=int16
    """
    img = img.astype(np.int16)
    h, w = img.shape

    dx = np.zeros_like(img, dtype=np.int16)
    dy = np.zeros_like(img, dtype=np.int16)

    dx[:, :-1] = img[:, 1:] - img[:, :-1]
    dx[:, -1] = dx[:, -2]

    dy[:-1, :] = img[1:, :] - img[:-1, :]
    dy[-1, :] = dy[-2, :]

    return dx, dy


def compute_roberts_cross(img: np.ndarray) -> np.ndarray:
    """
    g1(x,y) = I(x+1,y+1) - I(x,y)
    g2(x,y) = I(x+1,y)   - I(x,y+1)
    magnitude = sqrt(g1^2 + g2^2)
    반환: 원본과 동일한 shape (H, W), dtype=float32
    """
    img = img.astype(np.float32)
    h, w = img.shape

    g1 = img[1:, 1:] - img[:-1, :-1]
    g2 = img[1:, :-1] - img[:-1, 1:]
    mag = np.sqrt(g1 ** 2 + g2 ** 2)

    out = np.zeros((h, w), dtype=np.float32)
    out[:-1, :-1] = mag
    out[-1, :] = out[-2, :]
    out[:, -1] = out[:, -2]

    return out


def compute_bilinear_subpixel(img: np.ndarray) -> np.ndarray:
    """
    I_sub(x,y) = ( I(x,y) + I(x+1,y) + I(x,y+1) + I(x+1,y+1) ) / 4
    반환: 원본과 동일한 shape (H, W), dtype=float32
    """
    img = img.astype(np.float32)
    h, w = img.shape

    sub = (
        img[:-1, :-1] + img[1:, :-1] +
        img[:-1, 1:] + img[1:, 1:]
    ) / 4.0

    out = np.zeros((h, w), dtype=np.float32)
    out[:-1, :-1] = sub
    out[-1, :] = out[-2, :]
    out[:, -1] = out[:, -2]

    return out


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """결과를 8bit 이미지로 정규화 (저장/시각화용)"""
    arr = arr.astype(np.float32)
    amin, amax = arr.min(), arr.max()
    if amax - amin < 1e-6:
        return np.zeros_like(arr, dtype=np.uint8)
    norm = (arr - amin) / (amax - amin) * 255.0
    return norm.astype(np.uint8)
```

### 사용 예시

```python
import cv2

img = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)  # shape: (1000, 16384)

dx, dy = compute_dxdy(img)
roberts = compute_roberts_cross(img)
bilinear = compute_bilinear_subpixel(img)

cv2.imwrite("dx.png", normalize_to_uint8(dx))
cv2.imwrite("dy.png", normalize_to_uint8(dy))
cv2.imwrite("roberts.png", normalize_to_uint8(roberts))
cv2.imwrite("bilinear.png", normalize_to_uint8(bilinear))
```

### 성능 요약 (1000×16384 = 16.4M 픽셀 기준)

| 연산 | 처리 시간 | 특징 |
|---|---|---|
| dx/dy 차분 | ~0.77s | 방향 정보(부호) 보존 |
| Roberts Cross | ~2.45s | 대각선 기반, 방향 없이 크기만 |
| Bilinear subpixel | ~0.11s | 차분이 아닌 보간값 자체, 가장 빠름 |

메모리 참고: float32 배열 하나가 1000×16384×4byte ≈ 64MB. 메모리가 빠듯하면 float16 사용 또는 계산 직후 uint8로 정규화 권장.

---

## 3. 딥러닝 기술과의 연관성

### 3-1. 2×2 커널 슬라이딩 = CNN convolution 그 자체
구조적으로 CNN의 convolution layer와 완전히 동일하다. 차이는 **커널 가중치가 고정(hand-designed)이냐, 데이터로부터 backprop으로 학습되냐** 하나뿐이다.

- dx 커널: `[-1, 1]`
- Roberts Cross 커널: `[[1,0],[0,-1]]`, `[[0,1],[-1,0]]`
- CNN 첫 conv layer가 학습을 통해 자연스럽게 수렴하는 필터 형태와 매우 유사하다는 것이 CNN visualization 연구(Zeiler & Fergus, 2014 등)에서 잘 알려져 있음.

### 3-2. Sobel/Roberts류 gradient → 딥러닝에서도 "고정 필터"로 재사용됨
- Edge-aware loss, gradient loss(이미지 복원/초해상도), Laplacian pyramid network 등에서 Sobel 커널을 **non-trainable conv layer**로 박아 넣어 학습을 보조하는 경우가 많음.
- 위 코드 자체를 `nn.Conv2d(weight=고정 Sobel/Roberts 커널, requires_grad=False)`로 그대로 옮겨 PyTorch 모델의 한 layer로 끼워넣는 것도 가능.

### 3-3. "Sub-pixel"이라는 용어 — 딥러닝에서 다른 의미로도 쓰이므로 주의
초해상도(Super-Resolution) 분야의 **ESPCN(Efficient Sub-Pixel CNN)**에서 "sub-pixel convolution layer"(= PixelShuffle)라는 개념이 있는데, 이름만 같고 메커니즘은 반대다.

- 이번 구현 방식: 인접 픽셀 간 관계 계산 → correlation/gradient 추출 (크기 유지 또는 축소)
- ESPCN의 sub-pixel conv: 채널 차원의 값을 공간 차원으로 rearrange하여 **업샘플링**(저해상도 → 고해상도)

용어가 겹쳐서 헷갈리기 쉬우나 두 개념은 목적이 완전히 다르다. 이번 작업은 후자보다는 전자(correlation/gradient 추출)에 해당한다.

### 3-4. EfficientAD/PDN 연구와의 직접적 연결점
EfficientAD의 student-teacher 구조에서 anomaly map은 teacher와 student의 feature map 간 **pixel-wise 차이(difference)**를 계산해서 만든다. 이번에 구현한 dx/dy, Roberts magnitude 연산은 이걸 raw pixel 레벨에서 한 것이고, EfficientAD/PDN은 이를:

- raw intensity가 아니라 **학습된 고차원 feature space**에서
- 인접 픽셀이 아니라 **teacher-student 두 네트워크의 동일 위치 feature 벡터** 간에

계산한다는 점만 다를 뿐, "국소적 관계를 수치화해서 새로운 맵으로 재구성한다"는 핵심 아이디어는 동일하다. 즉 이번 구현은 **PDN이 만들어내는 anomaly map의 가장 원시적인(raw-pixel) 버전**이라고 볼 수 있다.

---

## 4. 결론 / 다음 단계 아이디어

- 지금 구현한 것은 hand-crafted feature extractor이며, 딥러닝은 이 필터 자체를 데이터로부터 학습시키는 방식.
- 이 3가지 연산을 학습 가능한 파라미터로 바꿔서 작은 CNN에 넣고 end-to-end로 학습시키면, 데이터 특성(예: 웨이퍼 표면의 특정 결함 패턴)에 최적화된 gradient/subpixel 연산자를 자동으로 찾아낼 수 있음.
- 확장 아이디어: dx/dy를 Sobel처럼 노이즈에 더 강건한 형태로 확장, 또는 고정 conv layer로 만들어 anomaly-manxi 파이프라인에 통합.
