"""Stage-3 patch 증강 — **해부학 안전**하게. (현행 학습에는 증강이 하나도 없다)

입력 patch 는 (C,64,64,64), 축 순서 (z,y,x) 이고 **마지막 축 x 가 좌우(L/R)** 다.
채널 의미: 0=image, 1=혈관 이진, 2=혈관 36클래스 라벨/36  (4채널 캐시면 1=S1확률, 2=이진, 3=라벨/36)

⚠️ 핵심 주의 — **좌우 미러는 라벨 스왑이 필수**:
   라벨 채널에는 R_M1=5 / L_M1=7 처럼 **좌우가 구분된 값**이 들어있다. 볼륨만 뒤집으면
   "오른쪽 자리에 왼쪽 혈관 라벨"이 되어 해부학적으로 모순된 입력이 된다. x 축을 뒤집을 때는
   반드시 좌우 라벨쌍을 함께 바꾼다(정중선 1/10/15/16 은 그대로).

강도 증강은 **image 채널에만** 적용한다(마스크·라벨 채널에 감마/노이즈를 걸면 값의 의미가 깨짐).
"""
import numpy as np
from scipy import ndimage

# vessel_mapping.json 의 좌우쌍 (common/stage25_locations.py 상수와 동일)
LR_PAIRS = [(2, 3), (4, 6), (5, 7), (8, 9), (11, 12), (13, 14), (17, 19), (18, 20),
            (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32), (33, 34), (35, 36)]
MIDLINE = {0, 1, 10, 15, 16}                     # 0=배경, BA, ACOM, 3rd-A2/A3

_SWAP = np.arange(37, dtype=np.int16)
for _a, _b in LR_PAIRS:
    _SWAP[_a], _SWAP[_b] = _b, _a

# ★ 2026-08-13 (§VII-18) — **위치 라벨(1..52)의 좌우쌍**.
#   위 `_SWAP` 은 혈관 라벨 채널(36클래스)만 바꾼다. headB 는 위치 라벨을 `nn.Embedding` 으로
#   따로 받는데 **그건 안 바뀌고 있었다** → x 미러 시 "좌측으로 보이는 영상 + 우측 위치 라벨"
#   이라는 모순 표본이 만들어진다. 학습 patch 의 93.5% 가 좌우쌍 위치이고 미러 확률 0.5 이므로
#   **전체 표본의 약 47%** 가 영향을 받는다.
LOC_LR_PAIRS = [(1, 2), (3, 4), (5, 6), (9, 10), (11, 12), (13, 14), (15, 16), (18, 19),
                (20, 21), (22, 23), (24, 25), (26, 27), (28, 29), (30, 31), (32, 33),
                (34, 35), (37, 38), (39, 40), (41, 42), (43, 44), (45, 46), (47, 48),
                (49, 50), (51, 52)]
LOC_MIDLINE = {7, 8, 17, 36}                  # BA trunk · VA-BA · BA tip · Acom
LOC_SWAP = np.arange(53, dtype=np.int16)
for _a, _b in LOC_LR_PAIRS:
    LOC_SWAP[_a], LOC_SWAP[_b] = _b, _a
assert len({l for p in LOC_LR_PAIRS for l in p} | LOC_MIDLINE) == 52, "52개 위치를 다 덮어야 한다"


def swap_loc(loc):
    """위치 라벨 1..52 의 좌우 교환. 정중선(7·8·17·36)은 그대로."""
    return int(LOC_SWAP[int(loc)])


def swap_lr_labels(seg_scaled):
    """라벨/36 스케일 채널의 좌우 라벨을 교환. 값→정수 복원→스왑→재스케일."""
    lab = np.rint(np.clip(seg_scaled, 0, 1) * 36.0).astype(np.int16)
    return (_SWAP[np.clip(lab, 0, 36)].astype(np.float32)) / 36.0


class PatchAug:
    """nnU-Net 계열의 축소판. `label_ch` 로 지정된 채널만 좌우 스왑 대상.

    p_mirror  : 축별 미러 확률(x 축이면 라벨 스왑 동반)
    mirror_zy : z·y 축 미러도 켤지(해부학적으로는 불가능한 배치이나 nnU-Net 기본은 전축 미러)
    """
    def __init__(self, img_ch=0, label_ch=(2,), p_mirror=0.5, mirror_zy=True,
                 p_mirror_lr=None,
                 p_noise=0.15, p_blur=0.20, p_bright=0.15, p_contrast=0.15, p_gamma=0.15, seed=None):
        """★ 2026-08-16 — `p_mirror_lr` 신설: **좌우(x)축 미러만** 따로 제어한다.

        왜: RSNA 2025 1위는 fine 모델에서 **좌우 미러를 껐다**("해부학적 비대칭 보존").
            우리는 좌우쌍 라벨 스왑(`swap_loc`)을 붙여 켜 두었는데, 그게 옳은지 **미검증**이다.
            z·y 미러는 그대로 두고 x 만 끄는 A/B 를 하려면 축별 확률이 필요하다.
        기본값 None = `p_mirror` 를 그대로 따름 → **기존 동작과 완전히 동일**."""
        self.img_ch, self.label_ch = img_ch, tuple(label_ch)
        self.p_mirror, self.mirror_zy = p_mirror, mirror_zy
        self.p_mirror_lr = p_mirror if p_mirror_lr is None else float(p_mirror_lr)
        self.p = dict(noise=p_noise, blur=p_blur, bright=p_bright, contrast=p_contrast, gamma=p_gamma)
        self.rng = np.random.default_rng(seed)

    def __call__(self, x, return_flips=False, force_lr=None):
        """return_flips=True 면 (x, 뒤집힌 축 리스트) 반환.
        ★ 보조 분할 타깃처럼 **같이 뒤집어야 하는 배열**이 있을 때 필수 — 안 맞추면 타깃이 어긋난다.

        ★ `force_lr` (2026-08-19) — 좌우(ax 2) 미러 여부를 **밖에서 지정**한다(None 이면 기존 난수).
          왜: `LocBatchSampler` 는 증강 **전** 위치 L 로 배치를 묶는데, 미러를 행마다 따로 걸면
              `swap_loc` 이 행별로 L→파트너로 바꿔 **그룹이 갈라진다.**
              실측 산수: 그룹 4행(양성2·음성2)에서 살아남는 pos-neg 쌍이 4→2(절반),
              쌍이 하나도 안 남는 배치가 1/8. 좌우쌍 48개 위치가 전부 해당(정중선 4개만 무사).
          → 샘플러가 그룹당 하나의 flip 을 정해 넘기면 쌍이 100% 보존되고,
             배치 간에는 여전히 섞이므로 증강 다양성도 남는다."""
        r = self.rng
        x = np.asarray(x, np.float32)
        flips = []
        # ---- 공간: 미러 (전 채널 동일 적용)
        axes = (0, 1, 2) if self.mirror_zy else (2,)
        for ax in axes:
            _p = self.p_mirror_lr if ax == 2 else self.p_mirror   # ax 2 = 좌우(L/R) 축
            _do = (bool(force_lr) if (ax == 2 and force_lr is not None) else (r.random() < _p))
            if _do:
                flips.append(ax)
                x = np.flip(x, axis=ax + 1)                    # +1 = 채널축 보정
                if ax == 2:                                    # ★ 좌우 미러 → 라벨 스왑
                    x = x.copy()
                    for c in self.label_ch:
                        # ⚠️ 2026-08-12 — 채널 부분집합(--keep-ch)을 쓰면 라벨 채널 **인덱스가 바뀐다**.
                        #    조용히 건너뛰면 좌우 미러 시 라벨 스왑이 빠져 학습이 망가진다(§VIII-7 #18).
                        #    호출부가 올바른 인덱스를 주도록 강제한다.
                        if c >= x.shape[0]:
                            raise IndexError(
                                f"label_ch={self.label_ch} 인데 입력이 {x.shape[0]}채널이다. "
                                f"--keep-ch 로 채널을 줄였다면 PatchAug(label_ch=...) 도 새 인덱스로 줄 것")
                        x[c] = swap_lr_labels(x[c])
        x = np.ascontiguousarray(x)
        # ---- 강도: image 채널만
        im = x[self.img_ch]
        if r.random() < self.p["blur"]:
            im = ndimage.gaussian_filter(im, sigma=float(r.uniform(0.5, 1.25)))
        if r.random() < self.p["noise"]:
            im = im + r.normal(0, float(r.uniform(0.01, 0.10)), im.shape).astype(np.float32)
        if r.random() < self.p["bright"]:
            im = im * float(r.uniform(0.75, 1.25))
        if r.random() < self.p["contrast"]:
            m = im.mean(); im = (im - m) * float(r.uniform(0.75, 1.25)) + m
        if r.random() < self.p["gamma"]:
            lo, hi = float(im.min()), float(im.max())
            if hi > lo:
                g = float(r.uniform(0.7, 1.5))
                im = ((im - lo) / (hi - lo)) ** g * (hi - lo) + lo
        x[self.img_ch] = im
        return (x, flips) if return_flips else x


def selftest():
    """라벨 스왑이 좌우쌍을 정확히 바꾸는지 + 두 번 스왑하면 원본인지."""
    lab = np.zeros((4, 4, 4), np.float32)
    vals = [1, 5, 7, 17, 19, 10, 35, 36]
    for i, v in enumerate(vals): lab.flat[i] = v / 36.0
    sw = swap_lr_labels(lab)
    got = [int(round(float(sw.flat[i]) * 36)) for i in range(len(vals))]
    exp = [1, 7, 5, 19, 17, 10, 36, 35]
    assert got == exp, (got, exp)
    assert np.allclose(swap_lr_labels(sw), lab, atol=1e-6)
    # float16 왕복 정밀도
    l16 = (np.arange(37, dtype=np.float32) / 36.0).astype(np.float16).astype(np.float32)
    assert np.array_equal(np.rint(l16 * 36).astype(int), np.arange(37)), "float16 라벨 복원 실패"
    print("selftest OK ·", got)


if __name__ == "__main__":
    selftest()


# ─────────────────────────────────────────────────────────────────────────────
# ★ 위치 id 분해 (2026-08-14, 사용자 지적) — `nn.Embedding(53,32)` 은 정수 id 에 대한
#   **자유 lookup table** 이라 "22 는 우측, 23 은 좌측" 을 **데이터로 학습해야만** 안다.
#   명시적으로 준 적이 없다. 그리고 GT 0~2 건인 희소 위치는 그 항목 자체가 거의 학습되지 않아
#   side 도 같이 학습이 안 된다(손실의 54% 가 GT≤4 위치 · r(log GT, MCC)=+0.651).
#
#   52 = 좌우쌍 24×2 + 정중선 4 로 **정확히 분해**된다(이름 전수 검증, 불일치 0).
#     SEG_ID  : 위치 → 구간 1..28   (좌우쌍은 **같은 값**을 공유 → 데이터 2배)
#     SIDE_ID : 위치 → 0=R · 1=L · 2=정중선   (**명시적으로 준다**)
#   쌍 (a,b) 는 전부 a<b 이고 a=R · b=L 이다(검증됨).
N_LOC = 52
N_SEG = len(LOC_LR_PAIRS) + len(LOC_MIDLINE)              # 28
SEG_ID = np.zeros(N_LOC + 1, np.int64)
SIDE_ID = np.full(N_LOC + 1, 2, np.int64)                 # 기본 2(정중선) — 0번 인덱스 포함
_s = 0
for _a, _b in sorted(LOC_LR_PAIRS):
    _s += 1
    SEG_ID[_a] = _s; SIDE_ID[_a] = 0                      # R
    SEG_ID[_b] = _s; SIDE_ID[_b] = 1                      # L
for _m in sorted(LOC_MIDLINE):
    _s += 1
    SEG_ID[_m] = _s; SIDE_ID[_m] = 2                      # 정중선
assert _s == N_SEG, f"구간 수 {_s} != {N_SEG}"
assert (SEG_ID[1:] > 0).all(), "구간 id 가 안 매겨진 위치가 있다"
del _s, _a, _b, _m


def loc_factor_selftest():
    """분해가 왕복 항등인지 — 구간+side 로 원래 위치를 복원할 수 있어야 한다."""
    inv = {}
    for L in range(1, N_LOC + 1):
        k = (int(SEG_ID[L]), int(SIDE_ID[L]))
        assert k not in inv, f"충돌: {L} 과 {inv[k]} 가 같은 (구간,side)"
        inv[k] = L
    assert len(inv) == N_LOC, f"{len(inv)} != {N_LOC}"
    for L in range(1, N_LOC + 1):
        p = swap_loc(L)
        if L in LOC_MIDLINE:
            assert p == L and SIDE_ID[L] == 2
        else:
            assert SEG_ID[p] == SEG_ID[L], f"{L}↔{p} 구간 불일치"
            assert SIDE_ID[p] != SIDE_ID[L], f"{L}↔{p} side 같음"
    print(f"loc_factor selftest OK · 구간 {N_SEG} × side 3 → 위치 {N_LOC} 복원 가능")
