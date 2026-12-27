"""STEP 2/3 — **위치 조건부** Stage-3 (사용자 제안의 구현형).

제안: Stage-3 를 "이 patch 에 동맥류가 있나"(위치 무관) 대신 **"이 patch 의 위치에 동맥류가 있나"** 로.
상한 측정(S3-(w)): 제안 정식화 **0.5050** vs 현행 정식화가 완벽할 때 **0.2005** → 천장이 2.5배.

왜 52개 분리 모델이 아니라 **조건부 단일 모델**인가:
  올바른 라벨("자기 위치 동맥류를 담았나")의 train292 양성은 **261개**뿐이고, 위치별로는
  ≥20 인 곳이 2개 · 1~4 가 24개 · 0 이 11개다(S3-(w)). 52개로 쪼개면 학습이 불가능하다.
  → location embedding 을 넣어 **파라미터를 공유**하면 261개를 쪼개지 않고 전부 쓰면서
    위치별 결정경계는 확보한다. 계산비용도 1× (52개 모델의 1.5~3× 대비).

헤드 2개 (멀티태스크):
  head A : containment y/n        (현행 라벨, 양성 2,588) — 검출 능력 유지
  head B : 위치조건부 y/n          (올바른 라벨, 양성  261) — 라벨 순도 9.5% 문제 정면 공격
⚠️ head B prevalence 1.3% → pos_weight ≈ 75. B-8 이 pos_weight 50 에서 학습 실패한 전례가 있어
   **focal loss + 양성 오버샘플링**을 기본으로 둔다.

Run: CUDA_VISIBLE_DEVICES=3 python experiments/stage3/stage3_train_loc.py --tag _locA --aug --ckpt-sel
     (--headb 를 주면 head B 까지 멀티태스크)
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.abspath(__file__))   # ★ 자립: lib/ 자신
_sys.path.insert(0, _R)          # ★ 자립: 필요한 모듈은 전부 lib/ 안에 복사돼 있다
import os, sys, json, time, argparse, copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import config as C, data as D, preprocess_dataset as PC
sys.path.insert(0, _R)
import model as M3
from stage3_aug import PatchAug
from stage3_train_v2 import auc, prat
from evaluate_populated import evaluation_function, evaluation_aggregation, evaluation_average

N_LOC = 52


def make_head(d, hidden=0, dropout=0.3):
    """★ 2026-08-11 추가 — 헤드를 Linear 대신 MLP 로 바꿀 수 있게 한다 (`--head-mlp H`).

    왜: 현행 헤드는 `nn.Linear(d,1)` 한 층이라 점수가 **완전 가법 분해**된다.
          score = W_img·enc(x) + W_loc·emb(L) + b
                  └ L 무관 ┘      └ 영상 무관 ┘
        즉 위치 항이 **영상과 무관한 위치별 상수**다. 실측(§VII-3)에서 그 상수가
        train 출현빈도와 Spearman ρ=+0.689 로 강하게 상관 — 모델이 배운 위치 정보는
        사실상 **전역 사전확률**이었다.
        → "이 환자의 영상을 보니 28 이 29 보다 유력" 이라는 **영상 조건부 위치 선호**를
          구조적으로 표현할 수 없다. 구분불가 묶음에서 위치 간 점수차 = 전역 상수차뿐.

    MLP 한 층만 끼워도 concat 위에 비선형이 생겨 상호작용 항이 표현 가능해진다.
    hidden=0 이면 기존 Linear 그대로 (기본값 = 완전 하위호환).
    """
    if hidden <= 0:
        return nn.Linear(d, 1)
    return nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden),
                         nn.LeakyReLU(inplace=True), nn.Dropout(dropout),
                         nn.Linear(hidden, 1))


def build_net_for_ckpt(sd, in_ch=None, backbone="resenc", device="cpu"):
    """★ 2026-08-11 — 체크포인트에서 **부가 구조를 자동 감지**해 모델을 만들고 적재한다.

    왜: 평가 스크립트가 학습 스크립트의 구조 변경을 못 따라가 **오늘만 3번 죽었다**
        (`segdec.*` 키 불일치 · `aux_seg` 시 forward 3-tuple · build_labels 반환 6개).
        `--aux-seg` 같은 **플래그 방식은 잊으면 또 죽는다.** state_dict 가 이미 답을 갖고 있으므로
        거기서 읽는다. 호출부는 아무것도 몰라도 된다.

    감지 규칙
      aux_seg   `segdec.` 로 시작하는 키가 있으면 True
      head_mlp  헤드가 Sequential 이면 `headB.0.weight` 가 있고 그 out_features 가 hidden.
                Linear 면 `headB.weight` 뿐이라 0.
      dist_reg  `headD.weight` 의 out_features (0=없음 · 1=스칼라 거리 · 3=3D 오프셋)
      loc_coord `cmlp.0.weight` 의 out_features (0=없음)
      case_attn `cattn.` 키가 있으면 heads 수 (MultiheadAttention 은 heads 를 저장 안 하므로
                in_proj_weight 모양으로는 못 알아낸다 → **기본 4** 로 복원하고 불일치 시 raise)

    ⚠️ **구조를 새로 추가하면 여기 감지 규칙도 함께 추가할 것** (§VIII-7 #15).
       빠뜨리면 평가 스크립트 전체가 그 체크포인트에서 죽는다.

    반환: (net, spec)  · 키가 하나라도 어긋나면 **무엇이 어긋났는지 출력하며 raise**.
    """
    # ★ in_ch 도 체크포인트에서 자동 감지 (2채널 ablation 대응). 인자로 주면 그걸 우선.
    _sk = "enc.stem.convs.0.conv.weight" if backbone == "resenc" else None
    if _sk in sd:
        _det = int(sd[_sk].shape[1])
        if in_ch is not None and in_ch != _det:
            print(f"    ⚠️ in_ch 불일치: 인자 {in_ch} vs 체크포인트 {_det} → **체크포인트 값 사용**", flush=True)
        in_ch = _det
    assert in_ch is not None, "in_ch 를 감지도 못 하고 인자도 없음"
    _legacy = []
    aux = any(k.startswith("segdec") for k in sd)
    hm = int(sd["headB.0.weight"].shape[0]) if "headB.0.weight" in sd else 0
    dr = int(sd["headD.weight"].shape[0]) if "headD.weight" in sd else 0   # 0/1/3
    lc = int(sd["cmlp.0.weight"].shape[0]) if "cmlp.0.weight" in sd else 0
    sr = (int(sd["srefine.mlp.0.weight"].shape[0]) if "srefine.mlp.0.weight" in sd
          else (1 if "srefine.w" in sd else 0))      # mono 는 mlp 가 없다 → w 로 감지
    # ★ 2026-08-12 — 설정 버퍼(cfg)가 있으면 **그것이 진실**이다. 없으면 구형 체크포인트.
    _srcfg = sd.get("srefine.cfg"); _cacfg = sd.get("cattn.cfg")
    srr = float(_srcfg[0]) if _srcfg is not None else 0.0
    srk = int(_srcfg[1]) if (_srcfg is not None and len(_srcfg) > 1) else 0
    srm = bool(_srcfg[2] > 0.5) if (_srcfg is not None and len(_srcfg) > 2) else ("srefine.w" in sd)
    pg = bool(_cacfg[1] > 0.5) if _cacfg is not None else False
    ca = 4 if any(k.startswith("cattn") for k in sd) else 0   # ⚠️ lc 를 먼저 구해야 concat 판별이 맞다
    # attn_mode: locqk 는 cattn.qk 키로, concat 은 헤드 입력이 2배인 것으로 구분
    am = "residual"
    if ca and _cacfg is not None:
        am = CASEATTN_MODES[int(round(float(_cacfg[0])))]
    elif ca:
        _legacy.append("cattn.cfg 없음 → attn_mode 는 파라미터로 추정 (residual↔diff 구분 불가)")
        if any(k.startswith("cattn.qk") for k in sd):
            am = "locqk"
        else:
            # ⚠️ 하드코딩 금지 — loc_coord/fdim 이 붙으면 d 가 달라진다.
            #   d = 320(feat) + 32(emb) + loc_coord(+ fdim). concat 이면 헤드 입력이 2d.
            _hw = sd.get("headB.0.weight", sd.get("headB.weight"))
            _d = 320 + 32 + lc + (int(sd["fmlp.1.weight"].shape[0]) if "fmlp.1.weight" in sd else 0)
            if _hw is not None and _hw.shape[1] == 2 * _d:
                am = "concat"
            # ⚠️ residual 과 diff 는 파라미터가 동일해 **구분 불가** → 기본 residual.
            #    diff 체크포인트를 평가할 땐 호출부에서 attn_mode 를 명시할 것.
    # ★ 2026-08-14 — 위치 질의 분해(--loc-factor)는 **키 존재**로 확실히 감지된다.
    #   emb.weight 가 없고 emb_seg/emb_side 가 있으면 분해판이다. side_dim 은 모양에서 읽는다.
    # ★ 2026-08-16 (B-4) — 보조 seg 출력 채널 수도 체크포인트에서 감지한다.
    #   안 하면 2채널로 학습한 모델을 1채널로 복원하려다 size mismatch 로 죽거나,
    #   더 나쁘게는 평가 경로가 조용히 다른 구조를 쓴다(§VIII-7 #15).
    # FiLM 게이트: gate.0 은 (hidden, emb), gate.2 는 (feat, hidden). hidden 을 복원하면 구조가 같아진다.
    lg = int(sd["gate.0.weight"].shape[0]) if "gate.0.weight" in sd else 0
    _sk = sd.get("segdec.8.weight")
    segch = int(_sk.shape[0]) if _sk is not None else 1
    mf = int(sd["mflag.weight"].shape[1]) if "mflag.weight" in sd else 0
    lf = 1 if "emb_seg.weight" in sd else 0
    sdim = int(sd["emb_side.weight"].shape[1]) if lf else 8
    if lf and "emb.weight" in sd:
        raise RuntimeError("emb 와 emb_seg 가 동시에 있다 — 체크포인트가 손상됐다")
    cls = LocNetResEnc if backbone == "resenc" else LocNet
    kw = dict(in_ch=in_ch, aux_seg=aux, head_mlp=hm)
    if cls is LocNetResEnc:
        kw["dist_reg"] = dr; kw["case_attn"] = ca; kw["attn_mode"] = am; kw["loc_coord"] = lc
        kw["score_refine"] = sr; kw["sr_radius"] = srr; kw["sr_knn"] = srk
        kw["sr_mono"] = srm; kw["pos_gate"] = pg
        kw["loc_factor"] = lf; kw["side_dim"] = sdim; kw["seg_ch"] = segch; kw["loc_gate"] = lg
        kw["mirror_flag"] = mf     # ★ side_nomirror 는 파라미터를 안 만들므로 복원 대상이 아니다
    elif dr:
        raise RuntimeError("headD 는 LocNetResEnc 에만 있다 — backbone 을 확인할 것")
    elif lf:
        raise RuntimeError("--loc-factor 는 LocNetResEnc 에만 있다 — backbone 을 확인할 것")
    net = cls(**kw).to(device)
    miss, unexp = net.load_state_dict(sd, strict=False)
    # ⚠️ 설정 버퍼(cfg)는 2026-08-12 신설이라 그 이전 체크포인트에는 없다.
    #    **이것만** 누락을 허용한다(값은 위에서 이미 기본값으로 처리했다). 나머지는 그대로 죽인다.
    miss = [k for k in miss if not k.endswith(".cfg")]
    if miss or unexp:
        raise RuntimeError(
            f"체크포인트 불일치 (backbone={backbone} in_ch={in_ch} aux_seg={aux} "
            f"head_mlp={hm} dist_reg={dr} case_attn={ca})\n"
            f"  missing    {list(miss)[:6]}\n  unexpected {list(unexp)[:6]}")
    if sr and _srcfg is None:
        _legacy.append("srefine.cfg 없음 → sr_radius 를 0.0(케이스 전체)으로 가정")
    for _w in _legacy:
        print(f"    ⚠️ 구형 체크포인트: {_w}", flush=True)
    net.eval()
    # ★ 2026-08-16 — loc_gate / loc_factor / side_dim / seg_ch 도 **보고**한다.
    #   감지·복원은 이미 되고 있었는데(kw) spec 에 안 실려서, TRG/TRGS 같은 게이트 arm 을
    #   평가할 때 "게이트가 살아 있나"를 로그로 확인할 방법이 없었다.
    #   ⚠️ 게이트는 0-초기화라 **출력 비교로는 유무를 구분할 수 없다**(항등이 된다).
    #      그래서 spec 보고가 유일한 확인 수단이다.
    return net, dict(aux_seg=aux, head_mlp=hm, dist_reg=dr, case_attn=ca, attn_mode=am,
                     loc_coord=lc, score_refine=sr, sr_radius=srr, sr_knn=srk, sr_mono=srm, pos_gate=pg,
                     loc_gate=lg, loc_factor=lf, side_dim=(sdim if lf else 0), seg_ch=segch, mirror_flag=mf,
                     in_ch=in_ch, backbone=backbone)


def net_needs_case(net):
    """patch 끼리 서로를 봐야 하는 모듈이 붙어 있는가.

    ⚠️ 2026-08-12 — 이전에는 네 군데(케이스 배치 / 학습 forward / net_forward_ab /
       predict)가 **각자 `cattn` 만** 확인했다. `ScoreRefine` 을 붙이면 전부 통과되어
       모듈이 학습도 추론도 되지 않는다(어텐션 arm 을 죽였던 것과 같은 결함).
       판정은 여기 한 곳에서만 한다.
    """
    return (getattr(net, "cattn", None) is not None
            or getattr(net, "srefine", None) is not None)


def net_needs_coord(net):
    """좌표 텐서를 넘겨야 하는가 — loc_coord(임베딩) 또는 반경 제한 ScoreRefine."""
    sr = getattr(net, "srefine", None)
    return (getattr(net, "cmlp", None) is not None
            or (sr is not None and (getattr(sr, "radius", 0) > 0 or getattr(sr, "knn", 0) > 0)))


def net_forward_ab(net, xb, lb, fv=None, same_case=True, coord=None):
    """forward 반환 개수(aux_seg 유무)에 무관하게 (headA, headB) 만 꺼낸다.

    ⚠️ 2026-08-12 — **케이스 어텐션이 있으면 case_ids 를 넘겨야 한다.**
    안 넘기면 `CaseAttn` 이 그대로 통과해 **학습 ON / 추론 OFF** 불일치가 생긴다.
    평가 스크립트는 케이스 하나씩 통째로 넣으므로 기본값 `same_case=True`
    (배치 전체가 한 케이스) 로 둔다. ⚠️ **케이스를 쪼개 넣으면 안 된다** —
    쪼개면 patch 들이 서로를 못 봐서 학습 때와 다른 함수가 된다.
    """
    # ★ 2026-08-14 — 예전엔 여기서 **앞에서부터 잘랐다**(`--keep-ch 0,1` 규약).
    #   그 규약은 `--keep-ch 0,2,3`(s1ch territory 채널) 같은 **비-prefix 조합에서 조용히 틀린다**
    #   — 모델 3ch / 데이터 4ch 이면 [영상,vbin,vseg] 를 먹여 territory 를 통째로 버린다.
    #   이제 채널은 `build_labels(keep_ch=)` 가 **로드 시점에** 맞추므로 여기서 자를 일이 없다.
    #   불일치는 **조용히 넘기지 말고 죽인다**(§VIII-7 #15).
    _want = net.enc.stem.convs[0].conv.in_channels if hasattr(net, "enc") else xb.shape[1]
    if xb.shape[1] != _want:
        raise RuntimeError(
            f"채널 불일치: 데이터 {xb.shape[1]} vs 모델 {_want}. "
            f"평가 스크립트에 학습 때 쓴 --s1ch / --keep-ch 를 그대로 넘겨라.")
    ci = None
    if net_needs_case(net):
        if not same_case:
            raise RuntimeError("케이스 어텐션 모델은 케이스 단위로 통째로 넣어야 한다")
        ci = torch.zeros(len(xb), dtype=torch.long, device=xb.device)
    if getattr(net, "cmlp", None) is not None and coord is None:
        raise RuntimeError("loc_coord 모델인데 coord 가 안 들어왔다 — 좌표 없이 채점하면 "
                           "학습/추론 불일치(§VIII-7 #17). build_labels 의 7번째 반환을 넘길 것")
    # ★ 2026-08-16 — 모델이 받지 않는 kwarg 는 넘기지 않는다.
    #   `LocNet`(cnn 백본) 의 forward 는 (x, loc, fv) 뿐이라 case_ids/coord 를 무조건 넘기면
    #   `TypeError: unexpected keyword argument 'case_ids'` 로 죽는다(기존 버그, resenc 만 써서
    #   드러나지 않았다). 위의 두 가드가 "필요한데 없음" 은 이미 막으므로 여기서는
    #   **모델이 받는 것만** 넘기면 된다.
    import inspect
    _ok = inspect.signature(net.forward).parameters
    _kw = {}
    if "case_ids" in _ok: _kw["case_ids"] = ci
    if "coord" in _ok:    _kw["coord"] = coord
    o = net(xb, lb, fv, **_kw)
    return o[0], o[1]


def dist_reg_loss(pred, sg, w=1.0, eps=1e-6):
    """★ 거리 회귀 보조과제 — "자기 위치 동맥류가 patch 중심에서 얼마나 떨어져 있나".

    왜: §VII-4 실측에서 정답 꼬리표 patch 는 동맥류가 중심 5.9mm, 오답은 14.0mm 로
        **거리가 정답/오답을 가르는 실제 단서**다(단일 임계 AUC 0.785).
        aux-seg 는 그걸 8³ 분할 마스크로 **간접** 학습하는데, 정작 쓰이는 정보는
        스칼라 하나(중심까지 거리)다. 그걸 직접 회귀시킨다.

    타깃: aux-seg 타깃(sg, 자기 위치 동맥류 마스크)에서 질량중심까지의 정규화 거리.
          양성이 없는 patch 는 손실에서 제외한다(거리가 정의되지 않음).
    ⚠️ 상한 실측: 이 단서를 **완벽히** 써도 1등 46.6% (현재 headB 38.2%).
       기대 이득은 최대 +8.4%p 수준이다. 큰 폭을 기대하면 안 된다.
    """
    B = sg.shape[0]; G = sg.shape[-1]
    flat = sg.reshape(B, -1)
    has = flat.sum(1) > 0
    if has.sum() == 0:
        return pred.sum() * 0.0
    idx = torch.arange(G, device=sg.device, dtype=torch.float32)
    gg = torch.stack(torch.meshgrid(idx, idx, idx, indexing="ij"), 0).reshape(3, -1)
    m = flat / (flat.sum(1, keepdim=True) + eps)
    com = (m.unsqueeze(1) * gg.unsqueeze(0)).sum(-1)          # (B,3) 질량중심
    ctr = (G - 1) / 2.0
    if pred.dim() > 1 and pred.shape[-1] == 3:
        # ★ 3D 오프셋 — 거리뿐 아니라 **방향**까지. 각 축 −1~+1 로 정규화.
        #   거리만으로는 구면 위 어디든 같은 값이라 "내 영역 쪽인가" 를 구분할 수 없다.
        tgt = (com - ctr) / (ctr + eps)
        return w * nn.functional.smooth_l1_loss(pred[has], tgt[has].detach())
    tgt = torch.linalg.norm(com - ctr, dim=1) / (ctr * (3 ** 0.5) + eps)   # 0~1
    return w * nn.functional.smooth_l1_loss(pred[has], tgt[has].detach())


CASEATTN_MODES = ("residual", "concat", "diff", "locqk")


class CaseAttn(nn.Module):
    """★ 2026-08-11 — **케이스 안 patch 들끼리 정보를 교환**하는 self-attention.

    왜 필요한가 (§VII-4 ① · §VII-5 ⑥):
      동맥류 하나를 **평균 12.36개 patch** 가 담고 그중 정답 꼬리표는 1.14개다.
      나머지 11.22개는 "동맥류는 있는데 내 위치가 아닌" 경쟁자인데, **서로를 모른다.**
      · 순위 손실(§VII-4 ①)은 **손실만** 바꿨다 → 추론 때는 여전히 독립 채점이라
        patch i 의 점수가 patch j 의 내용에 의존할 수 없다 → 3/3 시드 악화.
      · territory 분할(§VII-5)은 영상을 갈라주려 했으나 **물리적으로 막혔다**(판별력 47.1%).
      → 남은 길은 **같은 영상을 보되 서로 의견을 교환**하는 것. 그게 이 모듈이다.

    표현하려는 것: "나는 38번 영역 patch 인데 동맥류가 보인다. 근데 내 영역 것 같진 않다"
                  를 37번 patch 가 듣고 자기 점수를 올리는 것.

    설계
      · 입력  (B, d) — 배치 안에 여러 케이스가 섞여 있고 `case_ids` 로 구분
      · 케이스별로 **마스킹된 self-attention** (다른 케이스와는 절대 섞이지 않음)
      · residual + LayerNorm — 어텐션이 0 이어도 원래 특징이 그대로 남음 → **하위호환·안전**
      · 순열 불변 (위치 인코딩 없음). patch 순서는 의미가 없다.

    ⚠️ 학습 데이터가 작다(headB 양성 261, posjit 포함 2,020). 파라미터를 최소로 두고
       dropout 을 건다. gate 를 0 으로 초기화해 **학습 초기에는 항등 함수**가 되게 한다.

    ★ 2026-08-12 — `residual` 모드가 실패한 뒤(순효과 −0.0240) 진단으로 나온 세 결함을
       각각 겨냥한 모드를 추가한다.

    진단 (§VII-6): 어텐션은 **양성 patch 를 14배 집중해서 보는데**(라우팅은 정확)
      정답 patch 점수를 −0.0344 내리고 경쟁자를 +0.0092 올린다(**반대 방향**). gate 도 음수.
      원인 추정:
        결함1 희석    잔차로 더하면 headB 가 "원래 특징" 과 "이웃 정보" 를 구분 못 한다.
                     경쟁자 12개는 이웃이 거의 같아 공통 성분만 더해지고 차이가 묽어진다.
        결함2 평균화  self-attention 은 **협력적 집계**다. 필요한 건 **경쟁적 비교**다.
        결함3 영상지배 352 중 위치는 32(9%) 뿐이라 Q·K 유사도가 영상에 지배된다.
                     같은 동맥류를 보는 patch 는 영상이 거의 같다(5.8%는 바이트 동일).

    모드
      residual  h + g·Attn(h)                    (기존)
      concat    [h ; g·Attn(h)] → 헤드 입력 2d   (결함1 — 헤드가 둘을 분리해 본다)
      diff      h + g·(h − Attn_others(h))       (결함2 — 이웃 평균과의 **차이**)
      locqk     Q·K 는 위치 embedding 에서만, V 는 전체 (결함3 — 위치가 라우팅을 정한다)
    """
    def __init__(self, d, heads=4, dropout=0.3, mode="residual", emb_dim=32, pos_gate=False):
        super().__init__()
        assert mode in CASEATTN_MODES, mode
        self.mode, self.d, self.emb_dim = mode, d, emb_dim
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        if mode == "locqk":
            # 위치 embedding(뒤쪽 emb_dim) 만으로 Q·K 를 만든다 → 라우팅이 위치로 정해진다
            self.qk = nn.Linear(emb_dim, d)
        # ★ gate 0 초기화 → 초기 출력 = 입력(concat 은 뒤쪽 절반이 0). 도움될 때만 켜진다.
        #   ⚠️ pos_gate=True 면 softplus 로 **양수 제약**. diff 모드에서 gate 가 음수로 가면
        #      h+g(h−a) = (1+g)h − g·a 가 되어 사실상 residual 로 되돌아간다(2026-08-12 실측).
        #      대비를 **강제**하려면 부호를 묶어야 한다. softplus(−4)≈0.018 로 시작.
        self.pos_gate = pos_gate
        self.gate = nn.Parameter(torch.full((1,), -4.0) if pos_gate else torch.zeros(1))
        # ★ 2026-08-12 — mode·pos_gate 는 **파라미터에 안 남아** 체크포인트에서 복원이 안 됐다.
        #   residual↔diff 는 파라미터가 동일하고, pos_gate 는 흔적이 없다 → 추론에서 **다른 함수**가
        #   된다(함정 #17 과 같은 유형). 버퍼로 박아 state_dict 에 실린다.
        self.register_buffer("cfg", torch.tensor(
            [float(CASEATTN_MODES.index(mode)), float(pos_gate)]), persistent=True)

    def _g(self):
        return nn.functional.softplus(self.gate) if self.pos_gate else self.gate

    def out_dim(self):
        return self.d * 2 if self.mode == "concat" else self.d

    def _attend(self, hm):
        """hm: (n, d) → (n, d) 어텐션 출력. diff 는 자기 자신을 제외한다."""
        q = self.ln(hm).unsqueeze(0)
        if self.mode == "locqk":
            qk = self.qk(hm[:, -self.emb_dim:]).unsqueeze(0)
            a, _ = self.attn(qk, qk, q, need_weights=False)
            return a.squeeze(0)
        mask = None
        if self.mode == "diff":
            n = hm.shape[0]
            mask = torch.zeros(n, n, device=hm.device, dtype=torch.bool)
            mask.fill_diagonal_(True)            # 자기 자신 제외 → 순수 '이웃 평균'
        a, _ = self.attn(q, q, q, attn_mask=mask, need_weights=False)
        return a.squeeze(0)

    def forward(self, h, case_ids):
        if case_ids is None:
            # ⚠️ concat 은 차원이 달라 그냥 통과시킬 수 없다 — 0 을 이어붙인다.
            return torch.cat([h, torch.zeros_like(h)], -1) if self.mode == "concat" else h
        out = torch.cat([h, torch.zeros_like(h)], -1) if self.mode == "concat" else h.clone()
        for c in torch.unique(case_ids):
            m = case_ids == c
            if int(m.sum()) < 2:                # 혼자면 교환할 상대가 없다
                continue
            a = self._attend(h[m])
            if self.mode == "concat":
                out[m] = torch.cat([h[m], self._g() * a], -1)
            elif self.mode == "diff":
                out[m] = h[m] + self._g() * (h[m] - a)      # 이웃 평균과의 **차이**
            else:
                out[m] = h[m] + self._g() * a
        return out


class ScoreRefine(nn.Module):
    """★ 2026-08-12 — **점수 수준 경쟁**. 사용자가 원한 메커니즘의 직접 구현.

    지금까지의 어텐션(CaseAttn)은 **헤드 앞에서 특징을 섞었다.** 그러면 각 patch 가
    이웃의 '판단' 이 아니라 '재료' 만 받는다. 실측에서 두 모드(residual·diff)가
    **같은 gate 부호로 수렴**해 사실상 같은 함수가 됐고, 둘 다 대조군에 −0.025 졌다.

    사용자가 원한 것:
      28번 patch  "내 점수 0.7, 옆 29번은 0.5 → 내가 맞네, 올리자"
      29번 patch  "내 점수 0.5, 옆 28번은 0.7 → 내 위치 아니네, 내리자"

    → **점수를 주고받아 비교**한다. 특징이 아니라 결정을 비교하는 것.

    구조 (파라미터 최소)
      각 patch i 에 대해 같은 케이스의 **공간 이웃** j 들의 예비 점수를 모아
        [ s_i , s_i − max_j s_j , s_i − mean_j s_j , n_이웃 ]
      를 작은 MLP 에 넣어 보정량 Δ 를 낸다.  s_final = s_i + gate · Δ

    ⚠️ 이웃은 **patch 중심 거리**로 정한다(GT 불필요, 배포 가능).
       반경을 안 주면 케이스 전체를 이웃으로 본다.
    ⚠️ gate 0 초기화 → 초기에는 항등.
    """
    def __init__(self, hidden=16, radius=0.0, knn=0, mono=False):
        super().__init__()
        # ★ 2026-08-12 (§VII-7b 의 교훈을 점수 수준으로 옮김) — **단조 제약**.
        #   pos_gate 를 그대로 가져오면 안 된다: 여기서는 gate 부호가 **의미가 없다**
        #   (MLP 출력이 부호를 상쇄하므로). 강제해야 할 것은 gate 가 아니라 **반응 방향**이다.
        #       Δ = a·(s_i − s_max) + b·(s_i − s_mean),   a,b ≥ 0 (softplus)
        #   · 옆 patch 가 나보다 높다 → (s_i − s_max) < 0 → Δ < 0 → **내 점수 내림**
        #   · 내가 이웃 중 최고다   → (s_i − s_max) > 0 → Δ > 0 → **내 점수 올림**
        #   파라미터 2개. 구조적으로 **반대 방향을 학습할 수 없다.**
        self.mono = bool(mono)
        self.radius = float(radius)
        # ★ 2026-08-12 (§VII-8) — **고정 k 이웃**. 반경은 학습(케이스당 8 patch)과
        #   추론(74 patch)에서 이웃 수가 10.4배 달라진다. k 를 고정하면 양쪽이 같아진다.
        #   k=0 이면 기존 동작(반경 또는 케이스 전체).
        self.knn = int(knn)
        # ★ 반경은 파라미터가 아니라 체크포인트에 안 남는다 → 추론에서 케이스 전체로 되돌아간다.
        self.register_buffer("cfg", torch.tensor(
            [float(radius), float(knn), float(mono)]), persistent=True)
        self.mlp = (None if mono else
                    nn.Sequential(nn.Linear(4, hidden), nn.LeakyReLU(), nn.Linear(hidden, 1)))
        self.w = nn.Parameter(torch.full((2,), -4.0)) if mono else None   # softplus(−4)≈0.018
        self.gate = nn.Parameter(torch.zeros(1)) if not mono else None

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, s, case_ids, coord=None):
        # ⚠️ 2026-08-12 — AMP 아래에서 s 는 fp16, MLP 출력은 fp32 라 `out[m] =` 가 dtype
        #    에러를 낸다(스모크가 잡음). 점수 비교는 n 이 작아 비용이 무의미하므로
        #    **fp32 로 계산하고 마지막에 원래 dtype 으로 되돌린다.**
        if case_ids is None:
            return s
        dt = s.dtype
        s = s.float()
        coord = coord.float() if coord is not None else None
        out = s.clone()
        for c in torch.unique(case_ids):
            m = case_ids == c
            n = int(m.sum())
            if n < 2:
                continue
            si = s[m]                                   # (n,)
            eye = torch.eye(n, dtype=torch.bool, device=s.device)
            if (self.radius > 0 or self.knn > 0) and coord is not None:
                dist = torch.cdist(coord[m], coord[m])  # (n,n)
                adj = ~eye
                if self.radius > 0:
                    adj &= dist <= self.radius
                if self.knn > 0 and n > 1:
                    # 자기 자신을 제외한 **최근접 k개**만 남긴다 (학습·추론 동일).
                    kk = min(self.knn, n - 1)
                    dm = dist.masked_fill(eye, float("inf"))
                    keep = torch.zeros_like(adj)
                    keep.scatter_(1, dm.topk(kk, dim=1, largest=False).indices, True)
                    adj &= keep
            else:
                adj = ~eye
            has = adj.any(1)
            cnt = adj.sum(1).clamp(min=1).float()
            S = si.unsqueeze(0).expand(n, n)
            # ⚠️ 이웃이 0개면 max 가 −inf/−1e4 가 되어 (si − s_max) 가 폭주한다.
            #    AMP(fp16) 에서 오버플로·그래디언트 오염 위험 → **자기 값으로 채워** 차이를 0 으로.
            s_max = torch.where(adj, S, si.unsqueeze(1).expand(n, n)).max(1).values
            s_mean = torch.where(adj, S, torch.zeros_like(S)).sum(1) / cnt
            s_mean = torch.where(has, s_mean, si)
            hf = has.float()
            feat = torch.stack([si, si - s_max, si - s_mean, cnt.log1p() * hf], 1)
            if self.mono:
                a, b = nn.functional.softplus(self.w).unbind()
                out[m] = si + (a * (si - s_max) + b * (si - s_mean)) * hf
            else:
                out[m] = si + self.gate.float() * self.mlp(feat).squeeze(1) * hf
        return out.to(dt)


class LocNet(nn.Module):
    """Classifier3D 백본 + location embedding 을 FC 직전에 concat. 헤드 2개."""
    def __init__(self, in_ch=3, emb=32, dropout=0.3, n_feat=0, fdim=64, aux_seg=False, head_mlp=0):
        """n_feat>0 이면 patch 특징 벡터를 MLP 로 받아 concat (S3-(ac) 탐침 AUC 0.809).
        ⚠️ 양성이 ~2천개뿐이라 MLP 는 작게(64) 두고 dropout 을 건다."""
        super().__init__()
        base = M3.build(n_classes=1, in_ch=in_ch, pool="max")
        self.stem, self.blocks, self.pool = base.stem, base.blocks, base.pool
        feat = base.fc.in_features
        self.emb = nn.Embedding(N_LOC + 1, emb)
        self.drop = nn.Dropout(dropout)
        self.fmlp = None; d = feat + emb
        if n_feat > 0:
            self.fmlp = nn.Sequential(nn.LayerNorm(n_feat), nn.Linear(n_feat, fdim), nn.LeakyReLU(),
                                      nn.Dropout(dropout), nn.Linear(fdim, fdim), nn.LeakyReLU())
            d += fdim
        self.headA = make_head(d, head_mlp, dropout)     # containment
        self.headB = make_head(d, head_mlp, dropout)     # 위치조건부
        # ★ 보조 분할 헤드 (RSNA 1위 ablation 2위 요인 −0.026). 백본 최종 4³ → 16³ 로 2회 업샘플.
        #   전해상도(64³)가 아니라 16³ 인 이유: 보조 목적은 "어디쯤인지 알게 하는 것"이라 거친 격자로 충분하고,
        #   B-8(전해상도 단독 분할)이 실패한 전례가 있어 과제를 쉽게 만든다.
        self.segdec = None
        if aux_seg:
            self.segdec = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                nn.Conv3d(feat, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.LeakyReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                nn.Conv3d(64, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.LeakyReLU(inplace=True),
                nn.Conv3d(32, 1, 1))

    def forward(self, x, loc, fv=None):
        f = self.blocks(self.stem(x))                     # (B,256,4,4,4)
        h = self.pool(f).flatten(1)
        h = torch.cat([h, self.emb(loc)], 1)
        if self.fmlp is not None:
            h = torch.cat([h, self.fmlp(fv)], 1)
        h = self.drop(h)
        a_, b_ = self.headA(h).squeeze(1), self.headB(h).squeeze(1)
        if self.segdec is None:
            return a_, b_
        if not (self.training or getattr(self, "seg_at_eval", False)):
            return a_, b_, None                           # ★ 추론: segdec 생략 (아래 주석)
        return a_, b_, self.segdec(f).squeeze(1)          # (B,16,16,16)


class LocNetResEnc(nn.Module):
    """★ RSNA 2025 1위 ablation 최대 요인(−0.108) = **분할 사전학습 백본**. 우리는 지금껏 scratch 였다.
    Stage-2(혈관 37클래스 ResEnc UNet)의 **encoder** 를 그대로 특징추출기로 쓰고 헤드만 새로 단다.


    ★ 2026-08-16 — **추론에서는 segdec 을 건너뛴다.**
      aux-seg 출력(`sg_`)은 **학습 손실에서만** 쓰인다(`net_forward_ab` 는 o[0],o[1] 만 꺼내고
      평가 스크립트도 headB 점수만 쓴다). 그런데 eval 모드에서도 매번 8³ 디코더를 돌려
      결과를 버리고 있었다. `self.training` 이 False 면 `sg_=None` 으로 두고 계산을 생략한다.
      ⚠️ **튜플 길이는 그대로 유지**한다(None 을 넣는다). 길이를 바꾸면 `net_forward_ab` 밖의
         호출부가 조용히 어긋난다.
      ⚠️ seg 맵이 eval 에서 필요하면(시각화 등) `net.seg_at_eval = True` 로 켠다.

    채널 처리: Stage-2 는 in_ch=1(영상)로 학습됐는데 우리 patch 는 3채널[영상,혈관이진,라벨/36].
      → stem 의 첫 conv 를 3채널로 넓히고 **채널0 에 사전학습 가중치를 복사, 나머지는 0 초기화**.
        (0 초기화라 초기 출력이 사전학습 모델과 동일 → 사전학습 효과를 보존)
    """
    def __init__(self, in_ch=3, emb=32, dropout=0.3, pretrained="", freeze=0, aux_seg=False,
                 n_feat=0, fdim=64, head_mlp=0, dist_reg=False, case_attn=0,
                 attn_mode="residual", loc_coord=0, pos_gate=False, score_refine=0,
                 sr_radius=0.0, sr_knn=0, sr_mono=False, loc_factor=0, side_dim=8, seg_ch=1, loc_gate=0,
                 mirror_flag=0, side_nomirror=False):
        super().__init__()
        import models as M
        net = M.build_resenc(1, 37)
        if pretrained:
            sd = torch.load(pretrained, map_location="cpu")
            miss, unexp = net.load_state_dict(sd, strict=False)
            print(f"    사전학습 로드: {os.path.basename(pretrained)} (missing {len(miss)} · unexpected {len(unexp)})",
                  flush=True)
            assert len(miss) == 0 and len(unexp) == 0, "체크포인트 불일치 — 사전학습이 적용 안 됨"
        self.enc = net.encoder
        if in_ch != 1:                                  # stem 첫 conv 를 in_ch 로 확장
            old = self.enc.stem.convs[0].conv
            new = nn.Conv3d(in_ch, old.out_channels, old.kernel_size, old.stride,
                            old.padding, bias=old.bias is not None)
            with torch.no_grad():
                new.weight.zero_(); new.weight[:, :1] = old.weight
                if old.bias is not None: new.bias.copy_(old.bias)
            self.enc.stem.convs[0].conv = new
            self.enc.stem.convs[0].all_modules[0] = new
        if freeze:                                      # freeze>0 이면 앞 N 스테이지 동결
            for i, st in enumerate(self.enc.stages):
                if i < freeze:
                    for q in st.parameters(): q.requires_grad_(False)
        feat = 320                                      # 최종 스테이지 채널
        # ★ 2026-08-14 — 위치 질의를 **(구간 28) × (side 3)** 으로 분해한다 (`--loc-factor`).
        #   왜: `nn.Embedding(53,32)` 은 정수 id 자유 lookup 이라 "22=우측·23=좌측" 을
        #       **데이터로 학습해야만** 안다. 명시적으로 준 적이 없다. 게다가 GT 0~2 건인
        #       희소 위치는 그 항목이 거의 학습되지 않아 side 도 같이 학습이 안 된다.
        #   무엇이 달라지나: ① 좌우쌍이 **구간 벡터를 공유** → 그 항목의 유효 데이터 2배
        #                    ② side 를 **명시적 3-way** 로 준다(학습 대상이 아님)
        #   출력 차원은 `emb` 로 동일하게 맞춰 downstream 모양을 바꾸지 않는다.
        self.loc_factor = int(loc_factor)
        if self.loc_factor:
            from stage3_aug import SEG_ID, SIDE_ID, N_SEG
            sd_ = max(2, int(side_dim))
            assert sd_ < emb, f"side_dim({sd_}) 은 emb({emb}) 보다 작아야 한다"
            self.emb = None
            self.emb_seg = nn.Embedding(N_SEG + 1, emb - sd_)
            self.emb_side = nn.Embedding(3, sd_)
            self.register_buffer("seg_lut", torch.as_tensor(SEG_ID, dtype=torch.long))
            self.register_buffer("side_lut", torch.as_tensor(SIDE_ID, dtype=torch.long))
        else:
            self.emb = nn.Embedding(N_LOC + 1, emb)
        # ★ 2026-08-16 (③ gate) — **위치별 특징 선택**.
        #   왜: 현 headB 는 `nn.Linear(352,1)` 한 층이라 점수가 완전 가법 분해되고
        #       위치 항이 **영상과 무관한 상수**가 된다(실측 ρ=+0.689 = 전역 사전확률).
        #       "위치 26 에서는 이 특징을, 32 에서는 저 특징을" 을 표현할 방법이 없다.
        #   근거: 손으로 만든 위치별 최선 조합이 ICA 배정에서 +0.051(분리검증).
        #        다른 연구자도 독립적으로 "라벨마다 쓰는 feature 가 달라 gate 로 골라주니 좋아졌다"고 보고.
        #   방식: FiLM — 위치 질의에서 게이트를 만들어 영상 특징을 곱한다.
        #        게이트 마지막 층을 **0 초기화**해 sigmoid(0)=0.5 → 초기에는 단순 스케일(항등에 가까움).
        self.loc_gate = int(loc_gate)
        if self.loc_gate:
            _hg = max(16, int(loc_gate))
            self.gate = nn.Sequential(nn.Linear(emb, _hg), nn.LeakyReLU(inplace=True),
                                      nn.Linear(_hg, feat))
            nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
        self.drop = nn.Dropout(dropout)
        # ★ FEAT 브랜치 (2026-08-10 추가) — LocNet(cnn) 과 **동일 사양**으로 맞춘다.
        #   S3-(ad) 의 FEAT 판정은 jitter 특징 누출로 무효였고, 그때는 cnn 백본에서만 돌았다.
        #   현행 최고 설정(resenc+사전학습+aux-seg)에서 재측정하려면 여기에도 브랜치가 필요하다.
        self.fmlp = None; d = feat + emb
        if n_feat > 0:
            self.fmlp = nn.Sequential(nn.LayerNorm(n_feat), nn.Linear(n_feat, fdim), nn.LeakyReLU(),
                                      nn.Dropout(dropout), nn.Linear(fdim, fdim), nn.LeakyReLU())
            d += fdim
        # ★ 좌표 embedding (--loc-coord D) — 위치 embedding 이 순수 **범주형**이라
        #   "27 과 28 이 해부학적으로 붙어 있다" 를 모른다. 정규화 patch 좌표(−1~1) 를 MLP 로 넣는다.
        #   ⚠️ 오늘 패턴상 **입력 추가는 계속 실패**했다(FEAT 93차원 ❌ · S1/S2 확률맵 ❌×2).
        #      기대치를 낮게 잡는다.
        self.cmlp = None
        if loc_coord > 0:
            self.cmlp = nn.Sequential(nn.Linear(3, loc_coord), nn.LayerNorm(loc_coord),
                                      nn.LeakyReLU(), nn.Linear(loc_coord, loc_coord))
            d += loc_coord
        # ★ 미러 플래그 (--mirror-flag D) — "이 표본은 좌우로 뒤집힌 것" 을 **알려준다**.
        #   불변성을 강제하는 대신 모델이 미러 조건부 보정을 흡수하게 둔다.
        #   가중치는 전부 공유되므로 **좌우쌍 48/52 의 표본 2배 효과는 그대로 유지**된다.
        #   ⚠️ 추론에서는 항상 mir=0 이다(진짜 손잡이 분포). 학습에서만 1 이 나온다.
        self.mflag = None
        if int(mirror_flag) > 0:
            self.mflag = nn.Embedding(2, int(mirror_flag))
            nn.init.zeros_(self.mflag.weight)          # 0 초기화 → 초기에는 기존 모델과 동일
            d += int(mirror_flag)
        # ★ side 손실 미러 제외 (--side-nomirror) — `--loc-factor 1` 과 **같이** 써야 뜻이 있다.
        #   미러 표본은 **구간(28-way) 학습에만** 기여시키고 side embedding 은 갱신하지 않는다.
        #   구간 신원은 진짜 미러 불변(어려운 문제, 표본 2배가 필요)이고
        #   side 는 미러로 뒤집히는 양(쉬운 문제, 진짜 데이터만으로 충분)이라는 분리다.
        self.side_nomir = bool(side_nomirror)
        # ★ 케이스 내 patch 간 어텐션 (--case-attn H). 헤드 **앞**에 놓아 점수가 이웃에 의존하게 한다.
        #   ⚠️ concat 모드는 헤드 입력이 2d 가 되므로 **헤드보다 먼저** 만들어 차원을 받아야 한다.
        self.cattn = CaseAttn(d, heads=case_attn, dropout=dropout,
                              mode=attn_mode, emb_dim=emb, pos_gate=pos_gate) if case_attn > 0 else None
        dh = self.cattn.out_dim() if self.cattn is not None else d
        self.headA = make_head(dh, head_mlp, dropout)
        self.headB = make_head(dh, head_mlp, dropout)
        # ★ 거리 회귀 보조 헤드 (--dist-reg). dist_reg: 0=끔 · 1=스칼라 거리 · 3=3D 오프셋 벡터
        self.headD = nn.Linear(dh, int(dist_reg)) if dist_reg else None
        # ★ 점수 수준 경쟁 — headB **뒤**에서 이웃 점수와 비교해 보정
        self.srefine = (ScoreRefine(score_refine, sr_radius, sr_knn, sr_mono)
                        if score_refine > 0 else None)
        # ★ 보조 분할 헤드 — LocNet 과 **동일 사양**(최종 스테이지 2³ → 2회 업샘플 → 8³).
        #   ⚠️ ResEnc 는 스테이지가 6개라 최종이 2³ 로 CNN 백본(4³)보다 더 압축돼 있다.
        #      그래서 출력 격자도 8³ 이고, 학습 루프에서 타깃(16³)을 여기에 맞춰 풀링한다.
        self.segdec = None
        if aux_seg:
            self.segdec = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                nn.Conv3d(feat, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.LeakyReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                nn.Conv3d(64, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.LeakyReLU(inplace=True),
                nn.Conv3d(32, max(1, seg_ch), 1))

    def _q(self, loc, mir=None):
        """위치 질의 벡터. `--loc-factor` 면 (구간 embedding ⊕ **명시적 side**) 로 만든다.

        `side_nomir` 이고 `mir` 이 오면 **미러된 행의 side 경로만 detach** 한다 —
        순전파 값은 그대로이고 `emb_side.weight` 로 가는 기울기만 막힌다.
        """
        if self.emb is not None:
            return self.emb(loc)
        sd = self.emb_side(self.side_lut[loc])
        if self.side_nomir and mir is not None:
            m = mir.view(-1, 1).to(sd.dtype)
            sd = sd * (1.0 - m) + sd.detach() * m
        return torch.cat([self.emb_seg(self.seg_lut[loc]), sd], 1)

    def forward(self, x, loc, fv=None, case_ids=None, coord=None, mir=None):
        f = self.enc(x)[-1]                             # 가장 깊은 스테이지 (B,320,2,2,2)
        h = torch.amax(f, dim=(2, 3, 4))                # max pool (작은 병변 보존 — Classifier3D 와 동일 정책)
        _e = self._q(loc, mir)
        if self.loc_gate:                               # ★ 위치별 특징 선택 (FiLM)
            h = h * (2.0 * torch.sigmoid(self.gate(_e)))   # 0 초기화 → 초기 배율 1.0 (항등)
        h = torch.cat([h, _e], 1)
        if self.fmlp is not None:
            assert fv is not None, "n_feat>0 인데 특징 벡터가 안 들어옴 (--featdir 확인)"
            h = torch.cat([h, self.fmlp(fv)], 1)
        if self.cmlp is not None:
            assert coord is not None, "--loc-coord 인데 좌표가 안 들어옴"
            h = torch.cat([h, self.cmlp(coord)], 1)
        if self.mflag is not None:
            # 추론에서 mir 이 안 오면 **0(미러 아님)** 으로 본다 — 진짜 손잡이 분포다
            _m = (torch.zeros(len(h), dtype=torch.long, device=h.device)
                  if mir is None else mir.long().view(-1))
            h = torch.cat([h, self.mflag(_m)], 1)
        # ★ 헤드 **앞**에서 케이스 내 교환. gate 0 초기화라 초기에는 항등.
        if self.cattn is not None:
            h = self.cattn(h, case_ids)
        h = self.drop(h)
        a_, b_ = self.headA(h).squeeze(1), self.headB(h).squeeze(1)
        if self.srefine is not None:
            b_ = self.srefine(b_, case_ids, coord)      # ★ 점수를 주고받아 비교
        # 스칼라는 0~1 이라 sigmoid, 벡터는 −1~1 이라 tanh
        d_ = None
        if self.headD is not None:
            _o = self.headD(h)
            d_ = torch.tanh(_o) if _o.shape[-1] == 3 else torch.sigmoid(_o).squeeze(1)
        if self.segdec is None:
            return (a_, b_) if d_ is None else (a_, b_, None, d_)
        # ★ 추론에서는 segdec 을 돌리지 않는다 (클래스 docstring 참조)
        sg_ = (self.segdec(f).squeeze(1)                # (B,8,8,8)
               if (self.training or getattr(self, "seg_at_eval", False)) else None)
        return (a_, b_, sg_) if d_ is None else (a_, b_, sg_, d_)


def balanced_bce(logit, y, eps=1e-6):
    """양/음을 각각 자기 개수로 정규화 — 희소 타깃에서 pos_weight 튜닝 없이 균형을 잡는다."""
    ce = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
    npos = y.sum(); nneg = y.numel() - npos
    return 0.5 * (ce * y).sum() / (npos + eps) + 0.5 * (ce * (1 - y)).sum() / (nneg + eps)


def focal_tversky_pp(logit, y, alpha=0.7, beta=0.3, gamma=0.75, eps=1e-6):
    """Focal-Tversky++ — Dice 류의 과신을 억제. alpha>beta 로 FN(놓침)에 더 벌점."""
    p = torch.sigmoid(logit).flatten(1); t = y.flatten(1)
    tp = (p * t).sum(1); fp = (p * (1 - t)).sum(1); fn = ((1 - p) * t).sum(1)
    tv = (tp + eps) / (tp + alpha * fn + beta * fp + eps)
    return ((1 - tv) ** gamma).mean()


def focal_bce(logit, y, alpha=0.75, gamma=2.0, sw=None):
    """희소 양성(1.3%)용. pos_weight 대신 focal — B-8 이 pos_weight 50 에서 붕괴한 전례.

    sw: patch 별 추가 가중(선택). §VII-4 실측 —
        headB 손실의 44.9% 가 **경쟁자**(동맥류는 담았는데 라벨이 틀린 patch)에 있고
        86% 를 차지하는 쉬운 음성은 11.5% 뿐이다(검출점수<0.07 인 절반은 0.3%).
        → 쉬운 음성을 더 누르는 것은 무의미하고, **경쟁자를 올리는 것**이 남은 지렛대다."""
    p = torch.sigmoid(logit)
    ce = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    w = alpha * y + (1 - alpha) * (1 - y)
    t = w * (1 - pt).pow(gamma) * ce
    if sw is not None:
        t = t * sw
    return t.mean()


class CaseBatchSampler(torch.utils.data.Sampler):
    """★ 순위 손실용 배치 샘플러 (2026-08-10).

    순위 손실은 **같은 케이스 안에서** 정답 위치를 오답 위치보다 위로 올리는 것이 목적이다.
    기본 셔플 배치는 서로 다른 환자의 patch 가 섞여 케이스 내 쌍이 거의 안 생긴다.
    → 배치를 **G개 케이스 × K개 patch** 로 구성해 케이스 내 pos/neg 쌍을 보장한다.

    각 케이스에서 양성이 있으면 최소 1개를 반드시 포함시킨다(쌍이 0이면 손실이 0이 되므로).
    """
    def __init__(self, case_idx, YB, n_case=4, per_case=8, seed=0, pos_frac=0.25,
                 CO=None, spatial=False):
        """pos_frac: 배치 안 **headB 양성 비율 목표**.

        ⚠️ 2026-08-11 사고 — 원래 `npos = k//4` 로 하드코딩해 양성 25% 였는데,
           기본 배치(DS 의 p_fg=0.5 오버샘플)는 **50%** 다. 케이스 배치를 쓰면
           `__getitem__` 의 p_fg 가 꺼지므로(안 끄면 다른 케이스 양성으로 바꿔치기해
           케이스 묶음이 깨진다) **양성 비율이 절반으로 떨어진다.**
           실측: 기본 배치 예측/례 2.19 vs 케이스 배치 0.99 (2.2배) — 작동점이 통째로 이동.
           → 순위 손실·어텐션 arm 의 실패가 방법 탓인지 이 비율 탓인지 구분이 안 됐다.
           pos_frac 을 명시해 기본 배치와 맞출 수 있게 한다(0.5 로 주면 동일 조건).
        """
        self.by = {}
        for i, c in enumerate(case_idx):
            self.by.setdefault(int(c), []).append(i)
        self.cases = sorted(self.by)
        self.pos = {c: [i for i in v if YB[i] == 1] for c, v in self.by.items()}
        self.neg = {c: [i for i in v if YB[i] == 0] for c, v in self.by.items()}
        self.n_case, self.per_case, self.pos_frac = n_case, per_case, pos_frac
        # ★ 2026-08-12 (§VII-8) — **공간 응집 샘플링**.
        #   무작위로 8개를 뽑으면 공간적으로 붙은 patch 가 같은 배치에 거의 안 들어온다.
        #   그러면 "인접 patch 끼리 비교" 를 학습할 기회 자체가 없다(이웃 반경을 좁히면 이웃 0개).
        #   씨앗 patch 를 고르고 **그 공간 최근접** 으로 배치를 채운다.
        self.spatial = bool(spatial and CO is not None)
        self.CO = CO
        self.rng = np.random.default_rng(seed)
        self.nb = max(1, sum(len(v) for v in self.by.values()) // (n_case * per_case))

    def __len__(self): return self.nb

    def __iter__(self):
        for _ in range(self.nb):
            batch = []
            for c in self.rng.choice(self.cases, self.n_case, replace=False):
                c = int(c); P, N = self.pos[c], self.neg[c]
                k = self.per_case
                take = []
                if self.spatial:
                    # ★ 양성 오버샘플과 공간 응집은 **동시에 못 만족**한다(2026-08-12 단위테스트).
                    #   케이스 전역에서 양성 4개를 먼저 뽑으면 흩어진 양성이 응집을 깨뜨린다
                    #   (실측: spatial 켠 쪽이 오히려 더 퍼짐 0.673 vs 0.559).
                    #   → **씨앗 하나만** pos_frac 확률로 양성에서 고르고, 나머지는 순수 최근접.
                    #   그러면 배치의 국소 양성률이 "양성 주변의 실제 양성률" 이 된다(= 추론 조건).
                    pool = self.by[c]
                    seed_i = int(self.rng.choice(P)) if (P and self.rng.random() < self.pos_frac) \
                        else int(self.rng.choice(pool))
                    d = np.linalg.norm(self.CO[pool] - self.CO[seed_i], axis=1)
                    take = [int(pool[j]) for j in np.argsort(d)[:k]]   # 씨앗 포함(거리 0)
                else:
                    if P:                                      # 양성 최소 1개 보장
                        npos = min(len(P), max(1, int(round(k * self.pos_frac))))
                        take += list(self.rng.choice(P, npos, replace=False))
                    if N and len(take) < k:
                        nneg = min(len(N), k - len(take))
                        take += list(self.rng.choice(N, nneg, replace=False))
                batch += [int(i) for i in take]
            yield batch


def rank_loss_in_case(scores, yb, case_ids, margin=1.0):
    """케이스 내 pairwise margin 손실. pos 가 neg 보다 margin 이상 높아야 0.

    sum over cases, over (pos p, neg n) in that case:  max(0, margin - (s_p - s_n))
    쌍이 하나도 없으면 0 을 반환한다(배치가 전부 음성인 경우).
    """
    tot = scores.new_zeros(()); npair = 0
    for c in torch.unique(case_ids):
        m = case_ids == c
        sp = scores[m & (yb > 0.5)]; sn = scores[m & (yb < 0.5)]
        if sp.numel() == 0 or sn.numel() == 0:
            continue
        d = margin - (sp[:, None] - sn[None, :])
        tot = tot + torch.clamp(d, min=0).mean()
        npair += 1
    return tot / max(1, npair)


def rank_loss_by_loc(scores, yb, loc, case_ids, margin=1.0):
    """★ **위치별 · 케이스 간** pairwise margin (2026-08-18).

    `rank_loss_in_case` 와 무엇이 다른가 — 묶는 축이 반대다.
      · in_case : 한 **환자** 안에서 정답 **위치**를 오답 위치보다 위로   ("이 환자는 어디냐")
      · by_loc  : 한 **위치**에 대해 정답 **환자**를 오답 환자보다 위로   ("이 위치는 누구냐")

    지표(mcc_52)가 요구하는 것은 **후자**다 — 위치 L 의 MCC 는 "333명 중 누가 L 을 갖는가"를
    얼마나 잘 가리느냐이지, 한 환자 안의 위치 순서가 아니다.
    M-12 실측: 희소 위치(GT≤9)의 **양성 케이스 중앙 순위가 333명 중 22등**이고,
    남은 여유 0.5957 중 **0.4945(83%)** 가 그 33개 위치에 있다.

    ⚠️ 같은 **케이스**끼리의 쌍은 뺀다 — 그건 in_case 가 이미 보는 축이고,
       여기서 섞으면 무엇이 효과를 냈는지 갈리지 않는다.

    쌍이 하나도 없으면 0 을 반환한다.
    """
    tot = scores.new_zeros(()); ngrp = 0
    for l in torch.unique(loc):
        m = loc == l
        ip = torch.where(m & (yb > 0.5))[0]
        ineg = torch.where(m & (yb < 0.5))[0]
        if ip.numel() == 0 or ineg.numel() == 0:
            continue
        # 케이스가 다른 쌍만
        valid = case_ids[ip][:, None] != case_ids[ineg][None, :]
        if not valid.any():
            continue
        d = margin - (scores[ip][:, None] - scores[ineg][None, :])
        tot = tot + torch.clamp(d, min=0)[valid].mean()
        ngrp += 1
    return tot / max(1, ngrp)


class LocBatchSampler(torch.utils.data.Sampler):
    """★ **위치 묶음** 배치 샘플러 (2026-08-18) — `rank_loss_by_loc` 이 쌍을 갖도록.

    왜 필요한가 (실측 2026-08-18, 팩 32,335 행):
        bs  8 랜덤 셔플 → "같은 위치 · 다른 케이스" pos-neg 쌍이 있는 배치 **5.9%** · 배치당 0.06쌍
        bs 16                                                        24.6% · 0.33쌍
        bs 32                                                        61.7% · 1.31쌍
    즉 **현행 학습은 지표가 요구하는 비교를 사실상 한 번도 안 본다.**
    양성 행이 3개 이하인 위치가 10개인데, 그 위치들은 확률적으로 영원히 쌍을 못 만든다.

    구성: `n_loc` 개 위치 × `per_loc` 행 (= 위치마다 `npos` 양성 + 나머지 음성).
          음성은 **양성과 다른 케이스**에서 우선 뽑는다.
    ⚠️ 배치 크기 = n_loc × per_loc. 기본 2×4=8 로 **기존 bs 8 과 같게** 뒀다 —
       배치 크기가 바뀌면 그것 자체가 교란이 된다.
    """
    def __init__(self, L, YB, CASE, n_loc=2, per_loc=4, npos=1, seed=0, n_batch=None):
        self.rng = np.random.default_rng(seed)
        self.n_loc, self.per_loc, self.npos = int(n_loc), int(per_loc), int(npos)
        self.pos, self.neg, self.case = {}, {}, np.asarray(CASE)
        for i, (l, y) in enumerate(zip(np.asarray(L).astype(int), np.asarray(YB))):
            (self.pos if y > 0.5 else self.neg).setdefault(int(l), []).append(i)
        self.locs = [l for l in self.pos if len(self.neg.get(l, [])) > 0]
        if not self.locs:
            raise RuntimeError("양성·음성이 함께 있는 위치가 하나도 없다 — LocBatchSampler 불가")
        self.n_batch = int(n_batch) if n_batch else max(1, len(L) // (self.n_loc * self.per_loc))

    def __len__(self):
        return self.n_batch

    def __iter__(self):
        for _ in range(self.n_batch):
            b = []
            ls = self.rng.choice(self.locs, min(self.n_loc, len(self.locs)), replace=False)
            for l in ls:
                P, N = self.pos[int(l)], self.neg[int(l)]
                np_ = min(self.npos, len(P))
                take_p = list(self.rng.choice(P, np_, replace=False))
                b += take_p
                # 음성은 **양성과 다른 케이스**에서 우선
                pc = set(self.case[take_p].tolist())
                Nd = [i for i in N if self.case[i] not in pc] or N
                k = self.per_loc - np_
                b += list(self.rng.choice(Nd, k, replace=len(Nd) < k))
            yield [int(i) for i in b]


class DS(Dataset):
    """(patch, location) 쌍. p_fg 는 **head B 양성** 기준으로 오버샘플(가장 희소한 쪽).

    CASE 를 주면 __getitem__ 이 케이스 인덱스도 함께 반환한다(순위 손실용).
    ⚠️ 배치 샘플러를 쓸 때는 p_fg 오버샘플을 끈다 — 샘플러가 이미 구성을 정하기 때문."""
    def __init__(self, X, L, YA, YB, p_fg=0.5, aug=None, FV=None, SG=None, CASE=None, CO=None,
                 loc_swap=False, rows=None):
        self.X, self.L, self.YA, self.YB, self.p_fg, self.aug = X, L, YA, YB, p_fg, aug
        # ★ 2026-08-14 — `rows` 를 주면 X 는 **전체 mmap 팩**이고 i 번째 표본은 X[rows[i]] 다.
        #   작은 배열(L/YA/YB/SG/CO/CASE)은 폴드분만 모아 둔 사본이라 i 로 바로 쓴다.
        #   fancy-index 로 X 를 뽑으면 사본이 생겨 mmap 의 의미가 사라지므로 **행 단위로만** 읽는다.
        self.rows = None if rows is None else np.asarray(rows, np.int64)
        self.loc_swap = bool(loc_swap)
        self.CO = CO
        self.FV = FV                                    # (N, D) 특징 or None
        self.SG = SG                                    # (N,16,16,16) 보조 분할 타깃 or None
        self.CASE = CASE                                # (N,) 케이스 인덱스 or None
        self.posB = np.where(YB == 1)[0]

    def __len__(self): return len(self.YA)


    def __getitem__(self, i):
        if self.CASE is None and len(self.posB) and np.random.rand() < self.p_fg:
            i = int(np.random.choice(self.posB))
        x = self.X[i if self.rows is None else int(self.rows[i])].astype(np.float32)
        sg = self.SG[i].astype(np.float32) if self.SG is not None else None
        flips = ()
        if self.aug is not None:
            x, flips = self.aug(x, return_flips=True)
            if sg is not None:
                for ax in flips: sg = np.flip(sg, axis=ax)   # ★ 타깃도 같은 축으로 뒤집는다
        co = None
        if self.CO is not None:
            co = self.CO[i].copy()
            # ★ 증강이 patch 를 뒤집으면 좌표도 같이 뒤집어야 한다.
            #   안 하면 "좌우 반전된 영상 + 원래 좌표" 라는 모순된 표본이 된다
            #   (분할 타깃 sg 를 뒤집는 것과 같은 이유). 좌표는 볼륨 중심 기준 −1~1 이라 부호 반전.
            if self.aug is not None:
                for ax in flips:
                    if 0 <= ax < 3: co[ax] = -co[ax]
        fv = (torch.from_numpy(self.FV[i].astype(np.float32)) if self.FV is not None
              else torch.zeros(0, dtype=torch.float32))
        sgt = (torch.from_numpy(np.ascontiguousarray(sg)) if sg is not None
               else torch.zeros(0, dtype=torch.float32))
        cs = torch.tensor(int(self.CASE[i]) if self.CASE is not None else -1)
        cot = (torch.from_numpy(co) if co is not None else torch.zeros(0, dtype=torch.float32))
        # ★ 2026-08-13 (§VII-18) — x(좌우) 미러 시 **위치 라벨도 바꿔야** 한다.
        #   안 바꾸면 "좌측 영상 + 우측 위치 라벨" 모순 표본(전체의 ~47%). 혈관 채널·좌표·
        #   보조타깃은 이미 바꾸고 있는데 위치 라벨만 빠져 있었다.
        _L = int(self.L[i])
        if self.loc_swap and 2 in flips:
            from stage3_aug import swap_loc
            _L = swap_loc(_L)
        # ★ 2026-08-18 — **좌우 미러 여부**를 같이 낸다(`--mirror-flag` · `--side-nomirror` 용).
        #   왜: 미러 증강은 데이터를 늘리는 게 아니라 f(mirror(x),swap(L))=f(x,L) 이라는
        #      **불변성을 강제**한다. 실제 해부학은 좌우 비대칭이라 이 등식이 거짓일 수 있다.
        #      플래그를 주면 "강제" 대신 "알려주고 모델이 정하게" 할 수 있다.
        #   기존 arm 은 모델이 mir 을 안 받으므로 **동작이 완전히 동일**하다.
        _mir = 1 if (self.aug is not None and 2 in flips) else 0
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(_L),
                torch.tensor(self.YA[i]), torch.tensor(self.YB[i]), fv, sgt, cs, cot,
                torch.tensor(_mir, dtype=torch.long))


def build_labels(cid, cache, s1_dir="", feat_dir="", keep_ch=None, seg2=False):
    """patch 별 (x, loc, yA=containment, yB=자기 위치 동맥류를 담았나).

    ★ 2026-08-14 — `keep_ch` 는 **여기서** 자른다(예전엔 X 를 다 쌓은 뒤 잘랐다).
      ① 메모리: 4채널 X(45GB) 를 잡고 3채널 복사본(34GB) 을 또 만들어 피크가 79GB 였다.
      ② 정합: DATA 가 원본 채널 그대로라 `score_cases`·`net_forward_ab` 가 **앞에서부터** 잘라
         `--keep-ch 0,2,3` 같은 비-prefix 조합에서 **조용히 다른 채널**을 먹였다.
      로드 시점에 자르면 DATA·X·모델 in_ch 가 전부 같아져 두 문제가 동시에 사라진다.
    """
    z = np.load(os.path.join(cache, cid + ".npz"), allow_pickle=True)
    if len(z["y"]) == 0: return None
    x = z["x"]
    if s1_dir:
        ps = os.path.join(s1_dir, cid + ".npz")
        if not os.path.exists(ps): return None
        _s1 = np.load(ps)["s1"]
        if len(_s1) != len(x):
            raise SystemExit(f"[{cid}] s1ch 길이 불일치 {len(_s1)} != {len(x)} — 사이드카가 캐시와 안 맞는다")
        x = np.concatenate([x, _s1[:, None].astype(x.dtype)], axis=1)
    if keep_ch is not None:
        x = np.ascontiguousarray(x[:, list(keep_ch)])
    loc = np.asarray(z["loc"]).astype(np.int64); yA = np.asarray(z["y"], np.float32)
    cen = np.asarray(z["centers"], float)
    yB = np.zeros(len(yA), np.float32)
    L = PC.load_cached(cid)["location"].astype(np.int16)
    if (L > 0).any():
        for j in np.where(yA > 0)[0]:
            c = np.round(cen[j]).astype(int)
            sl = tuple(slice(max(0, c[d] - 32), min(L.shape[d], c[d] + 32)) for d in range(3))
            v = L[sl]; v = v[v > 0]
            if len(v) and int(loc[j]) in set(int(t) for t in v):
                yB[j] = 1.0
    fv = None
    if feat_dir:
        fp = os.path.join(feat_dir, cid + ".npz")
        if not os.path.exists(fp): return None
        fz = np.load(fp, allow_pickle=True); fv = np.nan_to_num(fz["f"], nan=-1.0, posinf=999., neginf=-999.)
        if len(fv) != len(yA): return None
    # ★ 보조 분할 타깃: "이 patch **의 위치** 동맥류" (headB 라벨과 동일 정의).
    #   yB=0 이면 그 위치 동맥류가 없다는 뜻이므로 **0 으로 둔다**(다른 위치 동맥류가 들어 있어도 배경).
    #   64³ 를 그대로 들면 20k patch 에 5GB 라 4배 max-pool 로 16³ 축소해 보관(82MB).
    #   ★ 2026-08-16 (B-4) — `seg2=True` 면 **2채널**로 만든다.
    #     ch0 = 내 위치 동맥류 · ch1 = **남의 위치 동맥류**
    #     왜: 지금은 모순 patch(yA=1&yB=0, 동맥류를 담은 patch 의 90.3%)의 seg 를 **전부 0 으로 버린다**.
    #        화소 수준으로 "동맥류는 여기 있다, 다만 네 것이 아니다" 를 가르칠 수 있다.
    #     부수 정정: 기존 ch0 은 `aneur=(location>0)` 이라 yB=1 patch 에 **남의 동맥류까지 내 것으로**
    #        표시하고 있었다(1.2% 규모). 2채널판은 그것도 분리한다.
    _S = 2 if seg2 else 1
    sg = np.zeros((len(yA), _S, 16, 16, 16), np.int8) if seg2 else np.zeros((len(yA), 16, 16, 16), np.int8)
    if "seg" in z.files:
        sgf = np.asarray(z["seg"]).astype(np.int8)          # 모든 동맥류
        def _pool(a):
            return a.reshape(len(a), 16, 4, 16, 4, 16, 4).max(axis=(2, 4, 6)).astype(np.int8)
        if seg2:
            hit = np.where(yA > 0)[0]
            if len(hit):
                own = np.zeros_like(sgf[hit])
                oth = np.zeros_like(sgf[hit])
                for t, j in enumerate(hit):
                    c = np.round(cen[j]).astype(int)
                    sl = tuple(slice(max(0, c[d] - 32), min(L.shape[d], c[d] + 32)) for d in range(3))
                    sub = np.zeros(sgf[j].shape, np.int16)
                    v = L[sl]
                    sub[:v.shape[0], :v.shape[1], :v.shape[2]] = v
                    own[t] = (sub == int(loc[j])).astype(np.int8)
                    oth[t] = ((sub > 0) & (sub != int(loc[j]))).astype(np.int8)
                sg[hit, 0] = _pool(own); sg[hit, 1] = _pool(oth)
        else:
            pos = np.where(yB > 0)[0]
            if len(pos):
                sg[pos] = _pool(sgf[pos])
    # ★ 2026-08-12 — patch 중심의 **정규화 좌표**(−1~1). 위치 embedding 이 순수 범주형이라
    #   "27 과 28 이 해부학적으로 붙어 있다" 를 모른다. 좌표를 주면 기하 구조가 생긴다.
    #   ⚠️ 볼륨 크기가 케이스마다 다르므로 shape 로 나눈다(L 은 위에서 이미 로드됨).
    co = (cen / np.asarray(L.shape, float) * 2.0 - 1.0).astype(np.float32)
    return x, loc, yA, yB, fv, sg, co


def load_pack(pack_dir, itr, keep_cases):
    """★ mmap 팩에서 폴드 하나를 구성한다 (§VII-25).

    반환은 기존 경로와 같은 모양이지만 **X 는 팩 전체의 memmap** 이고, 학습 표본은 `rows` 로 가리킨다.
      · 학습 rows = itr 케이스의 main 행 + 그 케이스의 jit 행 (va/inner-val 은 제외 — 오염 금지)
      · DATA[c]  = 팩의 **연속 슬라이스 뷰**(케이스 안에서는 행이 붙어 있다) → 사본이 안 생긴다
    익명 메모리는 작은 배열(라벨·seg·좌표)뿐이라 잡당 수 GiB 로 떨어진다.
    """
    import json as _json
    spec = _json.load(open(os.path.join(pack_dir, "spec.json")))
    M = np.load(os.path.join(pack_dir, "meta.npz"), allow_pickle=True)
    X = np.load(os.path.join(pack_dir, "x.npy"), mmap_mode="r")
    ids = [str(s) for s in M["case_ids"]]
    pos = {c: i for i, c in enumerate(ids)}
    ms, me, js, je = M["main_s"], M["main_e"], M["jit_s"], M["jit_e"]
    LOC, YA, YB, SG, CO = M["loc"], M["yA"], M["yB"], M["sg"], M["co"]

    use = [c for c in itr if c in pos and int(ms[pos[c]]) >= 0]
    rows = []
    for ci, c in enumerate(use):
        i = pos[c]; rows.append(np.arange(int(ms[i]), int(me[i]), dtype=np.int64))
    n_main = int(sum(len(r) for r in rows))
    case_of = [np.full(len(r), ci, np.int32) for ci, r in enumerate(rows)]
    for ci, c in enumerate(use):                       # jit 행은 main 뒤에 붙인다(기존 순서와 동일)
        i = pos[c]
        if int(js[i]) >= 0:
            rows.append(np.arange(int(js[i]), int(je[i]), dtype=np.int64))
            case_of.append(np.full(int(je[i]) - int(js[i]), ci, np.int32))
    R = np.concatenate(rows); CASE = np.concatenate(case_of)

    DATA = {}
    for c in keep_cases:
        if c not in pos or int(ms[pos[c]]) < 0: continue
        i = pos[c]; s, e = int(ms[i]), int(me[i])
        DATA[c] = (X[s:e], LOC[s:e].astype(np.int64), YA[s:e], YB[s:e], None, SG[s:e], CO[s:e])
    return (X, R, LOC[R].astype(np.int64), YA[R], YB[R], SG[R], CO[R], CASE,
            DATA, int(spec["ch"]), n_main, spec)


def load_all(ids, cache, s1_dir, nproc=12, feat_dir="", keep_ch=None, seg2=False):
    from multiprocessing import Pool
    from functools import partial
    with Pool(nproc) as p:
        out = p.map(partial(build_labels, cache=cache, s1_dir=s1_dir, feat_dir=feat_dir,
                            keep_ch=keep_ch, seg2=seg2), ids)
    keep = [(i, o) for i, o in zip(ids, out) if o is not None]
    return {i: o for i, o in keep}


def inner_mcc52(sc, DATA, G, thr):
    """inner-val 의 **조직자 52-avg MCC**. headB 점수 → 임계 초과 patch 의 위치 집합 → 원본 채점식.
    체크포인트 선택의 공식 기준(2026-08-10). 최종 평가와 동일한 지표라 대리지표 함정(§14)이 없다."""
    ids = sorted(sc)
    pred = {c: sorted({int(DATA[c][1][j]) for j in np.where(sc[c][1] > thr)[0]}) for c in ids}
    agg = evaluation_aggregation([evaluation_function(pred[c], G[c]) for c in ids])
    return float(evaluation_average(agg, False)["MCC"])


@torch.inference_mode()
def predict(net, DATA, ids, dev, bs=64):
    """⚠️ 2026-08-12 수정 — **케이스 어텐션이 있으면 추론에서도 켜야 한다.**
    이전에는 `case_ids` 를 안 넘겨 `CaseAttn.forward` 가 그대로 통과시켰다(학습 ON / 추론 OFF).
    그러면 학습한 가중치와 다른 함수로 채점하게 된다.
    ★ 추론은 **케이스 단위**로 돌므로 한 케이스의 patch 가 전부 한 덩어리다 —
      배치를 쪼개면 서로를 못 보므로 어텐션이 있으면 **케이스 전체를 한 번에** 넣는다."""
    net.eval(); out = {}
    _has_attn = net_needs_case(net)
    # ★ 2026-08-14 — DATA 는 이제 `build_labels(keep_ch=)` 로 **이미 잘려서** 들어온다.
    #   예전엔 여기서 앞자르기를 했는데 비-prefix 조합(--keep-ch 0,2,3)에서 조용히 틀렸다.
    #   불일치가 남아 있으면 죽인다.
    _want = net.enc.stem.convs[0].conv.in_channels if hasattr(net, "enc") else None
    for c in ids:
        if c not in DATA: continue
        x, loc, _yA, _yB, fv = DATA[c][:5]
        _co = DATA[c][6] if len(DATA[c]) > 6 else None
        sa, sb = [], []
        step = len(x) if _has_attn else bs      # 어텐션이면 케이스 전체를 한 배치로
        for i in range(0, len(x), step):
            _xs = x[i:i+step]
            if _want is not None and _xs.shape[1] != _want:
                raise RuntimeError(f"채널 불일치: DATA {_xs.shape[1]} vs 모델 {_want} "
                                   f"— build_labels(keep_ch=) 가 안 걸렸다")
            xb = torch.from_numpy(_xs.astype(np.float32)).to(dev)
            lb = torch.from_numpy(loc[i:i+step]).to(dev)
            fb = torch.from_numpy(fv[i:i+step].astype(np.float32)).to(dev) if fv is not None else None
            ci = torch.zeros(len(xb), dtype=torch.long, device=dev) if _has_attn else None
            cb = (torch.from_numpy(_co[i:i+step].astype(np.float32)).to(dev)
                  if (_co is not None and getattr(net, 'cmlp', None) is not None) else None)
            o_ = net(xb, lb, fb, case_ids=ci, coord=cb)
            a_, b_ = o_[0], o_[1]                  # aux_seg 일 땐 3-tuple — 추론에선 seg 무시
            sa.append(torch.sigmoid(a_).float().cpu().numpy()); sb.append(torch.sigmoid(b_).float().cpu().numpy())
        out[c] = (np.concatenate(sa), np.concatenate(sb))
    net.train(); return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="stage3_cand_cache_v2_relax_icasplit"); ap.add_argument("--s1ch", default="")
    ap.add_argument("--s1ch-posjit", default="", help="jitter 캐시용 사이드카 (기본 <s1ch>_pj)")
    ap.add_argument("--loc-factor", type=int, default=0,
                    help="★ 위치 질의를 (구간 28) × (side 3) 로 분해. 좌우쌍이 구간 벡터를 공유하고 "
                         "side 는 명시적으로 준다. Embedding(53,32) 은 정수 id 자유 lookup 이라 "
                         "'22=우측' 을 데이터로 학습해야만 알았다")
    ap.add_argument("--side-dim", type=int, default=8, help="--loc-factor 의 side embedding 차원")
    ap.add_argument("--swa-topk", type=int, default=5,
                    help="★ inner-val sel 상위 k 에폭의 **가중치 평균**(SWA/model-soup). 1=끄기. "
                         "★ 2026-08-16 부터 **기본 5** — 성능이 아니라 **에폭 선택 편향 제거**가 목적이다. "
                         "체크포인트 선택 기준(inner-val 52avg MCC)이 e2e 와 역상관(ρ=−0.400)이고 "
                         "선택 에폭 자체도 e2e 와 ρ=−0.571 이라, 에폭 하나에 걸면 arm 비교에 "
                         "'뽑기 운'(실측 +0.0220)이 섞인다. 상위 5개 평균은 그 노출을 1/5 로 줄인다. "
                         "RAM 은 k×346.8MiB (5 → 약 1.7GB · deepcopy 로 별칭 공유 보존)")
    ap.add_argument("--loc-gate", type=int, default=0,
                    help="★ 위치별 특징 게이트(FiLM). H=은닉폭, 0=끄기. 예: 64. "
                         "headB 가 단일 Linear 라 위치 항이 영상무관 상수(ρ=+0.689)인 문제를 겨냥")
    ap.add_argument("--seg2", action="store_true",
                    help="★ B-4: 보조 seg 타깃을 2채널(ch0=내 것 · ch1=남의 것)로. "
                         "지금은 모순 patch(동맥류 담은 patch 의 90.3%%)의 seg 를 전부 0 으로 버린다")
    ap.add_argument("--pack", default="", help="★ mmap 팩 디렉터리 — 익명 메모리를 잡당 ~52GiB→수GiB 로 "
                    "낮춘다(§VII-25). 지정하면 --cache/--s1ch/--posjit 는 팩 spec 과 일치해야 한다")
    ap.add_argument("--aug", action="store_true"); ap.add_argument("--headb", action="store_true",
                    help="head B 까지 멀티태스크 (없으면 head A 만 = 위치정보의 검출 기여만 격리)")
    ap.add_argument("--wb", type=float, default=1.0, help="head B 손실 가중")
    ap.add_argument("--headb-only", action="store_true",
                    help="head A 손실 제거. locB(멀티태스크)의 headA 0.7513 < locA 0.8130 → 간섭 관측됨")
    ap.add_argument("--featch", default="", help="patch 특징 캐시 디렉토리(featch_v2). MLP 브랜치로 주입")
    ap.add_argument("--aux-seg", action="store_true",
                    help="보조 분할 헤드(16³). RSNA 1위 ablation 2위 요인(−0.026). "
                         "★분류 가중치를 낮추는 게 핵심 — 그들은 seg 1.0 / 위치 0.1 / presence 0.05, "
                         "'분류 가중치를 높이면 과적합' 이라 보고. 우리 headB best ep 5 과적합과 같은 증상")
    ap.add_argument("--w-seg", type=float, default=1.0)
    ap.add_argument("--w-a", type=float, default=0.05)
    ap.add_argument("--w-b", type=float, default=0.10)
    ap.add_argument("--backbone", default="cnn", choices=["cnn", "resenc"],
                    help="cnn=Classifier3D(기존) · resenc=Stage-2 ResEnc UNet encoder")
    ap.add_argument("--pretrained", default="",
                    help="--backbone resenc 일 때 Stage-2 체크포인트 경로. 비우면 scratch(=아키텍처 대조군)")
    ap.add_argument("--freeze", type=int, default=0, help="encoder 앞 N 스테이지 동결")
    ap.add_argument("--posjit", default="", help="양성 jitter 캐시 디렉토리(예: posjit_v2). headB 양성 261→2020")
    ap.add_argument("--rank-loss", action="store_true",
                    help="★ 케이스 내 pairwise margin 순위 손실 (S3-(ag) 사후보정 실패 후 남은 정공법). "
                         "케이스 단위 배치 샘플러가 함께 켜진다")
    ap.add_argument("--w-rank", type=float, default=0.5, help="순위 손실 가중")
    ap.add_argument("--rank-margin", type=float, default=1.0)
    ap.add_argument("--rank-ncase", type=int, default=4, help="배치당 케이스 수")
    ap.add_argument("--rank-percase", type=int, default=8, help="케이스당 patch 수")
    ap.add_argument("--dropout", type=float, default=0.3,
                    help="headB 양성이 220개뿐이라 best ep 가 5/60 = 즉시 과적합 → 정칙화 강화 시험")
    ap.add_argument("--w-hardneg", type=float, default=0.0,
                    help="경쟁자(동맥류를 담았으나 라벨이 틀린 patch) 손실 가중 배수 −1. "
                         "예: 2.0 → 가중 3배. §VII-4: 손실의 44.9%% 가 여기 있고 쉬운 음성은 11.5%% 뿐")
    ap.add_argument("--dist-dim", type=int, default=1, choices=[1, 3],
                    help="거리 보조과제 출력 차원. 1=스칼라 거리(검증됨 +0.0284) · "
                         "3=3D 오프셋 벡터(방향까지). 거리만으로는 구면 위 어디든 같은 값")
    ap.add_argument("--dist-reg", type=float, default=0.0,
                    help="거리 회귀 보조과제 가중 (0=끔). §VII-4: 정답 5.9mm vs 오답 14.0mm, "
                         "단일 임계 AUC 0.785. ⚠️ 완벽히 써도 1등 46.6%% 가 상한(현재 38.2%%)")
    ap.add_argument("--score-refine", type=int, default=0, metavar="H",
                    help="★ **점수 수준 경쟁** (0=끔, 권장 16). headB 점수를 낸 뒤 같은 케이스 "
                         "이웃의 점수와 비교해 보정한다. 특징을 섞는 --case-attn 과 층위가 다르다")
    # ★★ 2026-08-13 (§VII-18·§VII-19) — **기본값을 True 로 바꿨다.**
    #   x(좌우) 미러 시 위치 라벨을 안 바꾸면 "좌측 영상 + 우측 위치 라벨" 모순 표본이 되고,
    #   학습 표본의 약 47%가 여기 해당했다. 이것은 설계 선택이 아니라 **빠진 구현**이었다.
    #   ⚠️ 성능 근거는 아니다 — dev334 OOF 에서 +0.0020(노이즈 바닥 0.0192 의 1/10, §VII-19).
    #      켜는 이유는 **정합성**이다: 학습에 거짓 신호를 남겨둘 이유가 없고, 지금은 혈관 채널이
    #      좌우를 대신 담아 무해했지만 채널 구성을 바꾸면 바로 문제가 된다.
    #   ⚠️ **이 시점 이후 기준선이 바뀐다.** 과거 arm 과 비교하려면 --no-aug-loc-swap 을 쓸 것.
    ap.add_argument("--loc-rank", dest="loc_rank", type=float, default=0.0,
                    help="★ 위치별·케이스간 순위 손실 가중 (0=끔). LocBatchSampler 를 함께 켠다")
    ap.add_argument("--lrk-nloc", dest="lrk_nloc", type=int, default=2, help="배치당 위치 수")
    ap.add_argument("--lrk-perloc", dest="lrk_perloc", type=int, default=4, help="위치당 행 수")
    ap.add_argument("--lrk-npos", dest="lrk_npos", type=int, default=1, help="위치당 양성 수")
    ap.add_argument("--lrk-margin", dest="lrk_margin", type=float, default=1.0)
    ap.add_argument("--mirror-flag", dest="mirror_flag", type=int, default=0,
                    help="좌우 미러 여부를 head 입력에 D 차원 embedding 으로 넣는다 (0=끔). "
                         "불변성 강제 대신 '알려주기'. 0 초기화라 초기에는 기존과 동일")
    ap.add_argument("--side-nomirror", dest="side_nomirror", action="store_true",
                    help="미러된 표본은 side embedding 을 갱신하지 않는다 (--loc-factor 1 과 같이 쓸 것). "
                         "구간은 진짜 미러 불변이라 표본 2배를 받고, side 는 진짜 데이터만으로 배운다")
    ap.add_argument("--p-mirror-lr", dest="p_mirror_lr", type=float, default=None,
                    help="좌우(L/R)축 미러 확률만 따로 지정. 기본 None=다른 축과 같은 0.5. "
                         "0 이면 좌우 미러를 끈다(RSNA 1위 fine 모델 방식, 미검증)")
    ap.add_argument("--aug-loc-swap", dest="aug_loc_swap", action="store_true", default=True,
                    help="x(좌우) 미러 시 위치 라벨도 좌우 교환 (기본 켜짐, §VII-18)")
    ap.add_argument("--no-aug-loc-swap", dest="aug_loc_swap", action="store_false",
                    help="위 동작을 끈다 — **과거 결과 재현 전용**. 학습 표본의 47%%가 "
                         "'좌측 영상 + 우측 위치 라벨' 모순이 된다")
    ap.add_argument("--sr-mono", action="store_true",
                    help="§VII-7b — ScoreRefine 의 **반응 방향을 구조로 강제**. "
                         "Δ = a(s−s_max) + b(s−s_mean), a,b≥0. 파라미터 2개. "
                         "반대 방향을 학습할 수 없다(MLP 판 은 실측에서 반대로 갔다, §VII-8)")
    ap.add_argument("--sr-knn", type=int, default=0, metavar="K",
                    help="§VII-8 — ScoreRefine 이웃을 **최근접 K개**로 고정. 반경과 달리 "
                         "학습(케이스당 8 patch)과 추론(74 patch)에서 이웃 수가 같아진다. 0=끔")
    ap.add_argument("--cb-spatial", action="store_true",
                    help="§VII-8 — CaseBatchSampler 를 **공간 응집**으로. 씨앗 patch 주변 "
                         "최근접으로 배치를 채운다. --sr-knn/--sr-radius 와 함께 써야 의미가 있다")
    ap.add_argument("--sr-radius", type=float, default=0.0,
                    help="--score-refine 의 이웃 반경(정규화 좌표 단위, 0=케이스 전체). "
                         "0 초과면 --loc-coord 없이도 좌표가 필요하므로 자동으로 좌표를 싣는다")
    ap.add_argument("--pos-gate", action="store_true",
                    help="어텐션 gate 를 softplus 로 **양수 제약**. diff 모드가 음수 gate 로 "
                         "residual 로 되돌아가는 것을 막는다(2026-08-12 실측)")
    ap.add_argument("--keep-ch", default="",
                    help="입력 채널 부분집합 (예: '0,1' = 영상+혈관이진, 혈관라벨 제거). "
                         "★ ablation 용 — 채널2(vessel_label/36)가 실제로 기여하는지 확인. "
                         "⚠️ 범주형 라벨을 연속값 k/36 로 넣어 합성곱이 섞으면 가짜 라벨이 생긴다는 우려")
    ap.add_argument("--loc-coord", type=int, default=0, metavar="D",
                    help="정규화 patch 좌표(−1~1)를 D 차원 MLP 로 넣는다 (0=끔, 권장 16). "
                         "위치 embedding 은 순수 범주형이라 27·28 이 이웃임을 모른다. "
                         "⚠️ 증강 뒤집기 시 좌표도 함께 뒤집는다")
    ap.add_argument("--attn-mode", default="residual",
                    choices=["residual", "concat", "diff", "locqk"],
                    help="어텐션 결합 방식. residual=기존(실패, −0.0240) · "
                         "concat=헤드가 원본/이웃을 분리해 봄 · diff=이웃 평균과의 차이 · "
                         "locqk=위치 embedding 으로만 라우팅")
    ap.add_argument("--pos-frac", type=float, default=0.25,
                    help="케이스 배치의 배치 내 headB 양성 목표 비율. ⚠️ 기본 배치(p_fg 오버샘플)는 "
                         "**0.5** 다 — 공정 비교하려면 0.5 로 줄 것 (2026-08-11 교란 요인)")
    ap.add_argument("--case-attn", type=int, default=0, metavar="HEADS",
                    help="케이스 내 patch 간 self-attention 헤드 수 (0=끔, 권장 4). "
                         "★ CaseBatchSampler 가 자동으로 켜진다 — 케이스 단위 배치가 필수. "
                         "§VII-4·VII-5: 손실만 바꾸는 접근(순위 손실)과 territory 분할이 둘 다 막혀 남은 길")
    ap.add_argument("--head-mlp", type=int, default=0,
                    help="0=기존 Linear 헤드. H>0 이면 Linear(d,H)+LN+LeakyReLU+Dropout+Linear(H,1). "
                         "가법 분해를 깨서 **영상 조건부 위치 선호**를 표현 가능하게 한다 (§VII-3)")
    ap.add_argument("--ckpt-sel", action="store_true"); ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--oof", action="store_true",
                    help="dev(train+val 334)를 환자단위 5분할해 OOF. test 83 은 전 fold 제외 (분할정책 v2)")
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--fold", type=int, default=-1, help="--oof 에서 이 fold 만 학습(-1=전부, 병렬 실행용)")
    ap.add_argument("--tag", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="같은 tag 의 중간 체크포인트가 있으면 이어받는다(optimizer 는 복원 안 됨)")
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    # ★ 거리 회귀 타깃은 aux-seg 타깃 마스크에서 유도된다 → 둘은 함께 써야 한다.
    if a.dist_reg > 0 and not a.aux_seg:
        ap.error("--dist-reg 는 --aux-seg 가 있어야 한다 (거리 타깃을 seg 마스크에서 뽑기 때문)")
    if a.dist_reg > 0 and a.backbone != "resenc":
        ap.error("--dist-reg 는 현재 resenc 백본에만 구현돼 있다")
    if a.case_attn > 0 and a.backbone != "resenc":
        ap.error("--case-attn 은 현재 resenc 백본에만 구현돼 있다")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cache = os.path.join(C.WORK_DIR, a.cache); s1d = os.path.join(C.WORK_DIR, a.s1ch) if a.s1ch else ""
    cases = D.discover_cases()
    if a.oof:
        folds = D.make_oof_folds(cases, a.nfold, C.SEED)
        fl = range(a.nfold) if a.fold < 0 else [a.fold]
        allout = {}
        for f in fl:
            tri, vai = folds[f]
            tr = [cases[i].case_id for i in tri]; va = [cases[i].case_id for i in vai]
            print(f"\n########## fold {f}: train {len(tr)} / val {len(va)}", flush=True)
            allout[f] = run_one(a, cases, tr, va, f"{a.tag}_f{f}")
        return
    tr_i, va_i, _ = D.split_indices(cases)
    tr = [cases[i].case_id for i in tr_i]; va = [cases[i].case_id for i in va_i]
    if a.smoke: tr, va = tr[:a.smoke], va[:max(4, a.smoke // 4)]
    run_one(a, cases, tr, va, a.tag)


def run_one(a, cases, tr, va, tag):
    cache = os.path.join(C.WORK_DIR, a.cache); s1d = os.path.join(C.WORK_DIR, a.s1ch) if a.s1ch else ""
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    print(f"[loc {tag}] aug={a.aug} headB={a.headb or a.headb_only} ckpt_sel={a.ckpt_sel} "
          f"· train {len(tr)} / val {len(va)}", flush=True)
    # ★ 하이퍼파라미터를 로그·결과에 남긴다 — S3-(af) 때 lr 이 어디에도 없어 사후 복원이 불가능했다.
    print(f"  hp: lr={a.lr} bs={a.bs} seed={a.seed} dropout={a.dropout} aux_seg={a.aux_seg} "
          f"w_seg={a.w_seg} w_a={a.w_a} w_b={a.w_b} posjit={a.posjit or '-'} freeze={a.freeze} "
          f"head_mlp={a.head_mlp} w_hardneg={a.w_hardneg} dist_reg={a.dist_reg} "
          f"case_attn={a.case_attn}({a.attn_mode}) dist_dim={a.dist_dim} pos_frac={a.pos_frac} "
          f"loc_coord={a.loc_coord} score_refine={a.score_refine}(r{a.sr_radius},k{a.sr_knn},mono{int(a.sr_mono)}) "
          f"pos_gate={a.pos_gate} cb_spatial={a.cb_spatial} aug_loc_swap={a.aug_loc_swap} "
          f"loc_factor={a.loc_factor}(side_dim={a.side_dim}) loc_gate={a.loc_gate} swa_topk={a.swa_topk} p_mirror_lr={a.p_mirror_lr} "
          f"mirror_flag={a.mirror_flag} side_nomirror={a.side_nomirror} "
          f"loc_rank={a.loc_rank}(nloc={a.lrk_nloc},perloc={a.lrk_perloc},npos={a.lrk_npos},m={a.lrk_margin})",
          flush=True)

    from stage3_train_v3 import inner_split
    itr, ival = (inner_split(cases, tr, a.inner_val, a.seed) if a.ckpt_sel else (tr, []))
    # ★ 2026-08-14 — 채널 부분집합은 **로드 시점에** 적용한다(메모리 피크 + 비-prefix 조합 오정합).
    _kc = [int(t) for t in a.keep_ch.split(",")] if a.keep_ch else None
    if _kc is not None:
        print(f"  ★ 입력 채널 부분집합 {_kc} (로드 시점 적용)", flush=True)

    # ══ mmap 팩 경로 (§VII-25) — anon 을 잡당 ~52GiB → 수 GiB 로 낮춘다
    _PACK = None
    if a.pack:
        _pd = os.path.join(C.WORK_DIR, a.pack)
        (XMM, ROWS, L, YA, YB, SG, CO, CASE, DATA, in_ch, _nmain, _spec) = load_pack(
            _pd, itr, set(va) | set(ival))
        if a.featch:
            raise SystemExit("--pack 은 --featch(93차원 특징) 와 함께 못 쓴다 — 팩에 f 가 없다")
        if a.seg2:
            raise SystemExit("--pack 은 --seg2 와 함께 못 쓴다 — 팩 meta 의 sg 가 1채널이다. "
                             "--seg2 는 팩 없이(캐시 직접 로드) 돌려라")
        _PACK = _pd
        X = XMM                                    # 전체 팩 memmap. 표본은 ROWS 로 가리킨다
        if not a.aux_seg: SG = None
        _need_co = bool(a.loc_coord) or a.cb_spatial or (
            a.score_refine > 0 and (a.sr_radius > 0 or a.sr_knn > 0))
        if not _need_co: CO = None
        FV = None; nfeat = 0; n0 = int(YB[:_nmain].sum())
        use = [c for c in itr]                     # CASE 인덱스는 load_pack 이 이 순서로 매겼다
        print(f"  ★ mmap 팩 {a.pack} · {_spec['n']} 행 중 학습 {len(ROWS)} "
              f"(main {_nmain} + jit {len(ROWS)-_nmain}) · val/inner-val {len(DATA)} 케이스 "
              f"[{time.time()-t0:.0f}s]", flush=True)
        if _spec.get("keep_ch") != (a.keep_ch or ""):
            raise SystemExit(f"팩 keep_ch '{_spec.get('keep_ch')}' != 인자 '{a.keep_ch}'")
        if _spec.get("s1ch") != (a.s1ch or ""):
            raise SystemExit(f"팩 s1ch '{_spec.get('s1ch')}' != 인자 '{a.s1ch}'")
        print(f"  train patch {len(YB)} · headA 양성 {int(YA.sum())} ({100*YA.mean():.1f}%) · "
              f"★headB 양성 {int(YB.sum())} ({100*YB.mean():.2f}%)"
              f"  [jitter +{int(YB.sum())-n0}] · in_ch {in_ch}", flush=True)
    else:
        DATA = load_all(tr + va, cache, s1d, nproc=min(12, a.workers + 4),
                        feat_dir=(os.path.join(C.WORK_DIR, a.featch) if a.featch else ""),
                        keep_ch=_kc, seg2=a.seg2)
        print(f"  캐시+라벨 {len(DATA)} 케이스 [{time.time()-t0:.0f}s] · 학습 {len(itr)} / inner-val {len(ival)}", flush=True)

        use = [c for c in itr if c in DATA]
        n = sum(len(DATA[c][2]) for c in use); shp = DATA[use[0]][0].shape[1:]
        nfeat = DATA[use[0]][4].shape[1] if DATA[use[0]][4] is not None else 0
        X = np.empty((n,) + shp, DATA[use[0]][0].dtype); L = np.empty(n, np.int64)
        SG = (np.empty((n, 2, 16, 16, 16), np.int8) if a.seg2 else np.empty((n, 16, 16, 16), np.int8)) if a.aux_seg else None
        YA = np.empty(n, np.float32); YB = np.empty(n, np.float32)
        FV = np.empty((n, nfeat), np.float32) if nfeat else None
        CASE = np.empty(n, np.int32)                       # ★ 순위 손실용 케이스 인덱스
        _need_co = bool(a.loc_coord) or a.cb_spatial or (
            a.score_refine > 0 and (a.sr_radius > 0 or a.sr_knn > 0))
        CO = np.empty((n, 3), np.float32) if _need_co else None      # ★ 정규화 patch 좌표
        o = 0; keep = set(va) | set(ival); import gc
        for ci, c in enumerate(use):
            x, l, ya, yb, fv, sg, co = DATA[c]; m = len(ya)
            X[o:o+m] = x; L[o:o+m] = l; YA[o:o+m] = ya; YB[o:o+m] = yb; CASE[o:o+m] = ci
            if SG is not None: SG[o:o+m] = sg
            if FV is not None: FV[o:o+m] = fv
            if CO is not None: CO[o:o+m] = co
            o += m
            if c not in keep: del DATA[c]
        gc.collect()
        in_ch = X.shape[1]          # ★ keep_ch 는 build_labels 에서 이미 적용됨(위 참조)
        n0 = int(YB.sum())
        # ★ #1: 양성 jitter 캐시를 **학습 케이스에 한해** 덧붙인다(inner-val/val 오염 금지).
        if a.posjit:
            pj = os.path.join(C.WORK_DIR, a.posjit)
            # ★ 2026-08-14 — --s1ch 를 쓰면 jitter 캐시에도 **같은 사이드카**를 붙여야 한다.
            #   jitter 는 중심을 흔든 patch 라 territory crop 도 흔든 중심에서 다시 떠야 한다.
            #   안 붙이면 채널 개수만 맞고 **의미가 다른 채널**이 섞인다 → 명시적으로 요구하고 죽인다.
            pjs1 = ""
            if s1d:
                pjs1 = os.path.join(C.WORK_DIR, a.s1ch_posjit or (a.s1ch + "_pj"))
                if not os.path.isdir(pjs1):
                    raise SystemExit(
                        f"--s1ch 와 --posjit 을 같이 쓰려면 jitter 용 사이드카가 필요하다: {pjs1} 없음\n"
                        f"  생성: python experiments/stage3/build_territory_channel.py "
                        f"--posjit {a.posjit} --out {os.path.basename(pjs1)}")
            xs, ls, yas, ybs, fvs, sgs, cos = [], [], [], [], [], [], []
            _pjcase = []
            skip = set(va) | set(ival)
            for c in use:
                if c in skip: continue
                f = os.path.join(pj, c + ".npz")
                if not os.path.exists(f): continue
                zz = np.load(f)
                xj = zz["x"]
                if pjs1:
                    p2 = os.path.join(pjs1, c + ".npz")
                    if not os.path.exists(p2):
                        raise SystemExit(f"posjit 사이드카 누락: {p2}")
                    _s1j = np.load(p2)["s1"]
                    if len(_s1j) != len(xj):
                        raise SystemExit(f"[{c}] posjit 사이드카 길이 불일치 {len(_s1j)} != {len(xj)}")
                    xj = np.concatenate([xj, _s1j[:, None].astype(xj.dtype)], axis=1)
                if _kc is not None: xj = np.ascontiguousarray(xj[:, _kc])
                if xj.shape[1] != in_ch:                      # S1 채널을 쓸 땐 jitter 캐시도 맞춰야 함
                    raise SystemExit(f"posjit 채널 불일치 {xj.shape[1]} != {in_ch} — --s1ch 와 함께 쓰려면 재생성 필요")
                xs.append(xj); ls.append(zz["loc"].astype(np.int64))
                yas.append(zz["yA"]); ybs.append(zz["yB"])
                if CO is not None:
                    # ★ jitter 는 중심을 흔든 것이므로 **흔든 좌표**를 써야 한다.
                    #   원본 좌표를 복사하거나 0 으로 채우면 §V-7 FEAT 누출과 같은 사고가 된다
                    #   (jitter 가 headB 양성의 89% 라 "특정 좌표 ⇒ 양성" 을 암기함).
                    if "centers" not in zz.files:
                        raise SystemExit(f"posjit 캐시에 centers 없음: {a.posjit} — --loc-coord 사용 불가")
                    _shp = np.asarray(PC.load_cached(c)["location"].shape, float)
                    cos.append((np.asarray(zz["centers"], np.float32) / _shp * 2.0 - 1.0).astype(np.float32))
                _pjcase.append(np.full(len(xj), use.index(c) if c in use else -1, np.int32))
                if SG is not None:
                    if "seg" not in zz.files:
                        raise SystemExit(f"posjit 캐시에 seg 없음: {a.posjit}. "
                                         f"`build_posjit.py` 최신본으로 재생성할 것(위치별 분할 타깃 필요)")
                    sj = np.asarray(zz["seg"]).astype(np.int8)          # (N,64,64,64) 위치 L 의 동맥류만
                    _p = sj.reshape(len(sj), 16, 4, 16, 4, 16, 4).max(axis=(2, 4, 6)).astype(np.int8)
                    if a.seg2:
                        # ★ jitter 캐시의 seg 는 **위치 L 의 동맥류만** 담고 있다(양성 patch 를 흔든 것).
                        #   따라서 ch0=그대로 · ch1(남의 것)=0 이 정의상 맞다.
                        _p = np.stack([_p, np.zeros_like(_p)], axis=1)
                    sgs.append(_p)
                if FV is not None:
                    # ★ jitter 특징은 **흔든 중심에서 재계산된 것**이어야 한다 (`build_posjit --feats`).
                    #   과거 두 방식 모두 사고였다:
                    #     0 채우기      → "특징 전부 0 ⇒ 양성" 학습 (jitter 가 headB 양성의 89%)
                    #     원본 특징 복사 → 한 (case,loc) 의 jitter 8.8행이 **동일 93차원 벡터**를 공유해
                    #                      사실상 양성 그룹 고유 키가 됨 → MLP 가 암기 (S3-(ad): 학습 loss
                    #                      최저 0.2009 인데 val AUC 최저 0.8237)
                    if "f" not in zz.files:
                        raise SystemExit(f"posjit 캐시에 특징(f) 없음: {a.posjit}. "
                                         f"`build_posjit.py --feats` 로 재생성할 것 (원본 복사 금지)")
                    fj = np.nan_to_num(zz["f"], nan=-1.0, posinf=999., neginf=-999.).astype(np.float32)
                    if fj.shape[1] != nfeat:
                        raise SystemExit(f"posjit 특징 차원 불일치 {fj.shape[1]} != {nfeat}")
                    fvs.append(fj)
            if xs:
                X = np.concatenate([X] + xs); L = np.concatenate([L] + ls)
                YA = np.concatenate([YA] + yas); YB = np.concatenate([YB] + ybs)
                if SG is not None: SG = np.concatenate([SG] + sgs)
                if FV is not None: FV = np.concatenate([FV] + fvs)
                CASE = np.concatenate([CASE] + _pjcase)     # ★ jitter patch 도 원 케이스에 귀속
                if CO is not None: CO = np.concatenate([CO] + cos)
                del xs, ls, yas, ybs, fvs, sgs, cos, _pjcase; gc.collect()
        print(f"  train patch {len(YB)} · headA 양성 {int(YA.sum())} ({100*YA.mean():.1f}%) · "
              f"★headB 양성 {int(YB.sum())} ({100*YB.mean():.2f}%)" +
              (f"  [jitter +{int(YB.sum())-n0}]" if a.posjit else "") + f" · in_ch {in_ch}", flush=True)

    # ★ --keep-ch 로 채널을 줄이면 **라벨 채널(원본 2번)의 새 인덱스**를 다시 계산해야 한다.
    #   안 하면 좌우 미러 시 라벨 스왑이 엉뚱한 채널에 걸리거나 빠진다.
    _kc_list = [int(t) for t in a.keep_ch.split(",")] if a.keep_ch else [0, 1, 2]
    _lab = tuple(_kc_list.index(2) for _ in (0,) if 2 in _kc_list)   # 원본 ch2 의 새 위치 (없으면 빈 튜플)
    if a.aug:
        print(f"  증강 label_ch={_lab}" + ("  (라벨 채널 없음 — 좌우 스왑 생략)" if not _lab else ""), flush=True)
    aug = PatchAug(img_ch=0, label_ch=_lab, p_mirror_lr=a.p_mirror_lr) if a.aug else None
    nf = FV.shape[1] if FV is not None else 0
    if a.backbone == "resenc":
        net = LocNetResEnc(in_ch=in_ch, dropout=a.dropout, pretrained=a.pretrained,
                           freeze=a.freeze, aux_seg=a.aux_seg, n_feat=nf,
                           head_mlp=a.head_mlp, dist_reg=a.dist_dim if a.dist_reg > 0 else 0,
                           mirror_flag=a.mirror_flag, side_nomirror=a.side_nomirror,
                           loc_factor=a.loc_factor, side_dim=a.side_dim, seg_ch=(2 if a.seg2 else 1),
                           loc_gate=a.loc_gate,
                           case_attn=a.case_attn, attn_mode=a.attn_mode,
                           loc_coord=a.loc_coord, pos_gate=a.pos_gate,
                           score_refine=a.score_refine, sr_radius=a.sr_radius,
                           sr_knn=a.sr_knn, sr_mono=a.sr_mono).to(dev)
    else:
        net = LocNet(in_ch=in_ch, dropout=a.dropout, n_feat=nf, aux_seg=a.aux_seg,
                     head_mlp=a.head_mlp).to(dev)
    print(f"  백본 {a.backbone} · 파라미터 {sum(q.numel() for q in net.parameters())/1e6:.1f}M"
          f"{' · 사전학습 O' if a.pretrained else ' · scratch'}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    # ★ 순위 손실 **또는** 케이스 어텐션이면 케이스 단위 배치가 필수
    #   (어텐션은 같은 케이스 patch 가 한 배치에 모여야 서로를 볼 수 있다)
    if a.loc_rank > 0:
        # ★ 위치 묶음 배치 — 지표가 요구하는 "같은 위치 · 다른 케이스" 쌍을 보장한다
        _ds = DS(X, L, YA, YB, aug=aug, FV=FV, SG=SG, CASE=CASE, CO=CO, loc_swap=a.aug_loc_swap,
                 rows=(ROWS if _PACK else None))
        _bs = LocBatchSampler(L, YB, CASE, a.lrk_nloc, a.lrk_perloc, a.lrk_npos, seed=a.seed)
        dl = DataLoader(_ds, batch_sampler=_bs, num_workers=a.workers,
                        persistent_workers=a.workers > 0)
        print(f"  ★ 위치 묶음 배치 ON — {a.lrk_nloc}위치 × {a.lrk_perloc}행 "
              f"(양성 {a.lrk_npos}/위치) = bs {a.lrk_nloc*a.lrk_perloc} · 배치 {len(_bs)}개/ep · "
              f"쌍 가능 위치 {len(_bs.locs)}종 · 순위손실 w {a.loc_rank} margin {a.lrk_margin}",
              flush=True)
    elif a.rank_loss or a.case_attn > 0 or a.score_refine > 0:
        _ds = DS(X, L, YA, YB, aug=aug, FV=FV, SG=SG, CASE=CASE, CO=CO, loc_swap=a.aug_loc_swap,
                 rows=(ROWS if _PACK else None))
        _bs = CaseBatchSampler(CASE, YB, a.rank_ncase, a.rank_percase, seed=a.seed,
                               pos_frac=a.pos_frac, CO=CO, spatial=a.cb_spatial)
        dl = DataLoader(_ds, batch_sampler=_bs, num_workers=a.workers,
                        persistent_workers=a.workers > 0)
        _why = " + ".join(([f"순위 손실(w {a.w_rank}, margin {a.rank_margin})"] if a.rank_loss else [])
                          + ([f"케이스 어텐션(heads {a.case_attn})"] if a.case_attn > 0 else [])
                          + ([f"점수 경쟁(h {a.score_refine}, r {a.sr_radius}, k {a.sr_knn})"] if a.score_refine > 0 else [])
                          + (["공간 응집"] if a.cb_spatial else []))
        print(f"  ★ 케이스 단위 배치 ON [{_why}] — {a.rank_ncase}케이스 × {a.rank_percase}patch = "
              f"{a.rank_ncase*a.rank_percase} · 배치 {len(_bs)}개/ep · 양성목표 {a.pos_frac:.0%}", flush=True)
    else:
        dl = DataLoader(DS(X, L, YA, YB, aug=aug, FV=FV, SG=SG, CO=CO, loc_swap=a.aug_loc_swap,
                           rows=(ROWS if _PACK else None)), batch_size=a.bs, shuffle=True,
                        num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    pwA = torch.tensor([min(50.0, (YA == 0).sum() / max(1, (YA == 1).sum()))], device=dev)
    scaler = torch.amp.GradScaler("cuda"); n_skip = 0
    best = dict(m=-1, ep=-1, state=None); hist = []; _pool = []
    # ★ 2026-08-14 — 중간 저장 경로는 **최종 저장 경로와 같다**(:1292). 끝까지 돌면 덮어쓰이고,
    #   중간에 죽어도 그 시점의 best 가 남는다. 재개는 --resume 으로 이어받는다.
    _CKPT_PATH = os.path.join(C.WORK_DIR, f"models_stage3loc{tag}.pth")
    _ep0 = 0
    if a.resume and os.path.exists(_CKPT_PATH):
        _mp = _CKPT_PATH + ".meta.json"
        _meta = json.load(open(_mp)) if os.path.exists(_mp) else {}
        _sd = torch.load(_CKPT_PATH, map_location="cpu")
        net.load_state_dict(_sd)                       # opt 는 같은 텐서를 참조하므로 그대로 유효
        best = dict(m=float(_meta.get("m", -1)), ep=int(_meta.get("ep", 0)),
                    state={kk: v.detach().cpu().clone() for kk, v in _sd.items()})
        hist = _meta.get("hist", [])
        _ep0 = int(_meta.get("last_ep", best["ep"]))
        for _ in range(_ep0): sch.step()               # ★ 코사인 스케줄을 그만큼 진행시킨다
        print(f"  ★ 재개: ep {_ep0} 까지 완료 · best ep {best['ep']} (m {best['m']:.4f}) · "
              f"남은 {a.epochs-_ep0} 에폭 · lr {sch.get_last_lr()[0]:.2e}\n"
              f"    ⚠️ optimizer 모멘텀은 복원되지 않는다(근사 재개) — 처음부터 돌린 것과 완전 동일하지 않다",
              flush=True)
    GT_ALL = {c.case_id: [int(l) for l in c.aneurysm_locations] for c in cases}   # ckpt 선택용
    net.train()
    for ep in range(_ep0, a.epochs):
        tot = k = 0
        for x, l, ya, yb, fv, sg, cs, co, mr in dl:
            x, l, ya, yb = x.to(dev), l.to(dev), ya.to(dev), yb.to(dev)
            cs = cs.to(dev)
            fv = fv.to(dev) if fv.numel() else None
            co = co.to(dev) if co.numel() else None
            # ★ 미러 플래그는 **쓰는 arm 에만** 넘긴다. None 이면 모델 경로가 기존과 완전히 동일하다.
            mr = mr.to(dev) if (a.mirror_flag > 0 or a.side_nomirror) else None
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                out = net(x, l, fv, case_ids=cs if (a.case_attn > 0 or a.score_refine > 0) else None,
                          coord=co, mir=mr)
                la, lb = out[0], out[1]
                if a.aux_seg:
                    # ★ RSNA 1위 가중치 철학: **분할이 주(1.0), 분류는 보조(0.1/0.05)**.
                    #   "분류 가중치를 높이면 과적합" — 우리 headB best ep 5 과적합과 같은 증상이라 그대로 따른다.
                    sg = sg.to(dev)
                    # ★ 2026-08-16 — sg 는 1채널이면 (B,16,16,16), --seg2 면 (B,2,16,16,16) 이다.
                    #   max_pool3d 는 (N,C,D,H,W) 5D 를 받는다. 예전 코드는 4D 를 가정하고
                    #   unsqueeze(1) 로 채널을 만들었는데, 2채널이면 이미 5D 라 6D 가 되어 죽는다.
                    if sg.dim() == 4: sg = sg.unsqueeze(1)          # (B,16³) → (B,1,16³)
                    if out[2].shape[-1] != sg.shape[-1]:            # ResEnc 8³ vs 타깃 16³
                        r_ = sg.shape[-1] // out[2].shape[-1]
                        sg = nn.functional.max_pool3d(sg.float(), r_)
                    if out[2].dim() == 4: out2 = out[2].unsqueeze(1)
                    else: out2 = out[2]
                    assert out2.shape[1] == sg.shape[1], f"seg 채널 불일치 {out2.shape} vs {sg.shape}"
                    loss = a.w_seg * (balanced_bce(out2.float(), sg) + focal_tversky_pp(out2.float(), sg))
                    loss = loss + a.w_a * nn.functional.binary_cross_entropy_with_logits(la, ya, pos_weight=pwA)
                    # ★ 경쟁자 가중 — yA=1 ∧ yB=0 인 patch 의 headB 손실 가중을 조절한다.
                    #   w_hardneg > 0 : **올린다** (§VII-4, 손실의 44.9% 가 여기)
                    #   w_hardneg < 0 : **내린다** (B-1, 2026-08-16). −0.7 → 가중 0.3배.
                    #     왜: 동맥류를 담은 patch 의 90.3% 가 "네 것 아님" 라벨이고,
                    #        서로 다른 표본으로 세면 양성 271 : 모순 2,498 = **1 : 9.2** 다.
                    #        오버샘플링은 빈도만 맞추지 **다양성**을 못 맞춘다.
                    #     ⚠️ 완전 제외(−1.0)는 금지 — headA 가 "여기 동맥류 있다"를 따로 배우므로
                    #        (A=1,B=0)은 노이즈가 아니라 **진짜 판별 과제**다.
                    _sw = None
                    if a.w_hardneg != 0:
                        _m = ((ya > 0.5) & (yb < 0.5)).float()
                        _sw = 1.0 + max(a.w_hardneg, -0.95) * _m
                    loss = loss + a.w_b * focal_bce(lb.float(), yb, sw=_sw)
                    # ★ 거리 회귀 보조과제
                    if a.dist_reg > 0 and len(out) > 3 and out[3] is not None:
                        loss = loss + dist_reg_loss(out[3].float(), sg, a.dist_reg)
                elif a.headb_only:
                    loss = a.wb * focal_bce(lb.float(), yb)          # head A 손실 제거(간섭 차단)
                else:
                    loss = nn.functional.binary_cross_entropy_with_logits(la, ya, pos_weight=pwA)
                    if a.headb: loss = loss + a.wb * focal_bce(lb.float(), yb)
                # ★ 순위 손실 — 케이스 내에서 정답 위치를 오답 위치보다 margin 이상 위로.
                #   §V-8 에서 사후 보정(zscore/rank/prior)이 전부 실패했고, 그때 결론이
                #   "순위 오류는 척도가 아니라 점수 자체의 문제 → 학습에서 고쳐야 한다" 였다.
                if a.rank_loss:
                    loss = loss + a.w_rank * rank_loss_in_case(lb.float(), yb, cs, a.rank_margin)
                if a.loc_rank > 0:
                    loss = loss + a.loc_rank * rank_loss_by_loc(lb.float(), yb, l, cs, a.lrk_margin)
            if not torch.isfinite(loss): n_skip += 1; continue
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 12.0)
            scaler.step(opt); scaler.update(); tot += float(loss.detach()); k += 1
        sch.step()
        msg = f"    ep {ep+1}/{a.epochs} loss {tot/max(1,k):.4f}" + (f" (skip {n_skip})" if n_skip else "")
        if ival and ((ep + 1) % a.eval_every == 0 or ep == a.epochs - 1):
            sc = predict(net, DATA, ival, dev)
            SA = np.concatenate([sc[c][0] for c in sc]); SB = np.concatenate([sc[c][1] for c in sc])
            YAv = np.concatenate([DATA[c][2] for c in sc]); YBv = np.concatenate([DATA[c][3] for c in sc])
            aA = auc(SA, YAv); aB = auc(SB, YBv) if YBv.sum() else float("nan")
            # ★ 선택 기준 = inner-val 의 **조직자 52-avg MCC** (2026-08-10 확정, 사용자 지시).
            #   이전에는 headB AUC 를 썼는데, S3-(x)/§14 에서 patch AUC 와 e2e 의 순위상관이 −0.486 —
            #   AUC 를 올린 arm 이 배포에서 최악이었다. 대리지표로 고르면 안 된다.
            #   headB 가 없는 arm(headA 전용)은 위치 예측을 만들 수 없으므로 AUC 로 폴백한다.
            if (a.headb or a.headb_only) and YBv.sum():
                m = max(inner_mcc52(sc, DATA, GT_ALL, t) for t in (0.3, 0.5, 0.7))
                sel = f"MCC52 {m:.4f}"
            else:
                m, sel = aA, f"AUC {aA:.4f}"
            hist.append(dict(ep=ep + 1, aucA=round(float(aA), 4), aucB=round(float(aB), 4),
                             sel_metric=round(float(m), 4)))
            msg += f" · inner A {aA:.4f}" + (f" B {aB:.4f}" if (a.headb or a.headb_only) else "") + f" · sel {sel}"
            # ★ 2026-08-16 (④ SWA) — 상위 k 에폭의 **가중치를 평균**한다.
            #   왜: 우리 시드/폴드 분산이 크다(폴드 0.17~0.25, aux-seg 의 주효과가 sd 3.6배 안정화).
            #      가중치 평균은 정확히 그 분산을 줄인다. 다른 연구자도 "120ep 중 상위 5개 평균으로
            #      유의미 향상"을 독립 보고. 실측상 우리 상위 5 에폭은 10~45 에 퍼져 있어
            #      같은 학습 궤적(같은 손실 분지) 안이라 SWA 조건을 만족한다.
            if a.ckpt_sel and (m > best["m"] or a.swa_topk > 1):
                # ★ 2026-08-16 — `.clone()` 은 별칭을 끊는다. nnU-Net ResEnc 는 같은 텐서를
                #   `convs.N.conv.weight` 와 `all_modules.N.weight` 로 **두 번 등록**하므로
                #   clone 하면 스토리지가 346.8 → 691.3 MiB 로 2배가 된다.
                #   `deepcopy` 는 memo 로 공유를 보존한다(값 동일 검증됨) → state 당 344.5 MiB 절감.
                _st = copy.deepcopy({kk: v.detach().cpu() for kk, v in net.state_dict().items()})
                if a.swa_topk > 1:
                    _pool.append((float(m), ep + 1, _st))
                    _pool.sort(key=lambda z: -z[0]); del _pool[a.swa_topk:]
                if m > best["m"]:
                    best = dict(m=float(m), ep=ep + 1, state=_st)
                    msg += "  ★best"
                # ★★★ 2026-08-14 — best 를 **즉시 디스크에** 쓴다.
                #   그전에는 학습 **종료 시에만** 저장해서, 중간에 죽으면 전손이었다.
                #   실제로 f0 이 ep20/60(best 0.1444)까지 갔는데 체크포인트 0개로 날아갔다(함정 42).
                #   원자적 교체(tmp → rename)로 쓰는 도중 죽어도 파일이 깨지지 않게 한다.
                try:
                    _tmp = _CKPT_PATH + ".tmp"
                    torch.save(best["state"], _tmp); os.replace(_tmp, _CKPT_PATH)
                    json.dump(dict(ep=best["ep"], m=best["m"], last_ep=ep + 1, hist=hist),
                              open(_CKPT_PATH + ".meta.json", "w"))
                except Exception as _e:
                    print(f"    ⚠️ 중간 체크포인트 저장 실패: {type(_e).__name__} {_e}", flush=True)
        if (ep + 1) % 5 == 0 or ep == 0 or "best" in msg: print(msg + f" [{time.time()-t0:.0f}s]", flush=True)
    if a.ckpt_sel and a.swa_topk > 1 and len(_pool) >= 2:
        # 상위 k 가중치 평균. BN/IN 통계 버퍼(정수·러닝값)는 평균하지 않고 best 것을 쓴다.
        ks = [z[1] for z in _pool]; ms = [round(z[0], 4) for z in _pool]
        avg = {}
        for kk in _pool[0][2]:
            vs = [z[2][kk] for z in _pool]
            avg[kk] = (torch.stack([v.float() for v in vs]).mean(0).to(vs[0].dtype)
                       if vs[0].is_floating_point() else vs[0])
        net.load_state_dict(avg)
        print(f"  ★ SWA: 상위 {len(_pool)} 에폭 {sorted(ks)} 가중치 평균 (sel {ms})", flush=True)
        best = dict(m=best["m"], ep=f"swa{sorted(ks)}", state=avg)
    elif a.ckpt_sel and best["state"] is not None:
        net.load_state_dict(best["state"]); print(f"  ★ 체크포인트: ep {best['ep']} ({best['m']:.4f})", flush=True)

    # ★★ 2026-08-16 — **임계를 inner-val 에서 사전에 고른다** (§VII-40)
    #
    #   왜: 임계는 우리가 고르는 파라미터다. val 을 보고 고르면 val 점수가 부풀려진다.
    #       실측(f0 arm 8개) — 임계 4개 중 val 최댓값을 고르면 사전지정 대비
    #       **평균 +0.0198 · 최대 +0.0452** 부풀려진다. 노이즈 바닥(1/52=0.0192)과 같은 크기다.
    #       그리고 최적 임계가 arm 마다 제각각이라(0.3:3 · 0.5:2 · 0.7:2 · 0.9:1)
    #       "이 데이터셋에 맞는 임계" 가 아니라 **노이즈가 임계를 고르고 있었다**.
    #
    #   inner-val 은 train 에서 떼어낸 조각이고 보고에 안 쓴다. 체크포인트 선택을 이미 거기서
    #   하고 있으므로 임계도 같은 자리로 옮기면 **val 이 깨끗한 홀드아웃으로 남는다.**
    #
    #   ⚠️ 이 값은 사전지정 0.7 을 **대체하지 않는다.** 셋을 나란히 보고한다
    #      (사전지정 / inner-val 선택 / val 최댓값). 섞어 읽으면 안 된다.
    THR_GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    inner_thr, inner_curve = None, {}
    if a.ckpt_sel and ival and (a.headb or a.headb_only):
        try:
            _sciv = predict(net, DATA, ival, dev)
            if sum(int(DATA[c][3].sum()) for c in _sciv) > 0:
                inner_curve = {t: round(inner_mcc52(_sciv, DATA, GT_ALL, t), 4) for t in THR_GRID}
                inner_thr = max(inner_curve, key=inner_curve.get)
                print(f"  ★ inner-val 임계 선택: thr {inner_thr} "
                      f"(inner 52-MCC {inner_curve[inner_thr]:.4f}) · 곡선 {inner_curve}", flush=True)
            else:
                print("  ⚠️ inner-val 에 headB 양성이 없어 임계 선택 생략", flush=True)
            del _sciv
        except Exception as _e:
            print(f"  ⚠️ inner-val 임계 선택 실패: {type(_e).__name__} {_e}", flush=True)

    # ---- val42 채점
    sc = predict(net, DATA, va, dev)
    SA = np.concatenate([sc[c][0] for c in sc]); SB = np.concatenate([sc[c][1] for c in sc])
    YAv = np.concatenate([DATA[c][2] for c in sc]); YBv = np.concatenate([DATA[c][3] for c in sc])
    out = dict(tag=tag, backbone=a.backbone, pretrained=bool(a.pretrained), aug=a.aug, headb=a.headb, n_skip=n_skip, epochs=a.epochs, best=best["ep"], hist=hist,
               hp=dict(lr=a.lr, bs=a.bs, seed=a.seed, dropout=a.dropout, aux_seg=a.aux_seg,
                       w_seg=a.w_seg, w_a=a.w_a, w_b=a.w_b, posjit=a.posjit, freeze=a.freeze,
                       head_mlp=a.head_mlp, w_hardneg=a.w_hardneg, dist_reg=a.dist_reg,
                       case_attn=a.case_attn, attn_mode=a.attn_mode, pos_frac=a.pos_frac, dist_dim=a.dist_dim,
                       loc_coord=a.loc_coord,
                       rank_loss=a.rank_loss, w_rank=a.w_rank,
                       cache=a.cache, pretrained_path=a.pretrained),
               headA=dict(auc=round(auc(SA, YAv), 4), thr0p5=prat(SA, YAv, 0.5)),
               headb_only=a.headb_only, dropout=a.dropout,
               headB=dict(auc=round(auc(SB, YBv), 4) if YBv.sum() else None,
                          thr0p5=prat(SB, YBv, 0.5) if YBv.sum() else None))
    print(f"\n  [val] headA AUC {out['headA']['auc']} (thr.5 MCC {out['headA']['thr0p5']['mcc']})"
          + (f" · ★headB AUC {out['headB']['auc']} (thr.5 P{out['headB']['thr0p5']['precision']} "
             f"R{out['headB']['thr0p5']['recall']})" if (a.headb or a.headb_only) else ""), flush=True)

    # head B 로 직접 위치 예측 → 조직자 채점 (제안의 핵심: 규칙 배정 우회)
    if a.headb or a.headb_only:
        G = {c.case_id: [int(l) for l in c.aneurysm_locations] for c in cases}
        _ts = sorted(set((0.3, 0.5, 0.7, 0.9)) | ({inner_thr} if inner_thr is not None else set()))
        for t in _ts:
            pred = {c: sorted({int(DATA[c][1][j]) for j in np.where(sc[c][1] > t)[0]}) for c in sc}
            agg = evaluation_aggregation([evaluation_function(pred[c], G[c]) for c in sc])
            f = evaluation_average(agg, False)
            npr = np.mean([len(pred[c]) for c in sc])
            hit = sum(len(set(pred[c]) & set(G[c])) for c in sc)
            # ⚠️ 분모가 44 로 하드코딩돼 있었다(val42 전용) → OOF 폴드에서 "적중 45/44" 같은 출력.
            #    채점(52-avg MCC)에는 영향 없고 표시만 틀렸다. 그 집합의 실제 GT 수로 고친다.
            _ngt = sum(len(G[c]) for c in sc)
            print(f"    headB thr {t}: 52-avg MCC {f['MCC']:.4f} · 예측/케이스 {npr:.2f} · 적중 {hit}/{_ngt}", flush=True)
            out.setdefault("headB_e2e", {})[str(t)] = dict(mcc52=round(f["MCC"], 4),
                                                           pred_per_case=round(float(npr), 2), hit=hit)
        # ★ 요약 두 줄 — **사전지정**과 **max-over-thr** 을 나란히. 섞어 읽으면 안 된다.
        _e = out.get("headB_e2e", {})
        _cand = {t: _e[str(t)]["mcc52"] for t in (0.3, 0.5, 0.7) if str(t) in _e}
        if _cand:
            _bt = max(_cand, key=_cand.get)
            print(f"    ── 사전지정 thr 0.7 : {_e['0.7']['mcc52']:.4f}   ← 채택 판정은 이 값으로", flush=True)
            print(f"    ── max over thr     : {_cand[_bt]:.4f} @ thr {_bt}"
                  f"   ⚠️ val 에서 임계를 골랐으므로 선택 편향 있음", flush=True)
            out["headB_best"] = dict(mcc52=_cand[_bt], thr=_bt,
                                     prespec_thr=0.7, prespec_mcc52=_e["0.7"]["mcc52"])
            # ★ inner-val 에서 고른 임계에서의 val 점수 — **편향 없는 추정치**
            if inner_thr is not None and str(inner_thr) in _e:
                _iv = _e[str(inner_thr)]["mcc52"]
                print(f"    ── inner-val 선택 thr {inner_thr} : {_iv:.4f}"
                      f"   ★ 편향 없음 (val 을 안 보고 고른 임계)", flush=True)
                out["headB_innerthr"] = dict(thr=inner_thr, mcc52=_iv,
                                             inner_curve=inner_curve,
                                             delta_vs_prespec=round(_iv - _e["0.7"]["mcc52"], 4),
                                             delta_vs_valmax=round(_iv - _cand[_bt], 4))
    torch.save(net.state_dict(), os.path.join(C.WORK_DIR, f"models_stage3loc{tag}.pth"))
    json.dump(out, open(C.res(f"stage3_loc{tag}.json"), "w"), indent=1)
    print(f"saved stage3_loc{tag}.json [{time.time()-t0:.0f}s]")
    return out


if __name__ == "__main__":
    main()
