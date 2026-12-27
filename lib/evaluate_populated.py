"""조직자 Task-1 지표의 **populated 변형** — 평가집합에 실제로 존재하는 location 만 평균한다.

왜 필요한가 (사용자 설계, 2026-08-05 복원):
  조직자 원본 `evaluate.py` 의 `evaluation_average` 는 **항상 N_CLASSES(52) 로 나눈다.** 그런데 MCC 는
  양성이 하나도 없는 클래스에서 정의되지 않고(분모 0), 원본의 `+1e-6` 이 그 미정의를 **0점**으로 확정한다.
  → 평가집합에 없는 클래스가 있으면 **완벽히 맞혀도 1.00 이 안 나온다.**
     상한 = (그 집합의 GT>0 클래스 수) / 52.  실측: 우리 val42 = 33/52 = 0.6346, test83 = 36/52 = 0.6923,
     전체 417 = 43/52 = 0.8269. (조직자 시뮬레이션이 1.00 인 것은 라벨을 52개에 균등 랜덤 배분해
     200 케이스쯤이면 전 클래스가 채워지기 때문 — 실데이터의 롱테일과 다름.)
  따라서 모델 간 비교에는 **populated 평균**(완벽 예측 = 정확히 1.000)을 병기한다.

⚠️ **원본과 다른 곳은 평균의 분모 하나뿐이다.** per-case TP/FP/FN/TN 과 per-class P/R/MCC 계산식은
   `evaluate.py` 를 그대로 옮겼다(2026-08-05 공식본 md5 f3708022e3f524eeb4ddf3b63a46a805 기준 대조).
   추가로 F1 만 파생값으로 얹었다(원본에는 없음, P·R 로부터 계산).

⚠️ 위치: 예전에는 `TopAneu-26-main/eval/task1/` 안에 두었는데 **저장소를 다시 받으면 삭제된다**(실제로
   2026-08-05 소실). 조직자 코드는 read-only 로 두고 우리 변형은 우리 저장소에 둔다.

원본과의 또 다른 차이: `evaluation_function` 이 파일명이 아니라 **GT location 리스트를 직접** 받는다
   (원본은 도커 내부 경로 `/opt/ml/input/...` 를 하드코딩해 읽는다).
"""
import math

N_CLASSES = 52


def parse_ref(locs):
    ref = {i: 0 for i in range(1, N_CLASSES + 1)}
    for lbl in locs:
        ref[int(lbl)] += 1
    return ref


def evaluation_function(predictions, gt_locs):
    """원본과 동일. 단 GT 를 파일명 대신 리스트로 받는다. tn = n_aneu-(tp+fn) 도 원본 그대로."""
    preds = parse_ref(predictions)
    gts = parse_ref(gt_locs)
    n_aneu = sum(gts.values())
    results = {}
    for cls in range(1, N_CLASSES + 1):
        pred_count, gt_count = preds[cls], gts[cls]
        tp = min(pred_count, gt_count)
        fp = max(0, pred_count - gt_count)
        fn = max(0, gt_count - pred_count)
        results[f"TP_{cls}"] = tp
        results[f"FP_{cls}"] = fp
        results[f"FN_{cls}"] = fn
        results[f"TN_{cls}"] = n_aneu - (tp + fn)
    return results


def evaluation_aggregation(metrics, eps=1e-6):
    """원본과 동일한 per-class P/R/MCC. F1 만 추가(원본에 없음)."""
    aggregates = {}
    for k in metrics[0].keys():
        aggregates[k] = sum(s[k] for s in metrics)
    for i in range(1, N_CLASSES + 1):
        tp, fp, fn, tn = (aggregates[f"{x}_{i}"] for x in ("TP", "FP", "FN", "TN"))
        p = tp / (tp + fp + eps)
        r = tp / (tp + fn + eps)
        aggregates[f"PRECISION_{i}"] = p
        aggregates[f"RECALL_{i}"] = r
        aggregates[f"F1_{i}"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0     # 파생(원본에 없음)
        mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps
        aggregates[f"MCC_{i}"] = (tp * tn - fn * fp) / mcc_den
    return aggregates


def populated_classes(aggregates):
    """GT 에 실제로 동맥류가 있는 클래스(=TP+FN>0). 이 집합만 평균해야 완벽예측이 1.000 이 된다."""
    return [i for i in range(1, N_CLASSES + 1) if (aggregates[f"TP_{i}"] + aggregates[f"FN_{i}"]) > 0]


def evaluation_average(aggregates, populated_only=False):
    """populated_only=False → 조직자 원본과 **완전히 동일**(52 로 나눔). True → 존재 클래스만 평균."""
    idx = populated_classes(aggregates) if populated_only else list(range(1, N_CLASSES + 1))
    n = max(1, len(idx))
    out = {k: sum(aggregates[f"{k}_{i}"] for i in idx) / n for k in ("PRECISION", "RECALL", "F1", "MCC")}
    out["n_classes_averaged"] = len(idx)
    return out
