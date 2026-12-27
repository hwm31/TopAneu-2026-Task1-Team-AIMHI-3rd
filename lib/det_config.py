"""검출기(pjh 3-class nnU-Net)용 최소 설정.

검출기 코드(`det_detect.py`)가 `import config` 를 하는데, 그 config 는 pjh 번들의 것이라
우리 트리에 없다. 필요한 상수만 여기 두고 `sys.modules["config"]` 에 꽂아 준다.
⚠️ 이름 충돌 주의 — 우리 `common/config.py` 와 다르다. 그래서 파일명을 det_config 로 뒀다.
"""
import os
from pathlib import Path

BACKGROUND, VESSEL, ANEURYSM = 0, 1, 2
CONNECTIVITY = None
NNUNET_DATASET = "Dataset005_TopAneuSeg"
NNUNET_TRAINER = "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres"
# ★ 이 번들의 기본값: **3폴드(0,1,2)** — 2026-09-21 최종본. fold_3·fold_4 가중치는 번들에서 뺐다.
# ★ 검출기 폴드 수 (2026-09-21 실측 · test83 컨테이너 경로 · headB 5폴드 앙상블 고정 · 짝지은 부트스트랩 2000)
#      깨끗한 입력   5폴드 P .598 R .409 F1 .411 MCC .546 · 3폴드 .630/.432/.433/.578 · 1폴드 .583/.429/.405/.561
#      3폴드 − 5폴드 = F1 +.026 [+.003,+.056] · MCC +.040 [+.007,+.083] (CI 0 배제) · 3폴드 vs 1폴드 = 동률
#      교란(강도·슬라이스 두께) 뒤 출력 유지율   5폴드 95/86 % · 3폴드 90/84 % · 1폴드 86/83 %
#      깨끗한 입력에서 례별 예측 일치율        5 vs 3 = 91.6 % · 5 vs 1 = 73.5 %
#   ⚠️ «1폴드 = 5폴드 출력 완전 동일»(09-01 기록)은 조립 전판(k=n+1 · 임계 0.1) 이야기다.
#      현행 k=n 에서는 후보 성분 수가 출력 개수를 직접 정하므로 폴드 수가 결과를 바꾼다.
#   T4 에서 검출기는 폴드당 ≈55 s. inference.py 의 시간 감시기(TOPANEU_TIME_BUDGET 660 s)가 모자라면 폴드를 깎는다.
NNUNET_FOLDS = tuple(int(x) for x in os.environ.get("TOPANEU_DET_FOLDS", "0,1,2").split(","))
NNUNET_CHECKPOINT = os.environ.get("TOPANEU_DET_CKPT", "checkpoint_final.pth")

# ⚠️ sblee 문서는 checkpoint_best + 미러링, pjh detect.py 는 미러링 2축이라 어긋난다.
#    우리 측정은 미러링 없음으로 했다. TOPANEU_MIRRORING=1 로 켤 수 있다.
USE_MIRRORING = os.environ.get("TOPANEU_MIRRORING", "0") not in ("0", "false", "False")
# ★ 2026-09-13 수정 — 축을 «개수» 가 아니라 «명시 목록» 으로 받는다 (pjh README §5 경고: 개수로 자르면 sorted((0,1,2))[:2]=(0,1)=z,y 가 되어 좌우축 x 가 빠진다).
#   numpy 축 기준 0=z(S-I) 1=y(A-P) 2=x(L-R). 기본 "1,2" = y,x (pjh 채택값). 미러링 자체는 USE_MIRRORING 이 켜져야 동작한다.
MIRROR_AXES = tuple(int(x) for x in os.environ.get("TOPANEU_MIRROR_AXES", "1,2").split(",") if x.strip() != "")

TARGET_SPACING = (0.4, 0.4, 0.4)
CTA_DETECT_HU = -500.0
CTA_FOREGROUND_HU = -300.0
MRA_FOREGROUND_FRACTION = 0.02

def _det_dir() -> Path:
    """검출기 가중치 위치.

    ⚠️ GC 는 Model tarball 을 **/opt/ml/model** 에 푼다. 번들의 ./model 이 아니다.
       (`inference.py::_model_dir` 과 같은 규칙으로 찾아야 한다 — 여기만 ./model 로
        고정돼 있어 GC 에서 검출기를 못 찾는 사고가 날 수 있었다.)"""
    for base in (Path("/opt/ml/model"), Path(__file__).resolve().parent.parent / "model"):
        c = base / "detector" / "stage1_nnunet"
        if c.exists():
            return c
    return Path(__file__).resolve().parent.parent / "model" / "detector" / "stage1_nnunet"


STAGE1_DIR = Path(os.environ["TOPANEU_DET_DIR"]) if os.environ.get("TOPANEU_DET_DIR") else _det_dir()
