# 제출용 기본 베이스 = cu126 (GC 채점 T4 sm_75 지원). 로컬 GPU 가 RTX 50xx(sm_120) 처럼 cu126 미지원이면
#   docker build --build-arg BASE=pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime ...  (do_build.ps1 -Cuda128)
#   로 «로컬 테스트 전용» 이미지를 만든다. 제출 이미지(do_save)는 항상 기본값으로 빌드한다.
ARG BASE=pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime
FROM --platform=linux/amd64 ${BASE} AS topaneu_tssdsw
ENV PYTHONUNBUFFERED=1
# ★ 단편화 완화 — T4 OOM 때 "예약 3.18 GiB 가 미사용" 이었다. 큰 블록을 이어붙일 수
#   있게 해 같은 총량으로 더 큰 할당을 통과시킨다.
# ⚠️ torch 2.9 에서 PYTORCH_CUDA_ALLOC_CONF → PYTORCH_ALLOC_CONF 로 개명됐다(옛 이름도
#    아직 먹지만 경고가 뜬다). 구·신 둘 다 둔다 — 베이스 이미지가 바뀌어도 안전하다.
ENV PYTORCH_ALLOC_CONF=expandable_segments:True
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user
WORKDIR /opt/app
COPY --chown=user:user requirements.txt /opt/app/
RUN python -m pip install --user --no-cache-dir --no-color --requirement /opt/app/requirements.txt
COPY --chown=user:user main.py       /opt/app/
COPY --chown=user:user inference.py  /opt/app/
COPY --chown=user:user lib/          /opt/app/lib/
# ★ SELF-CONTAINED (2026-10, organizers' request): the weights are baked into the image at
#   /opt/ml/model — the same path Grand Challenge used for the separately uploaded model tarball —
#   so inference.py finds them without any mount or download. Code is byte-identical to the
#   submitted container; only this COPY, the labels and WEIGHTS.md were added.
COPY --chown=user:user model/      /opt/ml/model/
COPY --chown=user:user WEIGHTS.md  /opt/app/WEIGHTS.md
LABEL org.topaneu.team="AIMHI" org.topaneu.task="1" org.topaneu.submission="RF-G_lc100_opt (final, 2026-09-21)" \
      org.topaneu.weights="set-A: TopAneu-26 training data only; set-B (external data): not applicable" \
      org.topaneu.weights_path="/opt/ml/model"
ENTRYPOINT ["python", "main.py"]
