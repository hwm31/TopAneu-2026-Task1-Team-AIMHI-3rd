#!/usr/bin/env python
"""v4 Stage A **추론** — 학습한 36클래스 분할기로 TopAneu 416 의 새 혈관 마스크를 만든다 (A1-1).

왜
--
`gate_a_eval.py` 는 `--vessel-dir <dir>/<case_id>.nii.gz` 를 읽는데, 그 파일은
**원본 격자**(`location_masks/<cid>.nii.gz` 와 shape·affine 동일)여야 한다.
그런데 모델은 **전처리 격자**(크롭 + 모달리티별 target spacing)에서 학습했다.
→ 이 스크립트가 그 왕복을 책임진다.

    npz(image, meta)  →  슬라이딩 윈도 추론  →  argmax  →  역리샘플  →  역크롭  →  nii.gz

역변환 (meta 만으로 완결된다)
    resampled_shape --zoom(order 0)--> cropped_shape --paste at bbox--> orig_shape
    npz 배열은 (z,y,x) 이고 nibabel 은 (x,y,z) 라 저장 직전에 transpose 한다.

⚠️ RAM 이 최우선 제약이다(체인 규칙). 그래서
  · 로짓 누적은 **GPU float16** 에서 한다 — anon 증가가 사실상 0.
    볼륨이 커서 예산을 넘으면 그 케이스만 CPU 로 내려가고, 그때도 float16 이다.
  · npz 는 한 번에 하나만 연다(`--np` 는 저장 압축에만 쓴다).

Run
    CUDA_VISIBLE_DEVICES=0 python scripts/stage_a/infer_stage_a.py --tag A1
    CUDA_VISIBLE_DEVICES=0 python scripts/stage_a/infer_stage_a.py --tag A1 --limit 3   # 스모크
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.abspath(__file__))   # ★ 자립: lib/ 자신
_sys.path.insert(0, _R)
import os, sys, json, time, glob, argparse
import numpy as np
# ⚠️ nibabel 은 이 파일의 main() CLI(학습용 마스크 저장)에서만 쓴다.
#    추론 컨테이너는 infer_volume 만 가져다 쓰므로 여기서 import 하면
#    쓰지도 않는 의존성 때문에 컨테이너가 죽는다(실측: GC 스모크 실패).
#    → main() 안으로 내렸다. 컨테이너에 nibabel 을 넣지 않는 편이
#      [x,y,z] 축 순서 함정도 구조적으로 막아 준다.
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom
import config as C
import models as M

N_CLS = 37
PATCH = (128, 128, 128)
ROOT = "/home/irteam/dataset/TopAneu"
# ⚠️ **고정 상수로 정하면 안 된다.** 예전 값 12.0 은 H200(143 GiB) 에서 정한 것이라
#    T4(가용 14.74 GiB) 에서 누적기 6.75 GiB 를 GPU 에 올리려다 OOM 이 났다
#    (실측: GC sanity check 2026-08-22). 이제는 **실제 여유 VRAM 에서 뺀다**.
ACC_HEADROOM_GIB = 4.0             # 모델 순전파 활성값 + 단편화 몫으로 남겨 둔다
# ★ 2026-09-11 GC sanity(T4 14.56 GiB) OOM: 누적기 4.73 GiB 를 GPU 에 올린 뒤(여유 12.04) 디코더 conv3d 가
#   6.75 GiB 를 요구해 죽었다(128³ 패치·배치 1 이라 활성값이 아니라 cuDNN 작업공간 크기). 카드가 작으면
#   누적기를 처음부터 CPU 에 두고(GPU 는 순전파 전용), 그래도 OOM 이면 «누적기 CPU → 패치 반감 ×2 → CPU 순전파»
#   순으로 물러난다. 큰 카드(H200)에서는 첫 시도가 곧 기존 경로라 결과가 바뀌지 않는다.
SMALL_VRAM_GIB = 24.0              # 총 VRAM 이 이보다 작으면 누적기는 무조건 CPU (T4 16 · RTX 5060 8)
MIN_PATCH = 32                     # ResEnc 6단(stride 2 ×5) → 패치는 32 의 배수여야 한다


def _acc_device(dev, nvox, force_cpu=False):
    """확률 누적기 (N_CLS, Z, Y, X) fp16 을 GPU 에 둘지 CPU 로 내릴지 정한다.

    누적기는 **볼륨에 선형 비례**한다 (37 × nvox × 2 byte). 100M voxel 이면 6.9 GiB 다.
    카드가 작으면 조용히 CPU 로 내려가는 편이 낫다 — 이 파이프라인은 GPU 가 전체의 3%
    뿐이라 CPU 누적으로 내려가도 총 시간에 거의 영향이 없다.
    """
    need = nvox * N_CLS * 2 / 2 ** 30
    if dev == "cpu" or not torch.cuda.is_available():
        return "cpu", need
    free, total = (v / 2 ** 30 for v in torch.cuda.mem_get_info())
    on_gpu = (not force_cpu) and (need + ACC_HEADROOM_GIB) <= free
    why = "강제" if force_cpu else "여유 계산"
    print(f"  누적기 {need:.2f} GiB · 여유 VRAM {free:.2f}/{total:.2f} GiB "
          f"→ {'GPU' if on_gpu else 'CPU'} 누적{'' if on_gpu else ' (' + why + ')'}", flush=True)
    return (dev if on_gpu else "cpu"), need


def gaussian_map(shape, sigma_scale=0.125, device="cpu"):
    """윈도 중앙에 가중을 주는 가우시안 — 경계 이음매(seam)를 없앤다. nnU-Net 관례."""
    g = torch.ones(shape, dtype=torch.float32, device=device)
    coords = [torch.arange(s, dtype=torch.float32, device=device) for s in shape]
    for ax, (s, c) in enumerate(zip(shape, coords)):
        sig = s * sigma_scale
        w = torch.exp(-((c - (s - 1) / 2.0) ** 2) / (2 * sig ** 2))
        g = g * w.view([-1 if k == ax else 1 for k in range(3)])
    g = g / g.max()
    return g.clamp_min(1e-3)


def _shrink(patch):
    """가장 긴 축을 반으로(32 의 배수 유지). 더 못 줄이면 None."""
    p = list(patch); k = max(range(3), key=lambda i: p[i])
    if p[k] // 2 < MIN_PATCH:
        return None
    p[k] = max(MIN_PATCH, (p[k] // 2) // MIN_PATCH * MIN_PATCH)
    return tuple(p)


def _grid(img, patch, step_frac):
    """패치 크기·패딩·슬라이딩 시작점. 볼륨이 patch 보다 작으면 0 패딩."""
    Z, Y, X = img.shape
    pz = [min(patch[k], (Z, Y, X)[k]) for k in range(3)]
    pad = [max(0, patch[k] - (Z, Y, X)[k]) for k in range(3)]
    if any(pad):
        img = np.pad(img, [(0, pad[0]), (0, pad[1]), (0, pad[2])])
        Z, Y, X = img.shape
        pz = list(patch)
    step = [max(1, int(p * step_frac)) for p in pz]
    starts = []
    for S, p, st in zip((Z, Y, X), pz, step):
        s = list(range(0, max(1, S - p + 1), st))
        if s[-1] != S - p:
            s.append(S - p)
        starts.append(s)
    return img, pz, pad, starts


def _unpad(lab, pad):
    if any(pad):
        lab = lab[:lab.shape[0] - pad[0] or None,
                  :lab.shape[1] - pad[1] or None,
                  :lab.shape[2] - pad[2] or None]
    return lab


def _small_card(dev):
    if dev == "cpu" or not torch.cuda.is_available():
        return False
    return torch.cuda.mem_get_info()[1] / 2 ** 30 < SMALL_VRAM_GIB


@torch.inference_mode()
def infer_volume(net, img, dev, step_frac=0.5, bs=2):
    """img: (Z,Y,X) float32 전처리 볼륨 → (Z,Y,X) uint8 라벨.

    ① 큰 카드(H200): 전체 누적기 GPU(기존 경로 그대로) / 작은 카드(T4·RTX 5060): **롤링 누적기**(GPU,
       patch 깊이 128 행만 들고 z 를 한 칸 지날 때마다 확정) — 같은 패치를 같은 순서로 더하므로 결과 동일,
       VRAM 은 37×128×Y×X×2 B(500² 면 2.4 GiB) 로 볼륨 크기와 무관.
    OOM 후퇴 사다리(각 단계는 앞 단계가 torch.OutOfMemoryError 로 죽었을 때만):
      ② 전체 누적기 CPU  ③ 롤링 + 패치 반감  ④ 한 번 더 반감  ⑤ CPU 순전파(느리지만 완주).
      ①②는 결과 동일, ③④는 슬라이딩 창이 촘촘해질 뿐이다.
    """
    import gc, time
    bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False        # nnU-Net predictor 가 True 로 켜 두어도 여기서는 휴리스틱 경로
    first = "roll" if _small_card(dev) else "full"
    ladder = [dict(mode=first, patch=PATCH, run_dev=dev),
              dict(mode="full_cpu", patch=PATCH, run_dev=dev)]
    p = _shrink(PATCH)
    for _ in range(2):
        if p is None:
            break
        ladder.append(dict(mode="roll", patch=p, run_dev=dev)); p = _shrink(p)
    if dev != "cpu":
        ladder.append(dict(mode="full_cpu", patch=PATCH, run_dev="cpu"))
    try:
        for i, step in enumerate(ladder):
            t0 = time.time(); oom = False
            try:
                if step["mode"] == "roll" and step["run_dev"] != "cpu":
                    lab = _infer_volume_roll(net, img, step["run_dev"], step_frac, bs, step["patch"])
                else:
                    lab = _infer_volume_impl(net, img, step["run_dev"], step_frac, bs, step["patch"],
                                             force_cpu_acc=(step["mode"] == "full_cpu"))
            except torch.OutOfMemoryError:
                oom = True                          # 예외 객체를 여기서 놓아야 프레임(누적기)이 풀린다
            if not oom:
                print(f"  Stage-2 완주 {time.time() - t0:.0f}s · {step['mode']} · patch {step['patch']} · dev {step['run_dev']}"
                      f"{' · 후퇴 ' + str(i) + '단계' if i else ''}", flush=True)
                return lab
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            nxt = ladder[i + 1] if i + 1 < len(ladder) else None
            print(f"  ⚠️ Stage-2 OOM ({i + 1}단계, {step['mode']}, patch {step['patch']}, dev {step['run_dev']}) → "
                  f"{'후퇴: ' + nxt['mode'] + ' · patch ' + str(nxt['patch']) + ' · dev ' + str(nxt['run_dev']) if nxt else '더 물러날 곳 없음'}", flush=True)
            if step["run_dev"] == "cpu" or nxt is None:
                raise
            if nxt["run_dev"] == "cpu":
                net.to("cpu")
        raise RuntimeError("unreachable")
    finally:
        torch.backends.cudnn.benchmark = bench
        if dev != "cpu" and next(net.parameters()).device.type == "cpu":
            net.to(dev)                             # ⑤ 뒤에도 뒤 단계(headB 등)가 같은 장치를 기대한다


@torch.inference_mode()          # 직접 호출돼도 autograd 그래프를 만들지 않게(테스트 하네스 사고)
def _infer_volume_roll(net, img, dev, step_frac, bs, patch):
    """롤링 누적기: GPU 에 (N_CLS, pz0, Y, X) 만 들고, z 시작점을 한 칸 넘길 때 지나간 행을 argmax 로 확정한다.
    행 r 은 z 시작점 ≤ r 인 패치에서만 기여를 받으므로, 시작점 z 의 패치를 다 더한 뒤에는 [이전 z, z) 행이 최종이다."""
    img, pz, pad, starts = _grid(img, patch, step_frac)
    Z, Y, X = img.shape
    acc = torch.zeros((N_CLS, pz[0], Y, X), dtype=torch.float16, device=dev)
    wsum = torch.zeros((pz[0], Y, X), dtype=torch.float16, device=dev)
    print(f"  누적기 롤링 {acc.numel() * 2 / 2 ** 30:.2f} GiB (GPU · {pz[0]} 행) · 전체였다면 {Z * Y * X * N_CLS * 2 / 2 ** 30:.2f} GiB", flush=True)
    gm = gaussian_map(pz, device=dev)
    gm16 = gm.to(torch.float16)
    lab = np.zeros((Z, Y, X), np.uint8)
    vol = torch.from_numpy(np.ascontiguousarray(img, np.float32))
    zs = starts[0]
    batch, coords = [], []

    def finalize(z_from, n):            # 버퍼 행 [0, n) ↔ 볼륨 행 [z_from, z_from+n)
        fin = (acc[:, :n] / wsum[:n].clamp_min(1e-3).unsqueeze(0)).argmax(0).to(torch.uint8).cpu().numpy()
        lab[z_from:z_from + n] = fin

    def flush():
        if not batch:
            return
        xb = torch.stack(batch).unsqueeze(1).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(dev != "cpu")):
            lg = net(xb)
        pr = F.softmax(lg.float(), dim=1)
        for b, (y0, x0) in enumerate(coords):
            w = (pr[b] * gm).to(torch.float16)              # 전체 누적기와 같은 반올림
            acc[:, :, y0:y0 + pz[1], x0:x0 + pz[2]] += w
            wsum[:, y0:y0 + pz[1], x0:x0 + pz[2]] += gm16
        batch.clear(); coords.clear()

    for zi, z0 in enumerate(zs):
        if zi > 0:
            zp = zs[zi - 1]; shift = z0 - zp
            finalize(zp, shift)
            if shift >= pz[0]:
                acc.zero_(); wsum.zero_()
            else:                                            # 버퍼를 shift 행 위로 당긴다 (겹치지 않는 조각 단위로)
                keep = pz[0] - shift
                for r in range(0, keep, shift):
                    n = min(shift, keep - r)
                    acc[:, r:r + n].copy_(acc[:, r + shift:r + shift + n])
                    wsum[r:r + n].copy_(wsum[r + shift:r + shift + n])
                acc[:, keep:].zero_(); wsum[keep:].zero_()
        for y0 in starts[1]:
            for x0 in starts[2]:
                batch.append(vol[z0:z0 + pz[0], y0:y0 + pz[1], x0:x0 + pz[2]])
                coords.append((y0, x0))
                if len(batch) == bs:
                    flush()
        flush()                                              # z 를 넘기기 전에 이 z 의 기여를 전부 반영
    finalize(zs[-1], pz[0])
    del acc, wsum
    torch.cuda.empty_cache()
    return _unpad(lab, pad)


@torch.inference_mode()          # 직접 호출돼도 autograd 그래프를 만들지 않게(테스트 하네스 사고)
def _infer_volume_impl(net, img, dev, step_frac, bs, patch, force_cpu_acc):
    """전체 누적기 (N_CLS, Z, Y, X) fp16 — GPU(큰 카드) 또는 CPU."""
    img, pz, pad, starts = _grid(img, patch, step_frac)
    Z, Y, X = img.shape
    nvox = Z * Y * X
    acc_dev, _need = _acc_device(dev, nvox, force_cpu=force_cpu_acc)
    try:
        acc = torch.zeros((N_CLS, Z, Y, X), dtype=torch.float16, device=acc_dev)
        wsum = torch.zeros((Z, Y, X), dtype=torch.float16, device=acc_dev)
    except torch.OutOfMemoryError:
        # ★ 여유 계산이 빗나가도(단편화 등) 죽지 않고 CPU 로 물러난다
        print("  ⚠️ GPU 누적기 할당 실패 → CPU 누적으로 물러난다", flush=True)
        torch.cuda.empty_cache()
        acc_dev = "cpu"
        acc = torch.zeros((N_CLS, Z, Y, X), dtype=torch.float16, device=acc_dev)
        wsum = torch.zeros((Z, Y, X), dtype=torch.float16, device=acc_dev)
    gm = gaussian_map(pz, device=dev)
    gm_acc = gm.to(acc_dev, torch.float16)

    vol = torch.from_numpy(np.ascontiguousarray(img, np.float32))
    batch, coords = [], []

    def flush():
        if not batch:
            return
        xb = torch.stack(batch).unsqueeze(1).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(dev != "cpu")):
            lg = net(xb)
        pr = F.softmax(lg.float(), dim=1)
        for b, (z0, y0, x0) in enumerate(coords):
            w = (pr[b] * gm).to(acc_dev, torch.float16)
            acc[:, z0:z0 + pz[0], y0:y0 + pz[1], x0:x0 + pz[2]] += w
            wsum[z0:z0 + pz[0], y0:y0 + pz[1], x0:x0 + pz[2]] += gm_acc
        batch.clear(); coords.clear()

    for z0 in starts[0]:
        for y0 in starts[1]:
            for x0 in starts[2]:
                batch.append(vol[z0:z0 + pz[0], y0:y0 + pz[1], x0:x0 + pz[2]])
                coords.append((z0, y0, x0))
                if len(batch) == bs:
                    flush()
    flush()

    acc /= wsum.clamp_min(1e-3).unsqueeze(0)
    lab = acc.argmax(0).to(torch.uint8).cpu().numpy()
    del acc, wsum
    if dev != "cpu":
        torch.cuda.empty_cache()
    return _unpad(lab, pad)


def main():
    import nibabel as nib          # ★ CLI 에서만 필요 (위 주석 참고)

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="A1")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--step-frac", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="스모크용 — 앞 N 케이스만")
    ap.add_argument("--split", default="", choices=["", "train", "val", "test"],
                    help="팀 공용 분할의 이 split 만 처리")
    ap.add_argument("--save-npz", dest="save_npz", default="",
                    help="★ e2e 용 — **역변환 전 전처리격자** 라벨을 npz(vessel,spacing)로도 저장한다. "
                         "`stage3_candidates --pred-vessel` / `build_territory_channel --pred-vessel` "
                         "가 읽는 형식. nii.gz 를 되돌리면 최근접 보간을 두 번 타 부정확하다")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = a.ckpt or os.path.join(C.WORK_DIR, f"stage_a_{a.tag}_best.pth")
    out = a.out or os.path.join(C.WORK_DIR, f"vessel_masks_stage_a_{a.tag}")
    if not os.path.exists(ck):
        raise SystemExit(f"체크포인트 없음: {ck}")
    os.makedirs(out, exist_ok=True)

    net = M.build_resenc(1, N_CLS).to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev))
    net.eval()
    print(f"체크포인트 {ck}\n출력 {out}\ndevice {dev} · patch {PATCH} · step {a.step_frac} · bs {a.bs}",
          flush=True)

    files = sorted(glob.glob(os.path.join(C.CACHE_DIR, "*.npz")))
    if a.split:
        keep = set(json.load(open(f"{ROOT}/dataset_split.json"))["splits"][a.split])
        files = [f for f in files if os.path.basename(f)[:-4] in keep]
    if a.limit:
        files = files[:a.limit]
    if a.save_npz:
        os.makedirs(a.save_npz, exist_ok=True)
        print(f"★ 전처리격자 npz 도 저장: {a.save_npz}", flush=True)
    t0, ok, skip, err = time.time(), 0, 0, []
    for i, f in enumerate(files, 1):
        cid = os.path.basename(f)[:-4]
        dst = os.path.join(out, cid + ".nii.gz")
        if os.path.exists(dst) and not a.overwrite:
            skip += 1
            continue
        try:
            d = np.load(f, allow_pickle=True)
            img = np.asarray(d["image"], np.float32)
            meta = json.loads(str(d["meta"]))
            lab_r = infer_volume(net, img, dev, a.step_frac, a.bs)   # 전처리격자
            if a.save_npz:
                zt = os.path.join(a.save_npz, cid + ".npz")
                _t = zt + ".tmp.npz"
                np.savez_compressed(_t, vessel=lab_r.astype(np.int16),
                                    spacing=np.asarray(d["spacing"], np.float32))
                os.replace(_t, zt)
            lab = to_original(lab_r, meta)

            # ★ 원본 nii 의 affine/header 를 그대로 쓴다 — gate_a_eval 이 격자 일치를 강제한다
            ref = nib.load(f"{ROOT}/location_masks/{cid}.nii.gz")
            arr = np.transpose(lab, (2, 1, 0))            # (z,y,x) → (x,y,z)
            if arr.shape != ref.shape:
                raise RuntimeError(f"shape {arr.shape} != ref {ref.shape}")
            im = nib.Nifti1Image(arr, ref.affine, ref.header)
            im.set_data_dtype(np.uint8)
            tmp = dst + ".tmp.nii.gz"
            nib.save(im, tmp); os.replace(tmp, dst)
            ok += 1
        except Exception as e:
            err.append((cid, f"{type(e).__name__}: {e}"))
        if i % 20 == 0 or i == len(files):
            el = time.time() - t0
            print(f"  [{i}/{len(files)}] 저장 {ok} · 건너뜀 {skip} · 실패 {len(err)} "
                  f"· {el:.0f}s ({el / max(1, ok + len(err)):.1f}s/례)", flush=True)

    print(f"\n완료 — 저장 {ok} · 건너뜀 {skip} · 실패 {len(err)}", flush=True)
    for cid, e in err[:10]:
        print(f"  ❌ {cid}: {e}", flush=True)
    json.dump({"tag": a.tag, "ckpt": ck, "out": out, "n_ok": ok, "n_skip": skip,
               "n_err": len(err), "errors": err[:50]},
              open(os.path.join(_R, "results", f"stage_a_infer_{a.tag}.json"), "w"),
              ensure_ascii=False, indent=1)
    if err:
        sys.exit(1)


if __name__ == "__main__":
    main()
