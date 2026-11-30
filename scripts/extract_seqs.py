"""img.tar 를 앞에서부터 한 번 훑으며, 시퀀스 목록(data/lists/*.txt)에 있는 시퀀스만 프레임 이미지로 꺼낸다(디스크 절약).
사용: python scripts/extract_seqs.py --tar <img.tar> --seqs data/lists/student_train.txt data/lists/teacher_train.txt --out data/raw/img_train --every 10
  --every N : 프레임 번호가 N 의 배수인 프레임만 저장한다. 10Hz 원본에서 1Hz 학습 이미지만 필요하면 --every 10, 스트림용 10Hz 전체는 --every 1.
tar 안의 형태 두 가지를 모두 처리한다.
  (1) 시퀀스마다 mp4 영상 1개 (예: ./6bca-ab21.mp4)  → 영상을 디코딩해 '<out>/<seq>/<프레임번호 8자리>_img_front.jpg' 로 저장 (HF 미러 SHIFT discrete/videos 의 실제 형태)
  (2) 시퀀스 폴더 안의 jpg 파일들 (예: <seq>/00000030_img_front.jpg) → 같은 이름으로 복사
영상 프레임은 640x400 으로 줄여 저장한다(변환 단계가 어차피 같은 크기로 줄인다)."""
import argparse, re, shutil, subprocess, tempfile, tarfile
from pathlib import Path
import cv2

ID_RE = re.compile(r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}")
W, H = 640, 400

ap = argparse.ArgumentParser(); ap.add_argument("--tar", required=True); ap.add_argument("--seqs", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=1)
a = ap.parse_args()
want = set()
for f in a.seqs: want |= set(Path(f).read_text().split())
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)


def decode_video(path, dst_dir, every):
    """mp4 → 프레임 jpg. 먼저 OpenCV 로 읽고, 열리지 않으면 ffmpeg 로 다시 시도한다. 저장한 장수와 영상의 전체 프레임 수를 돌려준다."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path)); saved = total = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if total % every == 0:
            cv2.imwrite(str(dst_dir / f"{total:08d}_img_front.jpg"), cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95]); saved += 1
        total += 1
    cap.release()
    if total == 0 and shutil.which("ffmpeg"):                       # OpenCV 가 코덱을 못 읽는 경우의 대안
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vsync", "0", "-q:v", "2", f"{td}/%08d.jpg"], check=True)
            for p in sorted(Path(td).glob("*.jpg")):
                idx = int(p.stem) - 1                                 # ffmpeg 번호는 1부터
                total = max(total, idx + 1)
                if idx % every == 0:
                    im = cv2.imread(str(p)); cv2.imwrite(str(dst_dir / f"{idx:08d}_img_front.jpg"), cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95]); saved += 1
    return saved, total


n_files, seen, first_names, n_seen_members, n_videos, bad_len, unreadable = 0, set(), [], 0, 0, [], []
with tarfile.open(a.tar, "r|*") as tf:                              # 스트리밍 모드: 전체를 메모리/디스크에 풀지 않는다
    for m in tf:
        if not m.isfile(): continue
        n_seen_members += 1
        if len(first_names) < 8: first_names.append(m.name)
        parts = Path(m.name).parts                                   # 폴더 이름, 파일 이름, 확장자를 뗀 파일 이름, 정규식으로 찾은 ID 순으로 목록에 있는 시퀀스 이름을 찾는다
        sid = next((t for t in [*parts, *(Path(x).stem for x in parts), *ID_RE.findall(m.name)] if t in want), None)
        if sid is None:
            if n_files == 0 and n_seen_members >= 3000: break        # 3000개를 봤는데 하나도 안 맞으면 55GB 를 다 훑지 않고 멈춘다
            continue
        if m.name.lower().endswith((".mp4", ".mkv", ".avi", ".mov", ".webm")):
            with tempfile.TemporaryDirectory() as td:
                vp = Path(td) / "v.mp4"
                with tf.extractfile(m) as src, open(vp, "wb") as dst: shutil.copyfileobj(src, dst, 1 << 20)
                saved, total = decode_video(vp, out / sid, a.every)
            if total == 0: unreadable.append(sid); continue
            if total != 500: bad_len.append((sid, total))
            n_files += saved; n_videos += 1; seen.add(sid)
            if len(seen) == len(want): break                         # 영상은 시퀀스당 1개라서 다 꺼냈으면 나머지 tar 를 읽지 않는다
        else:
            base = Path(m.name).name; rest = base.replace(sid, "")
            nums = re.findall(r"\d+", rest)
            frame = next((int(x) for x in nums if len(x) >= 5), int(nums[0]) if nums else None)
            if a.every > 1 and frame is not None and frame % a.every != 0: continue
            dest = out / sid / (rest.lstrip("_-/") if (sid in base and Path(m.name).parent.name != sid) else base); dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(dest, "wb") as dst: dst.write(src.read())
            n_files += 1; seen.add(sid)
print(f"추출한 이미지 {n_files}장 (영상 {n_videos}편), 시퀀스 {len(seen)}/{len(want)}개 → {out}")
if bad_len: print("경고: 프레임 수가 500이 아닌 영상(시퀀스, 프레임 수):", bad_len[:5])
if unreadable: print("경고: 디코딩하지 못한 영상:", unreadable[:5], "→ OpenCV/ffmpeg 가 코덱을 읽지 못한 것일 수 있습니다.")
if n_files == 0:                                                     # 한 장도 못 찾으면 조용히 넘어가지 않고 멈춘다 (뒤 단계가 빈 폴더로 진행되는 것을 막는다)
    print("tar 안의 파일 이름 예:", first_names); print("찾으려는 시퀀스 이름 예:", sorted(want)[:3])
    raise SystemExit("한 장도 추출하지 못했습니다. 위의 'tar 안의 파일 이름'에 시퀀스 이름이 어떤 모양으로 들어 있는지 확인하세요.")
if len(seen) < len(want): print("경고: 목록에 있지만 tar 에서 못 찾은 시퀀스:", sorted(want - seen)[:10], "...")
