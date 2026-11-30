"""img.tar 를 앞에서부터 한 번 훑으며, 시퀀스 목록(data/lists/*.txt)에 있는 시퀀스의 파일만 추출한다(디스크 절약).
사용: python scripts/extract_seqs.py --tar <img.tar> --seqs data/lists/student_train.txt data/lists/teacher_train.txt --out data/raw/img_train --every 10
  --every N : 파일 이름 앞의 프레임 번호(예: 00000030_img_front.jpg → 30)가 N 의 배수인 프레임만 꺼낸다.
              10Hz 원본에서 1Hz 학습 이미지만 필요하면 --every 10 (용량이 1/10), 스트림용 10Hz 전체 프레임은 --every 1.
tar 안의 경로가 '<seq>/<프레임>.jpg' 이든 'img/<seq>/...' 이든 시퀀스 폴더 이름을 찾아 '<out>/<seq>/<프레임>.jpg' 로 풀어 준다."""
import argparse, re, tarfile
ID_RE = re.compile(r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}")
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--tar", required=True); ap.add_argument("--seqs", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=1)
a = ap.parse_args()
want = set()
for f in a.seqs: want |= set(Path(f).read_text().split())
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); n_files, seen, first_names, n_seen_members = 0, set(), [], 0
with tarfile.open(a.tar, "r|*") as tf:                      # 스트리밍 모드: 전체를 메모리/디스크에 풀지 않는다
    for m in tf:
        if not m.isfile(): continue
        n_seen_members += 1
        if len(first_names) < 8: first_names.append(m.name)
        # 시퀀스 이름(예: 007b-4e72)을 경로의 어느 위치에서든(폴더명이든 파일명 앞부분이든) 찾는다
        base = Path(m.name).name
        sid = next((t for t in ID_RE.findall(m.name) if t in want), None)
        if sid is None:
            if n_files == 0 and n_seen_members >= 3000: break   # 3000개를 봤는데 하나도 안 맞으면 55GB 를 다 훑지 않고 바로 멈춘다
            continue
        rest = base.replace(sid, "")
        nums = re.findall(r"\d+", rest)
        frame = next((int(x) for x in nums if len(x) >= 5), int(nums[0]) if nums else None)
        if a.every > 1 and frame is not None and frame % a.every != 0: continue
        fname = rest.lstrip("_-/") if sid in base and not Path(m.name).parent.name == sid else base
        dest = out / sid / fname; dest.parent.mkdir(parents=True, exist_ok=True)
        with tf.extractfile(m) as src, open(dest, "wb") as dst: dst.write(src.read())
        n_files += 1; seen.add(sid)
print(f"추출한 파일 {n_files}개, 시퀀스 {len(seen)}/{len(want)}개 → {out}")
if n_files == 0:                                                 # 한 장도 못 찾으면 조용히 넘어가지 않고 멈춘다 (뒤 단계가 빈 폴더로 진행되는 것을 막는다)
    print("tar 안의 파일 이름 예:", first_names); print("찾으려는 시퀀스 이름 예:", sorted(want)[:3])
    raise SystemExit("한 장도 추출하지 못했습니다. 위의 'tar 안의 파일 이름'에 시퀀스 이름이 어떤 모양으로 들어 있는지 확인하세요.")
if len(seen) < len(want): print("경고: 목록에 있지만 tar 에서 못 찾은 시퀀스:", sorted(want - seen)[:10], "...")
