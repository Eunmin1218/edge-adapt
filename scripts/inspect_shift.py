"""내려받은 SHIFT 파일 구조 확인. 사용: python scripts/inspect_shift.py <det_2d.json> <img.zip 또는 이미지 폴더>"""
import json, sys, zipfile, collections
from pathlib import Path

det, zp = sys.argv[1], sys.argv[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shift_to_yolo import iter_frames
fr_all, vids, head = 0, set(), []
for f in iter_frames(det):                                       # 3GB 급 json 도 메모리를 적게 쓰며 읽는다
    fr_all += 1; vids.add(f["videoName"])
    if len(head) < 2000: head.append(f)
fr = head
print("프레임 수:", fr_all, "| 시퀀스 수:", len(vids))
f0 = fr[0]; print("첫 프레임 키:", list(f0.keys())); print("name:", f0["name"], "| videoName:", f0["videoName"], "| frameIndex:", f0["frameIndex"])
print("첫 라벨:", (f0.get("labels") or [None])[0])
print("카테고리 분포:", collections.Counter(l["category"] for f in fr[:2000] for l in (f.get("labels") or [])).most_common())
if zp.endswith(".zip"):
    n = zipfile.ZipFile(zp).namelist(); print("zip 항목 수:", len(n), "| 예:", n[:3])
else:
    n = [str(p.relative_to(zp)) for p in list(Path(zp).rglob("*.jpg"))[:3]]; print("폴더 예:", n)
