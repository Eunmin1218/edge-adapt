"""V7q 콘솔: 실제 파이프라인(엣지 구성 + 서버)을 돌리면서 브라우저에서 실시간으로 본다.
  python scripts/console.py                      → 브라우저 시작 화면에서 소스 선택: 카메라 / 영상 파일 업로드 / 평가 스트림 / toy
  python scripts/console.py --source 0           (카메라 0번으로 바로 시작)
  python scripts/console.py --source drive.mp4   (영상 파일로 바로 시작)
  python scripts/console.py --source stream      (평가 스트림: data/yolo/stream_eval, configs/streams.json 필요)
  python scripts/console.py --source toy --models models_toy   (합성 영상, 빠른 시험)
  --server http://127.0.0.1:8000   이미 떠 있는 서버(다른 노트북/코랩)를 쓰려면 지정. 없으면 이 컴퓨터에서 서버 프로세스를 따로 띄움(teacher.pt 필요)
브라우저: http://127.0.0.1:8800 (시작 화면 /start, 소스는 실행 중에도 바꿀 수 있음)"""
import argparse, sys, time, json, threading, socket, webbrowser, re, itertools
from pathlib import Path
import numpy as np, cv2, uvicorn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, IMG_W, IMG_H
from src import slog

ap = argparse.ArgumentParser(); ap.add_argument("--source", default=None); ap.add_argument("--models", default="models"); ap.add_argument("--server", default=None)
ap.add_argument("--device", default="cpu"); ap.add_argument("--port", type=int, default=8800); ap.add_argument("--win", type=int, default=50); ap.add_argument("--fps", type=float, default=10.0, help="파일·스트림 재생 속도 상한(프레임/초). 0 = 최대 속도. 카메라는 카메라 속도")
ap.add_argument("--budget", type=int, default=8); ap.add_argument("--edge-delay", type=int, default=13); ap.add_argument("--codec", default="pack4"); ap.add_argument("--max-frames", type=int, default=None)
ap.add_argument("--modes", default=None, help="기본: 스트림/toy 는 S0,S1,S2,S3,ES 전부, 카메라·영상은 S0,S3,ES (구성마다 프레임당 추론이 따로 돌기 때문)"); ap.add_argument("--no-open", action="store_true")
ap.add_argument("--out", default="results/console_trace.json"); ap.add_argument("--epochs", type=int, default=None)
a = ap.parse_args(); slog.setup(ROOT / "logs/console.log", True)
M = ROOT / a.models


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


# ---------- 서버 (별도 프로세스: 실제 배포 구조와 같고 PyTorch 추적 상태가 엣지와 섞이지 않음)
srv_url = a.server
if not srv_url:
    for f in ("student.pt", "student.onnx", "teacher.pt"):
        if not (M / f).exists(): sys.exit(f"[오류] {M / f} 가 없습니다. {a.models} 폴더에 student.pt / student.onnx / teacher.pt 를 넣거나 --server 로 외부 서버를 지정하세요.")
    import subprocess, requests, atexit
    sp = free_port(); srv_url = f"http://127.0.0.1:{sp}"
    cmd = [sys.executable, str(ROOT / "scripts/serve.py"), "--models", a.models, "--device", a.device, "--port", str(sp), "--codec", a.codec, "--quiet"] + (["--epochs", str(a.epochs)] if a.epochs else [])
    srv_proc = subprocess.Popen(cmd, cwd=str(ROOT)); atexit.register(lambda: srv_proc.terminate())
    print("서버 기동 중 …(Teacher 로드)", flush=True)
    for _ in range(600):
        try:
            if requests.get(srv_url + "/v1/health", timeout=1).status_code == 200: break
        except Exception: pass
        if srv_proc.poll() is not None: sys.exit("서버가 시작되지 않았습니다. 위 로그를 확인하세요.")
        time.sleep(1)

from src.edge_client import EdgeClient, RemoteServer
from src.onnx_detector import OnnxDetector
from src.console_core import build_runners, Recorder

BOXC = [(0, 200, 255), (0, 255, 0), (255, 128, 0), (255, 0, 255), (0, 128, 255), (255, 255, 0)]
UP = ROOT / "runs/uploads"; STREAM_OK = (ROOT / "data/yolo/stream_eval/meta.csv").exists() and (ROOT / "configs/streams.json").exists()
TRAIN_IMGS = (sorted((ROOT / "data/yolo/student_train").rglob("*.jpg")) + sorted((ROOT / "data/yolo/student_train").rglob("*.png"))) if (ROOT / "data/yolo/student_train").exists() else []
_sid = itertools.count(1)


def baseline_from_train(n=60):
    return [cv2.resize(cv2.imread(str(TRAIN_IMGS[i])), (IMG_W, IMG_H)) for i in np.linspace(0, len(TRAIN_IMGS) - 1, n).astype(int)]


class Session:
    """한 번의 실행: 소스 하나 + 엣지 구성들 + 기록기. 소스를 바꾸면 이전 세션을 멈추고 새로 만든다."""
    def __init__(self, kind, arg, modes=None):
        self.kind, self.arg, self.sid = kind, arg, next(_sid); self.stop = threading.Event(); self.cap = None; self.latest = {"f": None}
        self.modes = modes or (["S0", "S3", "ES"] if kind in ("camera", "video") else ["S0", "S1", "S2", "S3", "ES"])
        self.status = "소스 준비 중"; self.rec = None; self.last = {}; self.R = {}; self.err = None; self.n_target = None
        threading.Thread(target=self._run, daemon=True).start()

    # --- 소스
    def _source(self):
        if self.kind == "toy":
            from src.toyworld import stream as toy_stream, make_img
            SEGS = [("clear", 100), ("night", 150), ("clear", 50), ("glare", 150), ("clear", 50), ("heavy_rain", 100), ("clear_sparse", 100), ("night", 100), ("clear_dense", 100), ("clear", 100)]
            items = toy_stream(201, SEGS); rg = np.random.default_rng(5); self.n_target = len(items)
            return ((it["img"], it["gt"], it["env"]) for it in items), [make_img(rg, "clear")[0] for _ in range(60)], True, False
        if self.kind == "stream":
            from src.stream import load_stream
            items = load_stream(ROOT / "data/yolo/stream_eval", json.load(open(ROOT / "configs/streams.json"))["eval"], multiple=a.win); self.n_target = len(items)
            if not TRAIN_IMGS: raise RuntimeError("소스 통계용 이미지가 없습니다: data/yolo/student_train")
            return ((it["img"], it["gt"], it["env"]) for it in items), baseline_from_train(), True, False
        cam = self.kind == "camera"; src = int(self.arg) if cam else str(self.arg)
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if (cam and sys.platform == "win32") else cv2.VideoCapture(src)
        if not self.cap.isOpened(): raise RuntimeError(f"{'카메라 ' + str(src) if cam else '영상'}을 열 수 없습니다. " + ("다른 번호(0,1,…)를 시도하거나 카메라를 쓰는 다른 프로그램을 닫으세요." if cam else "파일 형식을 확인하세요(mp4/avi/mov)."))
        if cam: self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480); self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cam: self.n_target = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        if TRAIN_IMGS: base = baseline_from_train()                              # 기준 통계 = 학습에 쓴 맑은 낮 이미지
        else:                                                                    # 학습 데이터가 없으면 시작 60프레임을 기준으로 삼는다(카메라는 시작할 때 평소 환경에 둘 것)
            self.status = "시작 60프레임을 기준 환경으로 수집 중"; base = []
            while len(base) < 60:
                ok, f = self.cap.read()
                if not ok: break
                base.append(cv2.resize(f, (IMG_W, IMG_H)))
            if not cam: self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if cam:
            def _reader():                                                       # 카메라는 최신 프레임만 유지(처리가 느리면 중간 프레임을 버려 지연이 쌓이지 않게)
                while not self.stop.is_set():
                    ok, f = self.cap.read()
                    if not ok: return
                    self.latest["f"] = cv2.resize(f, (IMG_W, IMG_H))
            threading.Thread(target=_reader, daemon=True).start()

            def gen():
                prev = None
                while not self.stop.is_set():
                    f = self.latest["f"]
                    if f is None or f is prev: time.sleep(0.005); continue
                    prev = f; yield f.copy(), None, None
        else:
            def gen():
                while not self.stop.is_set():
                    ok, f = self.cap.read()
                    if not ok: return
                    yield cv2.resize(f, (IMG_W, IMG_H)), None, None
        return gen(), base, False, True

    def _run(self):
        try:
            frames, src_frames, has_gt, realtime = self._source()
            self.status = "엣지 구성과 서버 연결 중"; det0 = OnnxDetector(M / "student.onnx"); R = {}
            for m in self.modes:
                cli = EdgeClient(srv_url, tag=f"{m}-{self.sid}", base_inits=det0._base); rs = RemoteServer(cli); rs.probe_fn = cli.probe
                R.update(build_runners(lambda: OnnxDetector(M / "student.onnx"), M / "student.pt", src_frames, rs, win=a.win, budget=a.budget, edge_delay=a.edge_delay, codec=a.codec, modes=[m]))
            self.R = R; self.rec = Recorder(R, win=a.win, has_gt=has_gt, realtime=(realtime or a.fps > 0)); self.last = {m: None for m in R}; self.status = "실행 중"
        except Exception as e:
            self.err = f"{type(e).__name__}: {e}"; self.status = "오류"; print("세션 오류:", self.err, flush=True); return
        n = 0; t0 = time.time()
        try:
            for img, gt, env in frames:
                if self.stop.is_set(): break
                ts = time.perf_counter(); self.rec.step(img, gt, env); n += 1
                for m, r in self.R.items():
                    d = r.last_det; v = img.copy()
                    if d is not None:
                        for (x1, y1, x2, y2), s, c in zip(d["boxes"], d["scores"], d["cls"]): cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), BOXC[int(c) % 6], 2)
                    self.last[m] = v
                if a.fps > 0 and self.kind != "camera": time.sleep(max(0, 1 / a.fps - (time.perf_counter() - ts)))
                if a.max_frames and n >= a.max_frames: break
        except Exception as e:
            self.err = f"{type(e).__name__}: {e}"; print("실행 오류:", self.err, flush=True)
        finally:
            self.rec.done = True; self.status = "완료" if not self.err else "오류"
            try: (ROOT / a.out).parent.mkdir(exist_ok=True); json.dump(self.rec.trace(), open(ROOT / a.out, "w"))
            except Exception as e: print("트레이스 저장 실패:", e)
            if self.cap is not None: self.cap.release()
            print(f"완료: {n} 프레임 · {time.time() - t0:.0f}s · 트레이스 {a.out}", flush=True)

    def close(self):
        self.stop.set()


from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse, RedirectResponse
app = FastAPI(); WEB = ROOT / "web"; CUR = {"s": None}


def start(kind, arg=None, modes=None):
    if CUR["s"] is not None: CUR["s"].close()
    CUR["s"] = Session(kind, arg, modes); return CUR["s"]


@app.get("/")
def index():
    s = CUR["s"]
    if s is None or s.rec is None or s.rec.n < 60 and not s.rec.done: return RedirectResponse("/start")
    return FileResponse(WEB / "index.html")


@app.get("/start")
def start_page(): return FileResponse(WEB / "start.html")


@app.get("/api/sources")
def sources(): return {"stream": STREAM_OK, "toy": True, "camera": True, "video": True, "train_baseline": bool(TRAIN_IMGS), "models": a.models}


@app.get("/api/status")
def status():
    s = CUR["s"]
    if s is None: return {"state": "idle"}
    n = s.rec.n if s.rec else 0
    return {"state": s.status, "kind": s.kind, "arg": str(s.arg), "n": n, "target": s.n_target, "error": s.err, "done": bool(s.rec and s.rec.done), "ready": n >= 60 or bool(s.rec and s.rec.done and n > 0), "modes": s.modes}


@app.post("/api/start")
def api_start(kind: str = Form(...), arg: str = Form(""), modes: str = Form("")):
    if kind not in ("camera", "video", "stream", "toy"): return JSONResponse({"error": "알 수 없는 소스"}, 400)
    if kind == "stream" and not STREAM_OK: return JSONResponse({"error": "평가 스트림이 없습니다(data/yolo/stream_eval, configs/streams.json)"}, 400)
    if kind == "video" and not Path(arg).exists(): return JSONResponse({"error": f"파일이 없습니다: {arg}"}, 400)
    ms = [m for m in modes.split(",") if m in ("S0", "S1", "S2", "S3", "ES")] or None
    start(kind, arg, ms); return {"ok": True}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...), modes: str = Form("")):
    UP.mkdir(parents=True, exist_ok=True); name = re.sub(r"[^0-9A-Za-z._-]", "_", file.filename or "video.mp4"); p = UP / f"{int(time.time())}_{name}"
    with open(p, "wb") as f:
        while chunk := await file.read(1 << 20): f.write(chunk)
    ms = [m for m in modes.split(",") if m in ("S0", "S1", "S2", "S3", "ES")] or None
    start("video", str(p), ms); return {"ok": True, "path": str(p)}


@app.get("/api/trace")
def trace():
    s = CUR["s"]
    if s is None or s.rec is None: return JSONResponse({"N": 0, "idle": True})
    return JSONResponse(s.rec.trace())


@app.get("/api/frame/{mode}")
def frame(mode: str):
    s = CUR["s"]; v = s.last.get(mode) if s else None
    if v is None: return Response(status_code=204)
    ok, b = cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 80]); return Response(b.tobytes(), media_type="image/jpeg")


@app.get("/api/stream/{mode}")
def stream(mode: str):
    s0 = CUR["s"]

    def gen():
        prev = None
        while CUR["s"] is s0 and not s0.stop.is_set():
            v = s0.last.get(mode)
            if v is not None and v is not prev:
                prev = v; ok, b = cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok: yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b.tobytes() + b"\r\n"
            time.sleep(0.04)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/log")
def log(n: int = 200):
    f = ROOT / "logs/server.log"
    return JSONResponse({"server": f.read_text(encoding="utf8", errors="ignore").splitlines()[-n:] if f.exists() else []})


if a.source is not None:
    k = "camera" if a.source.isdigit() else a.source if a.source in ("toy", "stream") else "video"
    start(k, a.source, [m.strip() for m in a.modes.split(",")] if a.modes else None)
url = f"http://127.0.0.1:{a.port}"; print(f"콘솔: {url}  (서버: {srv_url}) · 종료: Ctrl+C", flush=True)
if not a.no_open: threading.Timer(1.0, lambda: webbrowser.open(url)).start()
uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
