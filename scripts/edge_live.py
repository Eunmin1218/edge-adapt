"""엣지 노드 (노트북 CPU). 학생 모델(yolo11n ONNX, CPU)로 매 프레임 검출하고, 최종 구성(F1)의 적응 로직을 그대로 실행한다.
서버(Colab GPU)와는 인터넷 터널(HTTPS)로 통신: 오프로딩 프레임 → Teacher 결과, 후보 어댑터 검증, 어댑터 학습.
F1 과 다른 점은 통신이 진짜라는 것 하나: 오프로딩 결과는 실험처럼 5프레임 뒤에 쓰이며, 그때까지 도착하지 않으면 기다린다(대기 횟수·시간을 화면에 표시).
실행: python scripts/edge_live.py --server https://xxx.trycloudflare.com --token TOKEN [--source grad_eval | video.mp4 | cam:0]"""
import os, sys, io, json, time, threading, base64, ast, glob, argparse, zipfile, collections, traceback, webbrowser
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT))
# EA_OFFDEC=0: 시뮬레이터가 원본 프레임을 넘기고, 여기서 실험과 같은 JPEG q40 으로 부호화해 보낸다(서버 Teacher 가 보는 영상 = 실험과 동일, 전송 바이트 = 실측)
os.environ.update(EA_PREREG='results/envad_dev_g1.pkl', EA_START='1', EA_PREPRI='1', EA_OFFDEC='0')
import numpy as np, cv2, requests
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from src.common import CLASSES, IMG_W, IMG_H
from src.onnx_detector import OnnxDetector
from src.mapeval import evaluate
from src.server_core import onnx_inits
from src.api import unpack
from src.v7_agent import make_v7_runner
from src.stat_align import StatAligner
_sig0 = StatAligner.signature
StatAligner.signature = lambda self, frames: frames['__sig__'] if isinstance(frames, dict) and '__sig__' in frames else _sig0(self, frames)   # 서버가 미리 계산해 보낸 저장 어댑터 서명

ap = argparse.ArgumentParser()
ap.add_argument('--server', required=True); ap.add_argument('--token', required=True)
ap.add_argument('--source', default='grad_eval'); ap.add_argument('--pace', type=float, default=10); ap.add_argument('--port', type=int, default=8700)
ap.add_argument('--name', default=os.environ.get('COMPUTERNAME', 'edge-laptop')); ap.add_argument('--no-open', action='store_true')
A = ap.parse_args()
SRV = A.server.rstrip('/')
V7OPT = ('t0=None,srv_verify=True,sv_f1=True,sv_base=True,pre_bank=True,lf_margin=-5,rollback_margin=9.0,sv_margin=0.02,ho_n=6,'
         'env_thr=0.30,fast_n=5,fast_margin=0.05,off_n=15,off_lag=5,off_fuse=6,off_stop=True,off_adapt=True,off_pers=10,off_q=40')
PRELOAD_B = int(283.6 * 1024)                                  # 사전 저장 어댑터 8개(pack4) 크기, 실험에서 측정. 설치 때 1회 받는다
BASE = onnx_inits(ROOT / 'models/student.onnx')
SES = requests.Session(); SES.headers.update({'x-token': A.token, 'x-edge': A.name})
POOL = ThreadPoolExecutor(4)
L = threading.Lock(); STOP = threading.Event()
NET = dict(up=0, down=0, rtt=collections.deque(maxlen=60), waits=0, wait_ms=0.0, inflight=0, err=0, last_err='')


def http(method, path, body=None, timeout=60, **kw):
    """요청·응답 본문 바이트를 실측해 누적한다."""
    t0 = time.time()
    r = SES.request(method, SRV + path, data=body, timeout=timeout, **kw); r.raise_for_status()
    with L:
        NET['up'] += len(body) if body else 0; NET['down'] += len(r.content); NET['rtt'].append(round((time.time() - t0) * 1000, 1))
    return r


def jpg(img, q): return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1].tobytes()


class Lazy(dict):
    """서버 Teacher 결과. 시뮬레이터가 꺼내 쓰는 순간(전송 5프레임 뒤)까지 도착하지 않았으면 그때 기다린다."""
    def __init__(self, fut): super().__init__(); self._f = fut; self._ok = False

    def _w(self):
        if not self._ok:
            t0 = time.time(); r = self._f.result(); w = (time.time() - t0) * 1000
            if w > 5:
                with L: NET['waits'] += 1; NET['wait_ms'] += w
            dict.update(self, r); self._ok = True

    def __getitem__(self, k): self._w(); return dict.__getitem__(self, k)
    def get(self, k, d=None): self._w(); return dict.get(self, k, d)
    def __len__(self): self._w(); return dict.__len__(self)
    def __iter__(self): self._w(); return dict.__iter__(self)
    def keys(self): self._w(); return dict.keys(self)
    def items(self): self._w(); return dict.items(self)


CUR_T = [0]


def remote_teacher(img):                                       # 실험의 off_fn 과 같은 자리: q40 JPEG 로 보내고 Teacher 상자를 받는다
    b = jpg(img, 40); t = CUR_T[0]

    def call():
        with L: NET['inflight'] += 1
        try:
            d = http('POST', '/v1/teacher', b, headers={'x-frame': str(t), 'content-type': 'image/jpeg'}).json()
            return dict(boxes=np.asarray(d['boxes'], float).reshape(-1, 4), scores=np.asarray(d['scores'], float), cls=np.asarray(d['cls'], int), ms=d['ms'])
        except Exception as e:
            with L: NET['err'] += 1; NET['last_err'] = str(e)[:200]
            return dict(boxes=np.zeros((0, 4)), scores=np.zeros(0), cls=np.zeros(0, int))
        finally:
            with L: NET['inflight'] -= 1
    return Lazy(POOL.submit(call))


class RemoteJob:
    def __init__(self, jid):
        self.jid, self.status, self.info, self._r = jid, 'running', None, None; self.t_sub = CUR_T[0]
        threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        while not STOP.is_set():
            try:
                d = http('GET', '/v1/job/%s?fetch=1' % self.jid, timeout=30).json()
                if d.get('state') == 'done':
                    self._r = unpack(base64.b64decode(d['adapter']), BASE); self.info = dict(sec=d.get('sec')); self.status = 'done'; return
                if d.get('state') in ('error', 'missing'): self.status = 'error'; return
            except Exception as e:
                with L: NET['err'] += 1; NET['last_err'] = str(e)[:200]
            time.sleep(0.5)

    def ready(self):                                           # 실험과 같은 시점에 적용: 요청 후 apply_delay(100) 프레임이 지나고 결과도 도착했을 때 (늦으면 도착 시점)
        return self._r is not None and CUR_T[0] >= self.t_sub + 100
    def result(self): return self._r


class RemoteServer:
    """시뮬레이터가 서버 객체에 기대하는 인터페이스(__call__, agreement_*)를 HTTP 로 연결한다."""
    last_info = None; last_bytes = None

    def __call__(self, frames, env_id):
        body = json.dumps(dict(env=int(env_id) if env_id is not None else 0, frames=[base64.b64encode(jpg(f, 95)).decode() for f in frames])).encode()
        return RemoteJob(http('POST', '/v1/train', body).json()['job'])

    def _agree(self, kind, frames, dets):
        body = json.dumps(dict(kind=kind, frames=[base64.b64encode(jpg(f, 95)).decode() for f in frames],
                               dets=[[np.asarray(b, float).round(1).tolist(), np.asarray(s, float).round(3).tolist(), np.asarray(c).astype(int).tolist()] for b, s, c in dets])).encode()
        return float(http('POST', '/v1/agree', body).json()['a'])

    def agreement_f1(self, frames, dets): return self._agree('f1', frames, dets)
    def agreement_map(self, frames, dets): return self._agree('map', frames, dets)
    def agreement(self, frames, dets): return self._agree('rec', frames, dets)


_clear = [cv2.imread(f) for f in sorted(glob.glob(str(ROOT / 'data/src60/*.jpg')))]
SRC = [_clear[i] for i in np.linspace(0, len(_clear) - 1, 60).astype(int)]
ST = {}


def reset(src):
    ST.clear(); ST.update(status='loading', source=src, n=0, t=-1, frames=[], windows=[], events=[], img=None, boxes=[], gt=None, has_gt=False,
                          fps=0.0, ms=0.0, label='-', kind='-', state='-', sig=None, offloading=False, n_off=0, final=None, err=None,
                          server=SRV, device='CPU · onnxruntime', preload=PRELOAD_B)


def frames_of(src):
    if src.startswith('cam:') or src.endswith(('.mp4', '.avi', '.mov', '.mkv')):
        cap = cv2.VideoCapture(int(src[4:]) if src.startswith('cam:') else src); fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = 1 if src.startswith('cam:') else max(1, int(round(fps / 10))); i = 0
        n = 0 if src.startswith('cam:') else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / step)
        with L: ST['n'] = n
        while not STOP.is_set():
            ok, f = cap.read()
            if not ok: break
            if i % step == 0: yield cv2.resize(f, (IMG_W, IMG_H)), None, None
            i += 1
        return
    d = ROOT / 'data/live_streams' / src
    if not (d / 'meta.json').exists():
        with L: ST['status'] = 'downloading demo stream'
        z = http('GET', '/bundle/stream/%s.zip' % src, timeout=600).content; d.mkdir(parents=True, exist_ok=True); zipfile.ZipFile(io.BytesIO(z)).extractall(d)
        with L: NET['down'] -= len(z)                           # 데모 영상 배포는 시스템 통신량이 아니므로 뺀다(카메라 대신 쓰는 입력)
    meta = json.load(open(d / 'meta.json'))
    with L: ST['n'] = len(meta)
    for i, m in enumerate(meta):
        if STOP.is_set(): break
        yield cv2.imread(str(d / ('%05d.jpg' % i))), (np.asarray(m['b'], float).reshape(-1, 4), np.asarray(m['c'], int)), m['env']


def _box(b, s, c, thr=0.3):
    b, s, c = np.asarray(b, float).reshape(-1, 4), np.asarray(s, float), np.asarray(c).astype(int); k = s >= thr
    return [[round(float(x), 1) for x in bb] + [round(float(ss), 2), int(cc)] for bb, ss, cc in zip(b[k], s[k], c[k])]


def _map(P, G):
    try:
        v = float(evaluate(P, G, len(CLASSES))['map50']); return None if v != v else round(v, 4)   # 정답 상자가 없는 윈도우는 NaN → None (화면 JSON 오류 방지)
    except Exception: return None


ENVCOL = {'fog': (180, 167, 154), 'rain': (246, 130, 59), 'dusk': (11, 158, 245), 'night': (241, 102, 99), 'clear': (252, 211, 125), 'source': (252, 211, 125)}


def overlay(img, boxes, lab, kind, t, n, fps, off, up, down):
    """시연 녹화용 프레임: 검출 상자 + 위쪽 환경 인식 막대 + 통신량. 화면(UI)과 같은 정보를 영상 한 장에 담는다."""
    v = cv2.resize(img, (960, 600)); s = 1.5
    for b in boxes:
        x0, y0, x1, y1 = [int(round(q * s)) for q in b[:4]]; cv2.rectangle(v, (x0, y0), (x1, y1), (240, 201, 76), 2)
        cv2.putText(v, '%s %.2f' % (CLASSES[b[5]], b[4]), (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 201, 76), 1, cv2.LINE_AA)
    bar = np.zeros((70, 960, 3), np.uint8); bar[:] = (16, 11, 7)
    col = next((c for k, c in ENVCOL.items() if k in str(lab).lower()), (125, 142, 158))
    cv2.rectangle(bar, (14, 18), (34, 38), col, -1)
    cv2.putText(bar, 'ENV  %s' % str(lab).upper(), (44, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 238, 232), 2, cv2.LINE_AA)
    cv2.putText(bar, {'stored': 'stored adapter', 'edge': 'edge-built adapter', 'source': 'source model'}.get(kind, ''), (46, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (158, 142, 125), 1, cv2.LINE_AA)
    cv2.putText(bar, 'frame %d%s  %.1f fps' % (t, '/%d' % n if n else '', fps), (360, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (225, 214, 203), 1, cv2.LINE_AA)
    cv2.putText(bar, 'UP %.2f MB   DOWN %.1f KB' % (up / 1048576, down / 1024), (360, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 201, 76), 1, cv2.LINE_AA)
    cv2.putText(bar, 'OFFLOAD -> CLOUD TEACHER' if off else 'EDGE ONLY', (700, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (36, 165, 245) if off else (128, 222, 74), 2, cv2.LINE_AA)
    return np.vstack([bar, v])


EVN = {'off': 'OFFLOAD', 'off_sus': 'SUSPECT', 'start_match': 'MATCH', 'prepri': 'MATCH', 'edge': 'EDGE-ADAPT', 'rx': 'ADAPTER RX', 'srvt': 'SERVER',
       'sv': 'VERIFY', 'svb': 'VERIFY', 'trigger': 'TRAIN REQ', 'tx': 'UPLINK', 'cancel': 'CANCEL', 'pb': 'SELECT', 't0off': 'T0'}


def run(src):
    try: _run(src)
    except Exception:
        with L: ST['status'] = 'error'; ST['err'] = traceback.format_exc()[-1500:]
        print(traceback.format_exc(), flush=True)


def _run(src):
    with L: reset(src)
    o = {k: ast.literal_eval(v) for k, v in (kv.split('=', 1) for kv in V7OPT.split(','))}; o['off_fn'] = remote_teacher
    det = OnnxDetector(ROOT / 'models/student.onnx')
    rn = make_v7_runner(det, ROOT / 'models/student.pt', SRC, RemoteServer(), budget=16, win=50, edge_delay=13, codec='pack4', apply_delay=100, seed=0, **o)
    names = list(getattr(rn, '_pre_names', []))

    def nm(j):
        idx = list(getattr(rn, '_pre_idx', []) or [])
        if j is None: return '-', '-'
        if j in idx and idx.index(j) < len(names): return str(names[idx.index(j)]), 'stored'
        return ('source', 'source') if j == 0 else ('edge#%d' % j, 'edge')
    P, G = [], []; ne = 0; t_last = time.time(); fps = 0.0
    rec_dir = ROOT / 'recordings'; rec_dir.mkdir(exist_ok=True)
    rec_name = '%s_%s.mp4' % (Path(src).stem.replace(':', ''), time.strftime('%Y%m%d_%H%M%S')); rec_path = rec_dir / rec_name
    VW = cv2.VideoWriter(str(rec_path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (960, 670))
    with L: ST['status'] = 'running'
    for i, (img, gt, env) in enumerate(frames_of(src)):
        if STOP.is_set(): break
        t0 = time.time(); CUR_T[0] = i
        rn.step(img, gt, env); ms = (time.time() - t0) * 1000
        p = rn.preds[-1]; P.append(p); G.append(gt)
        evs = rn.events[ne:]; ne = len(rn.events)
        lab, kind = nm(getattr(rn, 'cur_env', 0))
        s = np.asarray(p[1], float); s = s[s >= 0.25]
        with L:
            rec = dict(t=i, env=env, lab=lab, kind=kind, conf=round(float(s.mean()), 3) if len(s) else 0.0, nobj=int(len(s)),
                       up=NET['up'], down=NET['down'], off=int(any(e[0] == 'off' for e in evs)), ms=round(ms, 1))
        win = None
        if gt is not None and (i + 1) % 50 == 0:
            sl = slice(i - 49, i + 1); win = dict(w=(i + 1) // 50 - 1, env=env, v=_map(rn.preds[sl], G[sl]), all=_map(rn.preds, G))
        ok, jb = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        dt = time.time() - t_last; t_last = time.time(); fps = 0.85 * fps + 0.15 / max(dt, 1e-3) if i else 1 / max(dt, 1e-3)
        with L:
            ST['t'] = i; ST['frames'].append(rec); ST['img'] = base64.b64encode(jb.tobytes()).decode(); ST['boxes'] = _box(*p)
            ST['gt'] = None if gt is None else [[round(float(x), 1) for x in b] + [int(c)] for b, c in zip(gt[0], gt[1])]; ST['has_gt'] = gt is not None
            for e in evs:
                if e[0] in ('tx', 'pb'): continue
                ST['events'].append(dict(t=i, k=EVN.get(e[0], e[0].upper()), s=' '.join(str(x) for x in e[2:])[:120]))
            if win: ST['windows'].append(win)
            ST.update(fps=round(fps, 2), ms=round(ms, 1), label=lab, kind=kind, state=str(getattr(rn, 'state', '')), sig=round(float(getattr(rn, 'sig_dist', 0) or 0), 3),
                      offloading=bool(getattr(rn, 'off_left', 0) > 0 or NET['inflight'] > 0), n_off=int(getattr(rn, 'off_count', 0)), pending=rn.pending is not None,
                      net=dict(up=NET['up'], down=NET['down'], rtt=list(NET['rtt'])[-1] if NET['rtt'] else None, rtt_med=float(np.median(NET['rtt'])) if NET['rtt'] else None,
                               waits=NET['waits'], wait_ms=round(NET['wait_ms']), inflight=NET['inflight'], err=NET['err'], last_err=NET['last_err']))
        VW.write(overlay(img, _box(*p), lab, kind, i, ST.get('n', 0), fps, ST['offloading'], NET['up'], NET['down']))
        if A.pace > 0:
            w = 1.0 / A.pace - (time.time() - t0)
            if w > 0: time.sleep(w)
    fin = None
    try:
        r = rn.result()
        if G and all(g is not None for g in G): fin = dict(v=_map(r['preds'], r['gts']), up=NET['up'], down=NET['down'])
    except Exception: print(traceback.format_exc(), flush=True)
    VW.release()
    with L: ST['status'] = 'stopped' if STOP.is_set() else 'done'; ST['final'] = fin; ST['video'] = str(rec_path)
    try:                                                        # 시연 녹화를 서버로 올려 Drive(edge_res/demo_videos)에 저장. 시스템 통신량이 아니므로 집계에서 뺀다
        raw = rec_path.read_bytes(); r = SES.post(SRV + '/v1/video?name=' + rec_name, data=raw, timeout=600); r.raise_for_status()
        with L: ST['video_saved'] = r.json().get('path')
    except Exception as e:
        with L: ST['video_saved'] = 'upload failed: %s (local copy: %s)' % (str(e)[:100], rec_path)


def beat():                                                     # 서버 화면에 이 엣지의 상태를 1초마다 알린다
    while True:
        try:
            with L: d = dict(fps=ST.get('fps'), t=ST.get('t'), n=ST.get('n'), label=ST.get('label'), kind=ST.get('kind'), status=ST.get('status'),
                             up=NET['up'], down=NET['down'], source=ST.get('source'), device=ST.get('device'))
            SES.post(SRV + '/v1/beat', data=json.dumps(d), timeout=5)
        except Exception: pass
        time.sleep(1)


HTML = (ROOT / 'scripts/edge_ui.html').read_text(encoding='utf-8')


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ct='application/json'):
        b = body if isinstance(body, bytes) else body.encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', ct); self.send_header('Cache-Control', 'no-store'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path in ('/', '/index.html'): return self._send(200, HTML, 'text/html; charset=utf-8')
        if u.path == '/state':
            fi, ei, wi = (int(q.get(k, ['0'])[0]) for k in ('f', 'e', 'w'))
            with L:
                d = {k: v for k, v in ST.items() if k not in ('frames', 'events', 'windows')}
                d.update(frames=ST.get('frames', [])[fi:fi + 600], events=ST.get('events', [])[ei:ei + 300], windows=ST.get('windows', [])[wi:])
            return self._send(200, json.dumps(d))
        if u.path == '/start':
            STOP.set(); time.sleep(0.4); STOP.clear()
            threading.Thread(target=run, args=(q.get('src', [A.source])[0],), daemon=True).start(); return self._send(200, '{"ok":true}')
        if u.path == '/stop': STOP.set(); return self._send(200, '{"ok":true}')
        self._send(404, '{}')


reset(A.source); ST['status'] = 'idle'
print('server health:', SES.get(SRV + '/health', timeout=20).json(), flush=True)
threading.Thread(target=beat, daemon=True).start()
url = 'http://localhost:%d/' % A.port
print('EDGE UI:', url, flush=True)
if not A.no_open: threading.Timer(1.0, lambda: webbrowser.open(url)).start()
ThreadingHTTPServer(('127.0.0.1', A.port), H).serve_forever()
