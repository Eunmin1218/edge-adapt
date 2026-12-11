"""클라우드 서버 (Colab GPU). 엣지(노트북 CPU)가 인터넷 터널로 접속한다.
역할: (1) 오프로딩 프레임에 Teacher(yolo11m) 추론 (2) 후보 어댑터 검증용 Teacher 일치도 (3) 어댑터 학습 작업 (4) 엣지 실행 묶음 배포 (5) 서버 모니터링 화면.
실험(F1)과 같은 클래스·설정을 쓴다: Teacher = TorchDetector(teacher.pt, cuda), 검증·학습 = AdapterServer(SRV_KW)."""
import os, sys, io, json, time, threading, zipfile, base64, secrets, subprocess, glob, collections, uuid, traceback
ROOT = '/content/edge-adapt'; os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np, cv2
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import Response, HTMLResponse
import uvicorn
from src.server_core import AdapterServer, load_adapter_cfg, onnx_inits
from src.adapter_cfg import server_kwargs
from src.torch_detector import TorchDetector
from src.api import pack
from src.stream import load_stream

PORT = int(os.environ.get('EA_PORT', 8900))
TOKEN = os.environ.get('EA_TOKEN') or secrets.token_hex(6)
open('/content/ea_token.txt', 'w').write(TOKEN)
cfg = load_adapter_cfg()
SRV_KW = {**server_kwargs(cfg), **{k: cfg[k] for k in ('tau', 'epochs', 'lr', 'train_layers', 'batch', 'lrf', 'trainer')}}
SRV_KW['epochs'] = 30                                        # F1: --epochs 30
print('loading teacher / adapter server', flush=True)
TEACHER = TorchDetector(ROOT + '/models/teacher.pt', mode='none', device='cuda')
ADP = AdapterServer(Path(ROOT) / 'models/student.pt', Path(ROOT) / 'models/student.onnx', Path(ROOT) / 'models/teacher.pt', Path(ROOT) / 'runs/server_work/live', device='auto', **SRV_KW)
BASE = onnx_inits(Path(ROOT) / 'models/student.onnx')
try: GPU_NAME = subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
except Exception: GPU_NAME = 'GPU'

L = threading.Lock(); TRAIN_LOCK = threading.Lock(); T0 = time.time()
S = dict(log=collections.deque(maxlen=300), thumbs=collections.deque(maxlen=6), jobs={}, edges={}, gpu=collections.deque(maxlen=120),
         traffic=collections.deque(maxlen=120), lat=collections.deque(maxlen=200), agree=collections.deque(maxlen=30),
         n_teacher=0, n_agree=0, n_train=0, bin=0, bout=0, sec_in=0, sec_out=0, sec_req=0)


def log(kind, msg, edge=''):
    with L: S['log'].append(dict(ts=round(time.time() - T0, 1), k=kind, e=edge, s=msg))


def traffic(nin, nout):
    with L: S['bin'] += nin; S['bout'] += nout; S['sec_in'] += nin; S['sec_out'] += nout; S['sec_req'] += 1


def sampler():                                               # 1초마다 GPU 상태와 초당 트래픽을 기록
    while True:
        try:
            q = subprocess.run('nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits',
                               shell=True, capture_output=True, text=True, timeout=3).stdout.strip().split(',')
            g = dict(util=float(q[0]), mem=float(q[1]), memt=float(q[2]), temp=float(q[3]), pw=float(q[4]))
        except Exception: g = dict(util=0, mem=0, memt=1, temp=0, pw=0)
        with L:
            g['ts'] = round(time.time() - T0, 1); S['gpu'].append(g)
            S['traffic'].append(dict(ts=g['ts'], i=S['sec_in'], o=S['sec_out'], r=S['sec_req'])); S['sec_in'] = S['sec_out'] = S['sec_req'] = 0
        time.sleep(1)


threading.Thread(target=sampler, daemon=True).start()
app = FastAPI()


def auth(req: Request):
    t = req.headers.get('x-token') or req.query_params.get('token')
    if t != TOKEN: raise HTTPException(401, 'bad token')
    return req.headers.get('x-edge', 'edge')


def dec(b): return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


@app.get('/health')
def health(): return {'ok': True, 'gpu': GPU_NAME}


_BUNDLE = {}


@app.get('/bundle/code.zip')
def bundle_code(req: Request):
    auth(req)
    if 'code' not in _BUNDLE:
        b = io.BytesIO()
        with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
            files = glob.glob('src/*.py') + glob.glob('configs/*.json') + glob.glob('data/src60/*.jpg') + \
                ['models/student.onnx', 'models/student.pt', 'results/envad_dev_g1.pkl', 'scripts/edge_live.py', 'scripts/edge_ui.html']
            for f in files:
                if f.endswith('envad_dev_g1.pkl'): continue
                z.write(f, f)
            # 저장 어댑터 파일(213MB)은 서명 계산용 원본 프레임을 담고 있다. 엣지와 같은 StatAligner(같은 학생 모델·같은 소스 60장)로 서명을 미리 계산해 서명+어댑터만 보낸다
            import pickle
            from src.stat_align import StatAligner
            _c = [cv2.imread(f) for f in sorted(glob.glob('data/src60/*.jpg'))]; _src = [_c[i] for i in np.linspace(0, len(_c) - 1, 60).astype(int)]
            _sa = StatAligner('models/student.pt', _src)
            z.writestr('results/envad_dev_g1.pkl', pickle.dumps([(e_, {'__sig__': _sa.signature(fr_)}, ad_) for e_, fr_, ad_ in pickle.load(open('results/envad_dev_g1.pkl', 'rb'))]))
        _BUNDLE['code'] = b.getvalue()
    log('BUNDLE', 'edge code bundle %.1f MB' % (len(_BUNDLE['code']) / 1e6)); traffic(0, len(_BUNDLE['code']))
    return Response(_BUNDLE['code'], media_type='application/zip')


@app.get('/bundle/stream/{name}.zip')
def bundle_stream(name: str, req: Request):
    auth(req)
    if name not in _BUNDLE:
        import re
        segs = json.load(open('configs/streams.json'))[name]
        items = load_stream(Path(ROOT) / 'data/yolo' / ('stream_' + re.sub(r'_(s50|L[0-9])$', '', name)), segs, multiple=50)
        b = io.BytesIO(); meta = []
        with zipfile.ZipFile(b, 'w', zipfile.ZIP_STORED) as z:
            for i, it in enumerate(items):
                z.write(str(it.path), '%05d.jpg' % i)
                gb, gc = it.gt; meta.append(dict(env=it.env, b=np.asarray(gb).round(1).tolist(), c=np.asarray(gc).astype(int).tolist()))
            z.writestr('meta.json', json.dumps(meta))
        _BUNDLE[name] = b.getvalue()
    log('BUNDLE', 'demo stream %s %.1f MB' % (name, len(_BUNDLE[name]) / 1e6)); traffic(0, len(_BUNDLE[name]))
    return Response(_BUNDLE[name], media_type='application/zip')


@app.post('/v1/teacher')
async def teacher(req: Request):
    edge = auth(req); raw = await req.body(); t0 = time.time()
    img = dec(raw); r = TEACHER.infer(img); ms = (time.time() - t0) * 1000
    out = json.dumps(dict(boxes=np.asarray(r['boxes'], float).round(1).tolist(), scores=np.asarray(r['scores'], float).round(3).tolist(),
                          cls=np.asarray(r['cls']).astype(int).tolist(), ms=round(ms, 1))).encode()
    traffic(len(raw), len(out))
    th = cv2.imencode('.jpg', cv2.resize(img, (320, 200)), [cv2.IMWRITE_JPEG_QUALITY, 60])[1]
    bx = [[round(x / 2, 1) for x in b] + [round(float(s), 2), int(c)] for b, s, c in zip(np.asarray(r['boxes']).reshape(-1, 4), r['scores'], r['cls']) if s >= 0.3]
    with L:
        S['n_teacher'] += 1; S['lat'].append(round(ms, 1))
        S['thumbs'].append(dict(ts=round(time.time() - T0, 1), e=edge, img=base64.b64encode(th.tobytes()).decode(), boxes=bx, kb=round(len(raw) / 1024, 1), ms=round(ms, 1), f=req.headers.get('x-frame', '')))
    log('TEACHER', 'f=%s %d B in → %d boxes (%.0f ms GPU)' % (req.headers.get('x-frame', '?'), len(raw), len(bx), ms), edge)
    return Response(out, media_type='application/json')


@app.post('/v1/agree')
async def agree(req: Request):
    edge = auth(req); raw = await req.body(); d = json.loads(raw); t0 = time.time()
    fr = [dec(base64.b64decode(x)) for x in d['frames']]
    dets = [(np.asarray(b, float).reshape(-1, 4), np.asarray(s, float), np.asarray(c, int)) for b, s, c in d['dets']]
    fn = {'f1': ADP.agreement_f1, 'map': ADP.agreement_map}.get(d.get('kind'), ADP.agreement)
    a = float(fn(fr, dets)); ms = (time.time() - t0) * 1000; out = json.dumps(dict(a=a, ms=round(ms, 1))).encode()
    traffic(len(raw), len(out))
    with L: S['n_agree'] += 1; S['agree'].append(dict(ts=round(time.time() - T0, 1), a=round(a, 3), n=len(fr), tag=d.get('tag', '')))
    log('VERIFY', 'Teacher agreement(%s) on %d held-out frames = %.3f (%s, %.0f ms)' % (d.get('kind'), len(fr), a, d.get('tag', ''), ms), edge)
    return Response(out, media_type='application/json')


@app.post('/v1/train')
async def train(req: Request):
    edge = auth(req); raw = await req.body(); d = json.loads(raw)
    fr = [dec(base64.b64decode(x)) for x in d['frames']]; env = d.get('env', 0); jid = uuid.uuid4().hex[:8]
    traffic(len(raw), 0)
    with L: S['jobs'][jid] = dict(id=jid, e=edge, env=env, n=len(fr), state='queued', t0=time.time(), sec=None, kb=None)

    def run():
        with TRAIN_LOCK:
            with L: S['jobs'][jid]['state'] = 'training'; S['jobs'][jid]['t0'] = time.time()
            log('TRAIN', 'job %s: env=%s, %d frames → Teacher pseudo-labels + adapter distillation' % (jid, env, len(fr)), edge)
            try:
                ad = ADP(fr, env); pk = pack(ad, BASE, 'pack4')
                with L: j = S['jobs'][jid]; j.update(state='done', sec=round(time.time() - j['t0'], 1), kb=round(len(pk) / 1024, 1), raw=pk); S['n_train'] += 1
                log('TRAIN', 'job %s done %.1fs, adapter %.1f KB (pack4)' % (jid, S['jobs'][jid]['sec'], len(pk) / 1024), edge)
            except Exception:
                with L: S['jobs'][jid]['state'] = 'error'
                log('ERROR', traceback.format_exc()[-300:], edge)
    threading.Thread(target=run, daemon=True).start()
    return {'job': jid}


@app.get('/v1/job/{jid}')
def job(jid: str, req: Request):
    auth(req)
    with L: j = dict(S['jobs'].get(jid, {'state': 'missing'}))
    out = {k: v for k, v in j.items() if k != 'raw'}
    if j.get('state') == 'done' and j.get('raw') is not None and req.query_params.get('fetch') == '1':
        out['adapter'] = base64.b64encode(j['raw']).decode(); traffic(0, len(j['raw']))
    return out


@app.post('/v1/video')
async def video(req: Request):
    auth(req); raw = await req.body(); name = os.path.basename(req.query_params.get('name', 'demo.mp4'))
    d = '/content/gd/MyDrive/edge_res/demo_videos' if os.path.isdir('/content/gd/MyDrive/edge_res') else '/content/demo_videos'
    os.makedirs(d, exist_ok=True); open(os.path.join(d, name), 'wb').write(raw)
    log('VIDEO', 'demo recording saved %s (%.1f MB)' % (os.path.join(d, name), len(raw) / 1e6)); return {'path': os.path.join(d, name)}


@app.post('/v1/beat')
async def beat(req: Request):
    edge = auth(req); d = json.loads(await req.body()); d['seen'] = time.time()
    with L: S['edges'][edge] = d
    return {'ok': True}


@app.get('/v1/state')
def state(req: Request):
    auth(req); now = time.time()
    with L:
        jobs = [{k: v for k, v in j.items() if k != 'raw'} for j in list(S['jobs'].values())[-10:]]
        for j in jobs:
            if j['state'] == 'training': j['el'] = round(now - j['t0'], 1)
        lat = sorted(S['lat'])
        return dict(gpu_name=GPU_NAME, up=round(now - T0), gpu=list(S['gpu']), traffic=list(S['traffic']), log=list(S['log'])[-120:], thumbs=list(S['thumbs']),
                    jobs=jobs, agree=list(S['agree']), edges={k: dict(v, age=round(now - v['seen'], 1)) for k, v in S['edges'].items()},
                    n_teacher=S['n_teacher'], n_agree=S['n_agree'], n_train=S['n_train'], bin=S['bin'], bout=S['bout'],
                    p50=lat[len(lat) // 2] if lat else None, p95=lat[int(len(lat) * .95)] if lat else None)


@app.get('/', response_class=HTMLResponse)
@app.get('/dashboard', response_class=HTMLResponse)
def dash(): return open(ROOT + '/scripts/server_ui.html', encoding='utf-8').read()


print('SERVER READY token', TOKEN, flush=True)
uvicorn.run(app, host='0.0.0.0', port=PORT, log_level='warning')
