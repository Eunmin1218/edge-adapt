"""콘솔(web/index.html)용 트레이스 기록기. 같은 프레임을 5개 구성(S0/S1/S2/S3/ES)에 흘리며 프레임마다 측정값을 쌓고,
프런트가 읽는 형식(JSON)으로 바꾼다. 서버 시간·바이트·검증 점수는 StreamRunner 이벤트(실측)에서 가져온다.
S0 적응 없음 / S1 엣지 통계 정렬만(서버 없음, 레지스트리 없음) / S2 S1 + 환경 어댑터 재사용 / S3 제안(V7q, 서버 검증) / ES EdgeSync-lite."""
import time, threading
import numpy as np
from .mapeval import evaluate
from .sim import StreamRunner, Policy

MODES = ["S0", "S1", "S2", "S3", "ES"]
FPS = 10


def build_runners(det_factory, student_pt, source_frames, server, win=50, budget=8, edge_delay=13, codec="pack4", modes=MODES):
    from .v7_agent import make_v7_runner
    R = {}
    for m in modes:
        det = det_factory()
        if m == "S0": R[m] = StreamRunner(det, Policy("none"), None, win=win, use_registry=False)
        elif m == "ES": R[m] = StreamRunner(det, Policy("edgesync"), server, selector="edgesync", budget=budget, win=win, use_registry=False, probe_fn=getattr(server, "probe_fn", None) or (lambda f, d: 1.0))
        elif m == "S1": R[m] = make_v7_runner(det, student_pt, source_frames, None, budget=budget, win=win, edge_delay=edge_delay, codec=codec, best=True, use_registry=False)
        elif m == "S2": R[m] = make_v7_runner(det, student_pt, source_frames, None, budget=budget, win=win, edge_delay=edge_delay, codec=codec, best=True)
        else: R[m] = make_v7_runner(det, student_pt, source_frames, server, budget=budget, win=win, edge_delay=edge_delay, codec=codec, best=True)
    return R


class Recorder:
    def __init__(self, runners, win=50, has_gt=True, realtime=False):
        self.R, self.win, self.has_gt, self.realtime = runners, win, has_gt, realtime
        self.lock = threading.Lock(); self.n = 0; self.env = []; self.lum = []; self.sigd = []; self.infer_ms = []
        self.ser = {m: [] for m in runners}; self.upkb = {m: [] for m in runners}; self.dnkb = {m: [] for m in runners}; self.conf = {m: [] for m in runners}
        self.ndet = {m: [] for m in runners}; self._u = {m: 0.0 for m in runners}; self._d = {m: 0.0 for m in runners}; self._cur = {m: float("nan") for m in runners}
        self.done = False; self.t_start = time.time()

    def step(self, img, gt=None, env=None):
        t0 = time.perf_counter()
        for m, r in self.R.items(): r.step(img, gt, env)
        ms = (time.perf_counter() - t0) * 1000 / max(len(self.R), 1)
        with self.lock:
            self.env.append(env); self.lum.append(float(img.mean()) / 255); self.infer_ms.append(ms); self.n += 1
            sd = self.R.get("S3", next(iter(self.R.values()))).sig_dist; self.sigd.append(0.0 if sd is None else float(sd))
            for m, r in self.R.items():
                if self.n % self.win == 0:
                    sl = slice(-self.win, None)
                    if self.has_gt:
                        v = evaluate(r.preds[sl], r.gts[sl], 6, iou_thrs=[0.5])["map50"]
                    else: v = float(np.mean([f[1] for f in r.fbuf[sl]]))
                    self._cur[m] = float("nan") if v is None else float(v)
                self.ser[m].append(self._cur[m])
                self.upkb[m].append((r.up - self._u[m]) / 1024); self.dnkb[m].append((r.down - self._d[m]) / 1024); self._u[m], self._d[m] = r.up, r.down
                d = r.last_det; sc = d["scores"] if d is not None else []
                self.ndet[m].append(int(len(sc))); self.conf[m].append(float(np.mean(sc)) if len(sc) else 0.0)

    # ---------- 프런트 형식으로 변환
    def _cycles(self, ev, a, b):
        """구간 [a,b) 안에서 시작된 서버 왕복(tx → srv → rx → apply/reject)을 이벤트 순서대로 짝지어 프런트의 cycle 로 만든다. 시각은 프레임 단위(실측 초 × 실효 fps)."""
        txs = [e for e in ev if e[0] == "tx"]; srvs = [e for e in ev if e[0] == "srv"]; rxs = [e for e in ev if e[0] == "rx"]; svs = [e for e in ev if e[0] == "sv"]; fin = [e for e in ev if e[0] in ("apply", "reject")]
        out = []; fps = self.fps_eff()
        for k, tx in enumerate(txs):
            if not (a <= tx[1] < b): continue
            sr = srvs[k] if k < len(srvs) else None; rx = rxs[k] if k < len(rxs) else None; sv = svs[k] if k < len(svs) else None; f = fin[k] if k < len(fin) else None
            srv0 = tx[1] + 1; srv1 = srv0 + max(1, int(round((sr[2] if sr else 1) * fps)))
            dnKB = (rx[2] / 1024) if rx else 0.0; down = max(rx[1] if rx else srv1 + 2, srv1 + 1); cloud = max(f[1] if f else down, down)
            out.append({"up": tx[1], "upDur": 1, "srv0": srv0, "srv1": srv1, "down": down, "cloud": cloud, "reject": bool(f and f[0] == "reject"), "nf": tx[3], "upKB": tx[2] / 1024, "dnKB": dnKB,
                        "flip": 0.0, "conf": float(sv[2]) if sv else 0.0, "ho": float(sv[3] - sv[2]) if sv else 0.0, "l0": float(sr[3]) if sr and len(sr) > 3 else 0.0, "kept": [0] * 6, "boxes": 0})
        return out

    def _episodes(self, m, N):
        r = self.R[m]; ev = r.events; env = self.env; out = []
        if any(e is not None for e in env):                                   # 환경 정답이 있는 스트림: 환경 경계마다 에피소드
            segs, s = [], 0
            for i in range(1, len(env) + 1):
                if i == len(env) or env[i] != env[s]:
                    if env[s] is not None: segs.append((s, i, env[s]))
                    s = i
            seen, idx = {"clear"}, 0
            for (a, b, name) in segs[1:]:
                idx += 1; rev = name in seen; seen.add(name); e = {"env": name, "tc": a, "td": None, "rev": rev, "cycles": [], "idx": idx}
                if m == "S0": out.append(e); continue
                for x in [x for x in ev if len(x) > 1 and a <= x[1] < b]:
                    if x[0] in ("edge", "switch") and e.get("edgeApply") is None: e["edgeApply"] = x[1]; e["reuse"] = (x[0] == "switch")
                    if x[0] in ("edge", "switch", "trigger", "fc", "probe", "tx") and e["td"] is None: e["td"] = x[1]
                if e["td"] is None: e["td"] = e.get("edgeApply") or a
                e["cycles"] = self._cycles(ev, a, b); out.append(e)
        elif m != "S0":                                                       # 카메라·영상(정답 없음): 엣지가 환경 변화를 감지한 시점마다 에피소드. t_change 는 알 수 없어 감지 시점으로 둔다
            det = [x for x in ev if x[0] in ("edge", "switch")]; starts = []
            for x in det:
                if not starts or x[1] - starts[-1][1] > self.win: starts.append(x)
            for k, x in enumerate(starts):
                b = starts[k + 1][1] if k + 1 < len(starts) else 10 ** 9
                out.append({"env": f"scene#{k + 1}", "tc": x[1], "td": x[1], "rev": x[0] == "switch", "cycles": self._cycles(ev, x[1], b), "idx": k + 1, "edgeApply": x[1], "reuse": x[0] == "switch"})
        if not out: out.append({"env": "baseline", "tc": 0, "td": 0, "rev": False, "cycles": [], "idx": 0})    # 아직 변화가 없을 때도 화면이 비지 않게 하는 시작 에피소드
        return out

    def fps_eff(self):
        return max(1.0, min(60.0, self.n / max(time.time() - self.t_start, 1e-3))) if self.realtime else float(FPS)

    def trace(self):
        with self.lock:
            N = self.n; ENV = []; s = 0; env = self.env
            for i in range(1, N + 1):
                if i == N or env[i] != env[s]: ENV.append({"n": env[s] or "live", "a": s, "b": i}); s = i
            detects = [e[1] for e in self.R.get("S3", next(iter(self.R.values()))).events if e[0] in ("edge", "switch")][:200]
            T = {"N": N, "done": self.done, "ENVS": ENV, "lum": self.lum, "cus": self.sigd, "detects": detects, "inferMs": self.infer_ms, "has_gt": self.has_gt, "modes": list(self.R), "fps": self.fps_eff(),
                 "SER": {m: [None if np.isnan(v) else v for v in self.ser[m]] for m in self.R}, "UPK": {m: [x * 8 * FPS for x in self.upkb[m]] for m in self.R}, "DNK": {m: [x * 8 * FPS for x in self.dnkb[m]] for m in self.R},
                 "NDET": self.ndet, "CONF": self.conf, "EV": {}}
            for m in self.R: T["EV"][m] = self._episodes(m, N)
            T["STATE"] = {m: r.state for m, r in self.R.items()}
            T["EVENTS"] = {m: [[(float(x) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, (int, np.integer)) else x) for x in e if not isinstance(x, (list, tuple, np.ndarray, dict))] for e in r.events[-400:]] for m, r in self.R.items()}
            return T
