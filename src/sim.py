"""엣지 모사 스트림 실행기. 한 프레임씩 step() 으로 진행하므로 (1) 오프라인 실험(run_stream)과 (2) 실시간 데모(여러 에이전트를 같은 프레임에 동시 실행)가 같은 코드를 쓴다.
정책(Policy)은 '언제 서버에 요청하는가'만 다르고, 선별·서버 학습·적용 지연·롤백은 모든 정책이 동일하다.
server(frames_bgr, env_id) 의 반환: dict(어댑터) → apply_delay 프레임 뒤 적용(시뮬레이션) / 핸들(ready(), result(), status) → 준비되는 즉시 적용(실시간 데모)."""
import os, time
import numpy as np, cv2
from .signals import FrameSignal, window_features, ALL_COLS
from .selectors import STRATEGIES, frame_uncertainty, frame_embedding, frame_entropy
from .env import env_signature, EnvRegistry
from .mapeval import windowed_map, windowed_pr
from .delta_codec import encode as codec_encode, decode as codec_decode


def ship(ad, base, mode="auto"):
    """서버가 만든 어댑터를 실제 전송 형식으로 부호화했다가 엣지에서 복원한다. 반환: (엣지가 적용할 어댑터, 전송 바이트). 양자화 오차가 성능에 반영된다. base 가 없으면 FP16 크기만 계산."""
    if base is None or ad is None or len(ad) == 0: return ad, (adapter_bytes(ad) if ad else 0)
    raw = codec_encode(ad, base, mode); return codec_decode(raw, base), len(raw)


def adapter_bytes(ad):
    return int(sum(np.asarray(v).astype(np.float16).nbytes for v in ad.values()))     # 전송은 FP16 기준


def wire(frames, q=80, scale=1.0):
    """전송 시뮬레이션: (축소 후) JPEG 부호화 -> 복호 -> 원래 크기로 복원. 반환 (서버가 받는 프레임, 바이트)"""
    out, nb = [], 0
    for f in frames:
        g = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else f
        ok, buf = cv2.imencode('.jpg', g, [cv2.IMWRITE_JPEG_QUALITY, int(q)]); nb += len(buf); d = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        out.append(cv2.resize(d, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR) if scale != 1.0 else d)
    return out, nb


def jpeg_bytes(bgr, q=80):
    return len(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])[1])


class Policy:
    """should_trigger(t, wf) -> bool.  kind: none | periodic | ams | drift | edgesync
    edgesync(EdgeSync-lite): wf = [Teacher 일치도]. 최근 10개 윈도우 최대 일치도 - 현재 일치도 = 긴급도 d, d >= theta 이면 갱신 요청 (단일 엣지에서는 논문의 '엣지 간 긴급도 순위'가 임계값 판정으로 축소됨)."""
    def __init__(self, kind, period=100, drift_model=None, consec=2, cooldown=100, cols=ALL_COLS, gain=20.0, probe_n=4, theta=0.15, cp=True):
        self.gain = gain; self.probe_n, self.theta = probe_n, theta; self.hist = []; self.prob = 0.0; self.urgency = 0.0
        self.kind, self.period, self.model, self.consec, self.cooldown, self.cols = kind, period, drift_model, consec, cooldown, cols
        self.hits, self.last = 0, -10**9
        self.cp, self.first_hit = cp, None          # cp: 선별 후보를 "처음 드리프트로 판정된 윈도우 이후" 프레임으로 제한(변화 시점 이전의 정상 프레임이 예산을 쓰지 않게 함)

    def should_trigger(self, t, wf):
        if self.kind == "none":
            return False
        if self.kind == "periodic":
            return (t + 1) % self.period == 0
        if self.kind == "ams":     # AMS-lite: 장면 변화가 클수록 갱신 간격을 줄인다 (wf[0] = 윈도우 평균 프레임 변화량)
            gap = self.period / (1.0 + self.gain * wf[0])
            if t - self.last >= gap:
                self.last = t; return True
            return False
        if self.kind == "edgesync":
            ref = max(self.hist[-10:]) if self.hist else wf[0]; self.hist.append(float(wf[0])); self.urgency = float(ref - wf[0])
            if self.urgency >= self.theta and t - self.last >= self.cooldown:
                self.last = t; self.hist = []; return True
            return False
        if self.kind == "drift":
            self.prob = float(self.model.predict_proba(wf[None])[0, 1]) if hasattr(self.model, "predict_proba") else float(self.model.predict(wf[None])[0])
            hit = self.model.predict(wf[None])[0] == 1
            if hit and self.hits == 0: self.first_hit = t
            self.hits = self.hits + 1 if hit else 0
            if self.hits >= self.consec and t - self.last >= self.cooldown:
                self.last = t; self.hits = 0; return True
        return False


def _apply(detector, ad):
    """{} 는 기본(적응 전) 가중치로 복귀."""
    if ad is None or len(ad) == 0:
        detector.reset_adapter()
    else:
        detector.apply_adapter(ad)


class StreamRunner:
    """한 엣지 에이전트. step(img, gt, env) 를 프레임마다 호출한다. state 는 UI 표시용(영문 키):
    static | normal | drift | adapting | offline | recovered | switched | rollback | error"""
    def __init__(self, detector, policy, server, selector="hybrid", budget=16, win=50, pool_size=100, apply_delay=50, rollback_margin=0.05,
                 use_registry=True, seed=0, n_cls=6, env_thr=0.08, probe_fn=None, verify_margin=None, edge_fn=None, edge_sig=None, sig_thr=0.25, gate_margin=0.08, edge_n=12, fast_n=0, fast_margin=0.1, verify_edge=False, agree_thr=None, confirm=False, min_post=0, probe_n=6, probe_q=80, probe_scale=1.0, train_q=80, codec="auto", heldout=False, edge_delay=0, conf_tie=0.0, t0=None, lf_verify=False, lf_margin=0.0, gate_since=False, fc_margin=None, srv_trust=False, srv_all=False, lf_or=False, srv_verify=False, ho_n=2, ho_boxes=0, sv_f1=False, sv_margin=0.0, sv_map=False, sv_base=False, pre_bank=False, pre_blend=False, off_fn=None, off_n=0, off_stride=1, off_q=40, off_lag=0, off_m=0.03, off_cap=1e12, off_n2=0, off_stop=False, off_hold=0, off_fuse=0, off_adapt=False, off_pers=0, off_m2=0.06):
        self.fc_margin, self.ref_fc = fc_margin, None
        self.off_fn, self.off_n, self.off_stride, self.off_q, self.off_lag, self.off_m, self.off_cap, self.off_n2, self.off_stop, self.off_hold = off_fn, off_n, max(1, off_stride), off_q, off_lag, off_m, off_cap, off_n2, off_stop, off_hold
        self.off_fuse = off_fuse
        self.off_left, self.off_bytes, self.off_sus, self.off_ready, self.off_cur, self._off_unm, self.off_count = 0, 0, False, [], None, False, 0
        self.off_adapt, self.off_ref, self.off_ct = off_adapt, None, None
        self.off_pers, self.off_m2, self._off_run = off_pers, off_m2, 0
        self.srv_trust, self.srv_all, self.lf_or = srv_trust, srv_all, lf_or; self.srv_verify, self.ho_n, self.ho_boxes = srv_verify, ho_n, ho_boxes; self.sv_f1, self.sv_margin, self.sv_map, self.sv_base = sv_f1, sv_margin, sv_map, sv_base; self.pre_bank, self.cur_pre, self.reg_pre, self.pre_blend = pre_bank, None, {}, pre_blend; self.t0, self.lf_verify, self.lf_margin, self.gate_since = t0, lf_verify, lf_margin, gate_since; self.t0_S, self.t0_on, self.t0_calm = 0.0, False, 0
        self.conf_tie = conf_tie; self.edge_delay, self.edge_ready = edge_delay, None
        self.heldout, self.train_t = heldout, set()
        self.probe_n, self.probe_q, self.probe_scale, self.train_q, self.codec = probe_n, probe_q, probe_scale, train_q, codec
        self.min_post, self.want = min_post, None
        self.confirm, self.confirm_at = confirm, None
        self.agree_thr = agree_thr; self.verify_edge = verify_edge; self.checked = set()
        self.edge_fn, self.edge_sig, self.sig_thr, self.gate_margin, self.edge_n = edge_fn, edge_sig, sig_thr, gate_margin, edge_n
        self.ref_conf = None; self.last_sig = None; self.fast_n, self.fast_margin, self.fast_block = fast_n, fast_margin, 0; self.refined = set(); self.edge_frames = 0
        self.det, self.policy, self.server, self.budget, self.win, self.pool_size = detector, policy, server, budget, win, pool_size
        self.sel = STRATEGIES[selector]; self.apply_delay, self.rollback_margin, self.use_registry, self.n_cls, self.probe_fn = apply_delay, rollback_margin, use_registry, n_cls, probe_fn
        self.rng = np.random.default_rng(seed); self.sig = FrameSignal(); self.reg = EnvRegistry(env_thr)
        self.cur_env, self.cur_adapter, self.prev_adapter = None, {}, {}
        self.pool, self.fbuf, self.win_frames, self.preds, self.gts, self.events = [], [], [], [], [], []
        self.up = self.down = 0; self.pending = None; self.conf_hist = []; self.wff, self.wenv, self.lat = [], [], []
        self.verify_margin = verify_margin; self.last_change = -1; self.t = 0; self.state = "static" if policy.kind == "none" else "normal"; self.last_det = None; self.sig_dist = None; self.has_gt = True; self._envs = []

    def _verify_candidate(self, ad):
        if self.lf_verify:
            pp = [q for q in self.pool if q["t"] not in self.train_t] if self.heldout else self.pool; fr = [q["img"] for q in pp[-self.probe_n:]]
            def cmean_(adapter):
                _apply(self.det, adapter); ds = list(map(self.det.infer, fr)); return float(np.mean([np.mean(d["scores"]) if len(d["scores"]) else 0.0 for d in ds]))
            cur, cand = cmean_(self.cur_adapter), cmean_(ad)
            if __import__("os").environ.get("EDGE_DIAG"):
                _apply(self.det, ad); fc_c = self._flipcons(fr[:4]); _apply(self.det, self.cur_adapter); fc_0 = self._flipcons(fr[:4]); self.events.append(("verify", self.t, round(cur, 3), round(cand, 3), round(fc_0, 3), round(fc_c, 3)))
            _apply(self.det, self.cur_adapter); ok = cand >= cur - self.lf_margin
            if self.lf_or and not ok:                                                   # 신뢰도 기준이 거절해도 뒤집기 일관성이 유지되면(두 약한 신호 중 하나라도 괜찮으면) 받아들인다
                _apply(self.det, ad); fc_c = self._flipcons(fr[:4]); _apply(self.det, self.cur_adapter); fc_0 = self._flipcons(fr[:4]); ok = fc_c >= fc_0 - 0.02
            return ok
        """서버가 보낸 후보 어댑터를 현재 어댑터와 비교 (EdgeSync-lite 의 프로브 재사용): 최근 프레임 몇 장을 서버 Teacher 에 보내 일치도를 받아, 후보가 확실히 나을 때만 받아들인다. 업링크 바이트는 계산에 넣는다."""
        pp = [q for q in self.pool if q["t"] not in self.train_t] if self.heldout else self.pool         # 서버가 학습에 쓴 프레임으로 평가하면 후보가 부풀려져 잘못 받아들여진다
        fr = [q["img"] for q in pp[-self.probe_n:]]; sv, nb = wire(fr, self.probe_q, self.probe_scale); self.up += nb
        def score(adapter):
            _apply(self.det, adapter); return self.probe_fn(sv, [(d["boxes"], d["scores"], d["cls"]) for d in map(self.det.infer, fr)])
        cur, cand = score(self.cur_adapter), score(ad); _apply(self.det, self.cur_adapter); return cand >= cur + 0.02

    def _server_verify(self, ad):
        """서버 쪽 수락 판정(Teacher 일치도): 후보 어댑터와 엣지의 현재 어댑터를 같은 보류 프레임에서 Teacher 상자와 비교한다. 후보가 현재보다 나쁘면 False. 보류 프레임이 없으면 None(판정 불가)."""
        ho = self.pending.get("ho")
        if not ho: return None
        fr, dets_cur = ho; _apply(self.det, ad); dets_c = [self.det.infer(f) for f in fr]; _apply(self.det, self.cur_adapter)
        agr = self.server.agreement_soft if os.environ.get("EA_SVSOFT") else (self.server.agreement_map if self.sv_map else (self.server.agreement_f1 if self.sv_f1 else self.server.agreement)); a_c = agr(fr, [(d["boxes"], d["scores"], d["cls"]) for d in dets_c]); a_0 = agr(fr, dets_cur); self.events.append(("sv", self.t, round(a_0, 2), round(a_c, 2)))
        if self.sv_base:                                                       # A 기준 안전장치: 어댑터 없음(기본 모델)과도 비교해, 기본 모델보다 낫지 않으면 거절
            _apply(self.det, {}); dets_b = [self.det.infer(f) for f in fr]; _apply(self.det, self.cur_adapter); a_b = agr(fr, [(d["boxes"], d["scores"], d["cls"]) for d in dets_b]); self.events.append(("svb", self.t, round(a_b, 2)))
            a_0 = max(a_0, a_b)
        return a_c >= a_0 + self.sv_margin

    PRE_BANK = [None, ("g", 0.7), ("g", 0.5), ("s", 0), ("gs", 0.6)]

    @staticmethod
    def _pre_img(img, pre):
        """입력 보정(학습 없음, 엣지에는 파라미터 몇 바이트만 전달): g=감마 밝기 보정, s=채널별 백분위(1~99) 대비 늘리기(안개 제거 근사)."""
        if pre is None: return img
        k, v = pre; x = img
        if "s" in k:
            f = x.reshape(-1, 3).astype(np.float32); lo, hi = np.percentile(f, 1, axis=0), np.percentile(f, 99, axis=0)
            x = np.clip((x.astype(np.float32) - lo) / np.maximum(hi - lo, 8.0) * 255.0, 0, 255).astype(np.uint8)
        if "g" in k:
            lut = (255.0 * (np.arange(256) / 255.0) ** v).astype(np.uint8); x = lut[x]
        return x

    def _infer_pre(self, img, pre): return self.det.infer(self._pre_img(img, pre))

    def _pre_select(self, ad):
        """후보 {어댑터/기본} x {입력 보정 은행}을 보류 프레임에서 Teacher 일치도로 비교해 최고 조합 선택. 현재 조합보다 sv_margin 이상 높을 때만 True. 선택 결과는 pending 에 기록."""
        ho = self.pending.get("ho")
        if not ho: return None
        fr, dets_cur = ho
        agr = self.server.agreement_soft if os.environ.get("EA_SVSOFT") else (self.server.agreement_map if self.sv_map else (self.server.agreement_f1 if self.sv_f1 else self.server.agreement))
        a_cur = agr(fr, [(d["boxes"], d["scores"], d["cls"]) for d in [self._infer_pre(f, self.cur_pre) for f in fr]])   # 현재 엣지 상태(현재 어댑터+현재 보정)
        best = (a_cur, self.cur_adapter, self.cur_pre, "cur"); res = [("cur", round(a_cur, 3))]
        _B = getattr(self.det, "_base", None); _cands = [("ad", ad)]
        if self.pre_blend and _B is not None and ad: _cands.append(("ad50", {k: (_B[k].astype(np.float32) + 0.5 * (np.asarray(v, np.float32) - _B[k].astype(np.float32))) if (k in _B and not k.startswith("__")) else v for k, v in ad.items()}))
        _cands.append(("base", {}))
        for tag, a_ in _cands:
            _apply(self.det, a_)
            for pre in self.PRE_BANK:
                if tag == "base" and pre is None and not self.sv_base: continue
                sc = agr(fr, [(d["boxes"], d["scores"], d["cls"]) for d in [self._infer_pre(f, pre) for f in fr]]); res.append((tag, pre, round(sc, 3)))
                if sc > best[0] + (self.sv_margin if best[3] == "cur" else 0.0): best = (sc, a_, pre, tag)
        _apply(self.det, self.cur_adapter); self.events.append(("pb", self.t, res, best[3], best[2]))
        if best[3] == "cur": return False
        self.pending["ad"], self.pending["pre"] = best[1], best[2]; self.pending["nb"] = self.pending.get("nb", 0) if best[3].startswith("ad") else 16
        return True

    def _finish_pending(self, t):
        if self.srv_verify:
            ok = self._pre_select(self.pending["ad"]) if self.pre_bank else self._server_verify(self.pending["ad"])
            if ok is False:
                self.refined.add(self.pending["env"]); self.events.append(("reject", t)); self.pending = None; self.state = "recovered"; return
            if ok is True: self.down += self.pending.get("nb", 0)
            elif ok is None and self.edge_sig is not None and self.lf_verify and not self._verify_candidate(self.pending["ad"]):
                self.refined.add(self.pending["env"]); self.events.append(("reject", t)); self.pending = None; self.state = "recovered"; return
            else: self.down += self.pending.get("nb", 0)
        if not self.srv_verify and self.edge_sig is not None and (self.probe_fn is not None or self.lf_verify) and not self.srv_trust and not self._verify_candidate(self.pending["ad"]):
            self.refined.add(self.pending["env"]); self.events.append(("reject", t)); self.pending = None; self.state = "recovered"; return
        p = self.pending; self.prev_adapter = self.cur_adapter; _apply(self.det, p["ad"]); self.cur_adapter = p["ad"]; self.cur_env = p["env"]; self.cur_pre = p.get("pre", self.cur_pre); self.reg_pre[p["env"]] = self.cur_pre
        if self.use_registry and p["env"] < len(self.reg.adapters): self.reg.adapters[p["env"]] = p["ad"]
        self.last_change = t; self.refined.add(p["env"]); self.events.append(("apply", t)); self.pending = None; self.state = "recovered"
        self.conf_hist.append((t, float(np.mean([f[1] for f in self.fbuf[-self.win:]]))))

    def _flipcons(self, frames):
        """BoS 류 대용 지표(간소화): 원본과 좌우 뒤집은 입력의 예측 상자가 서로 얼마나 겹치는지(양방향 최대 IoU 평균). 정답·Teacher 불필요."""
        from .mapeval import iou_matrix
        out = []
        for f in frames:
            d1 = self.det.infer(f); d2 = self.det.infer(f[:, ::-1].copy()); b2 = d2["boxes"].copy()
            if len(b2): b2[:, [0, 2]] = f.shape[1] - b2[:, [2, 0]]
            if len(d1["boxes"]) == 0 and len(b2) == 0: out.append(1.0)
            elif len(d1["boxes"]) == 0 or len(b2) == 0: out.append(0.0)
            else: M = iou_matrix(d1["boxes"], b2); out.append(float(0.5 * (M.max(1).mean() + M.max(0).mean())))
        self.edge_frames += 2 * len(frames); return float(np.mean(out))

    def _t0_apply(self, img, t):
        """T0: 프레임 휘도 평균의 CUSUM(Page) 검출로 켜지고, 켜진 동안 프레임마다 채널 평균·표준편차를 소스 값에 맞춘다(입력 단계 AdaBN). 학습·서버·전송 0.
        z=(휘도평균-소스평균)/소스표준편차, S=max(0,S+|z|-k), S>h 이면 켬, |z|<2 가 3프레임 연속이면 끔. 켠 프레임부터(검출한 그 프레임 포함) 보정한다."""
        T = self.t0; z = (float(img.mean()) - T["lum_mu"]) / T["lum_sd"]   # 채널 평균의 평균 = 휘도 근사(정확한 회색 변환 불필요)
        self.t0_S = max(0.0, self.t0_S + abs(z) - T.get("k", 2.0))
        if not self.t0_on and self.t0_S > T.get("h", 6.0): self.t0_on = True; self.t0_calm = 0; self.events.append(("t0on", t))
        elif self.t0_on:
            self.t0_calm = self.t0_calm + 1 if abs(z) < 2.0 else 0
            if self.t0_calm >= 3: self.t0_on = False; self.t0_S = 0.0; self.events.append(("t0off", t))
        if not self.t0_on: return img
        x = img.reshape(-1, 3).astype(np.float32); m, sd = x.mean(0), x.std(0)
        return np.clip((img.astype(np.float32) - m) / np.maximum(sd, 1e-3) * T["sd"] + T["mu"], 0, 255).astype(np.uint8)

    def step(self, img, gt=None, env=None):
        t, win = self.t, self.win
        if getattr(self, '_orc', None) and env is not None and env != getattr(self, '_orc_env', None) and env in self._orc: _apply(self.det, self._orc[env]); self.cur_adapter = self._orc[env]; self._orc_env = env
        if self.t0 is not None: img = self._t0_apply(img, t)
        t0 = time.perf_counter(); det = self.det.infer(self._pre_img(img, self.cur_pre) if self.pre_bank else img); self.lat.append(time.perf_counter() - t0); self.last_det = det
        _do = self._offload(img, t, det) if self.off_fn is not None else det; self.preds.append((_do["boxes"], _do["scores"], _do["cls"])); self.gts.append(gt); self.has_gt = self.has_gt and gt is not None; self._envs.append(env)
        self.fbuf.append(self.sig.update(det)); self.win_frames.append(img)
        self.pool.append({"t": t, "img": img, "u": frame_uncertainty(det), "e": frame_embedding(img), "ent": frame_entropy(det)}); self.pool = self.pool[-self.pool_size:]
        if self.pending:
            h = self.pending["handle"]
            if h is None:
                if t >= self.pending["ready_t"]: self._finish_pending(t)
            else:
                st = getattr(h, "status", "running")
                if st == "error": self.pending = None; self.state = "error"
                elif h.ready():
                    ad = h.result(); ad, nb = ship(ad, getattr(self.det, "_base", None)); (self.pending.__setitem__("nb", nb) if self.srv_verify else setattr(self, "down", self.down + nb)); self.pending["ad"] = ad
                    _inf = getattr(h, "info", None) or {}; self.events.append(("srvt", t, _inf.get("sec"))); self.events.append(("rx", t, int(nb)))      # 실시간(HTTP) 경로의 실측점: 서버 작업 시간(초)과 다운링크 바이트
                    self._finish_pending(t)
                else: self.state = "offline" if st == "queued" else "adapting"
        if (t + 1) % win == 0: self._window_end(t)
        elif self.edge_sig is not None and self.fast_n and self.ref_conf is not None and (t + 1) % self.fast_n == 0: self._fast_check(t)
        if self.edge_ready is not None and t >= self.edge_ready[0]:
            _, i_, sg_ = self.edge_ready; self.edge_ready = None; self._edge_commit(t, i_, sg_); self.conf_hist.clear()
        if self.want is not None and self.pending is None and sum(p["t"] > self.want[1] for p in self.pool) >= self.min_post:
            i_, w_ = self.want; self.want = None; self._submit(t, i_, do_edge=False, since=w_)
        if self.confirm_at is not None and t >= self.confirm_at[1] + 10 and len(self.win_frames) >= 6: self._confirm(t)
        self.t += 1

    def _offload(self, img, t, det):
        """선택적 오프로딩: 최근 5프레임 평균 신뢰도가 기준(ref_conf)보다 off_m 넘게 낮아지는 순간(환경 의심)부터 off_n 프레임을 서버 Teacher 로 보내 그 출력을 쓴다.
        결과는 off_lag 프레임 뒤에 도착하고, 도착한 가장 최근 Teacher 박스를 (off_stride-1+off_lag+off_hold) 프레임까지 그대로 재사용한다(추적 없음, 오래된 박스 그대로).
        학생 신뢰도 모니터(fbuf)는 항상 학생 출력으로 계산한다. off_lag=0 은 지연을 무시한 이상적 상한이므로 보고에 표시한다."""
        if self.off_fuse >= 4:
            import cv2; self._gb = getattr(self, '_gb', {}); self._gb[t] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            for _k in [k for k in self._gb if k < t - (self.off_stride + self.off_lag + self.off_hold + 4)]: self._gb.pop(_k)
        _ids = self._tlp_ids(t, det) if self.off_fuse >= 6 else None
        n = 5; rc = self.ref_conf
        if self.off_adapt and self.off_ct is not None:                           # 어댑터 확정 뒤에는 그 환경에서 측정한 신뢰도(확정 후 5~25프레임 평균)를 새 기준선으로 쓴다. 측정 전에는 의심하지 않는다
            if self.off_ref is None and t >= self.off_ct + 25: self.off_ref = float(np.mean([f[1] for f in self.fbuf[self.off_ct + 5:self.off_ct + 25]]))
            rc = self.off_ref
        sus = rc is not None and len(self.fbuf) >= n and float(np.mean([f[1] for f in self.fbuf[-n:]])) < rc - self.off_m
        if self.off_pers and self.off_adapt and self.off_ct is not None:         # 확정 뒤: 더 큰 하락(off_m2)이 off_pers 프레임 연속될 때만 의심 (잡음 변동에는 반응하지 않음)
            low = rc is not None and len(self.fbuf) >= n and float(np.mean([f[1] for f in self.fbuf[-n:]])) < rc - self.off_m2
            self._off_run = self._off_run + 1 if low else 0; sus = self._off_run >= self.off_pers
        else: self._off_run = 0
        if sus and not self.off_sus: self.off_left = max(self.off_left, self.off_n); self.events.append(("off_sus", t))
        self.off_sus = sus
        if self.off_left > 0 and t % self.off_stride == 0 and self.off_bytes < self.off_cap:
            _jb = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(self.off_q)])[1]; td = self.off_fn(cv2.imdecode(_jb, cv2.IMREAD_COLOR)) if os.environ.get('EA_OFFDEC', '1') != '0' else self.off_fn(img); nb = len(_jb); self.up += nb; self.off_bytes += nb; self.off_left -= 1; self.off_count += 1
            self.off_ready.append((t + self.off_lag, t, td)); self.events.append(("off", t))
        while self.off_ready and self.off_ready[0][0] <= t:
            _, ts, td = self.off_ready.pop(0); self.off_cur = (ts, td)
            if self.off_fuse >= 6: self._tlp_vote(ts, td)
        if self.off_fuse >= 6:
            o = self._tlp_apply(det, _ids)
            return self._tlp_add(t, o, _ids) if (self.off_cur is not None and t - self.off_cur[0] <= self.off_stride - 1 + self.off_lag + self.off_hold) else o
        if self.off_cur is not None and t - self.off_cur[0] <= self.off_stride - 1 + self.off_lag + self.off_hold: return (self._fuse4(t, det) if self.off_fuse >= 4 else self._fuse(self.off_cur[1], det)) if self.off_fuse else self.off_cur[1]
        return det

    def _tlp_ids(self, t, det):
        b = np.asarray(det["boxes"], float).reshape(-1, 4); c = np.asarray(det["cls"]); ids = np.full(len(b), -1, int)
        pv = getattr(self, "_tlp_prev", None)
        if pv is not None and pv[0] == t - 1 and len(b) and len(pv[1]):
            pb, pc, pid = pv[1], pv[2], pv[3]
            lt = np.maximum(pb[:, None, :2], b[None, :, :2]); rb = np.minimum(pb[:, None, 2:], b[None, :, 2:]); wh = np.clip(rb - lt, 0, None); it = wh[..., 0] * wh[..., 1]
            io = it / (((pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None] - it + 1e-9); io = np.where(pc[:, None] == c[None], io, 0)
            ui, uj = set(), set()
            for f in np.argsort(-io, axis=None):
                i, j = divmod(int(f), io.shape[1])
                if io[i, j] < 0.3: break
                if i in ui or j in uj: continue
                ui.add(i); uj.add(j); ids[j] = pid[i]
        for j in range(len(ids)):
            if ids[j] < 0: self._tlp_n = getattr(self, "_tlp_n", 0) + 1; ids[j] = self._tlp_n
        self._tlp_prev = (t, b, c, ids); h = self._tlp_h = getattr(self, "_tlp_h", {}); h[t] = (b, ids)
        for k in [k for k in h if k < t - (self.off_stride + self.off_lag + self.off_hold + 4)]: h.pop(k)
        return ids

    def _tlp_vote(self, ts, td):
        h = getattr(self, "_tlp_h", {}).get(ts)
        if h is None: return
        sb, ids = h; tb, tsc, tc = np.asarray(td["boxes"], float).reshape(-1, 4), np.asarray(td["scores"], float), np.asarray(td["cls"])
        V = self._tlp_v = getattr(self, "_tlp_v", {}); cb = {}
        if len(sb) and len(tb):
            lt = np.maximum(tb[:, None, :2], sb[None, :, :2]); rb = np.minimum(tb[:, None, 2:], sb[None, :, 2:]); wh = np.clip(rb - lt, 0, None); it = wh[..., 0] * wh[..., 1]
            io = it / (((tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1]))[:, None] + ((sb[:, 2] - sb[:, 0]) * (sb[:, 3] - sb[:, 1]))[None] - it + 1e-9)
            ui = set()
            for f in np.argsort(-io, axis=None):
                i, j = divmod(int(f), io.shape[1])
                if io[i, j] < 0.45: break
                if i in ui or j in cb: continue
                ui.add(i); cb[j] = i
        self._tlp_um = getattr(self, "_tlp_um", {}); self._tlp_um[ts] = [i for i in range(len(tb)) if i not in set(cb.values())]
        for k in [k for k in self._tlp_um if k < ts - 50]: self._tlp_um.pop(k)
        for j in range(len(sb)):
            v = V.setdefault(int(ids[j]), [0, 0, 0.0, 0])
            if j in cb: i = cb[j]; v[0] += 1; v[2] = max(v[2], float(tsc[i])); v[3] = int(tc[i])
            else: v[1] += 1

    def _tlp_apply(self, det, ids):
        import os
        V = getattr(self, "_tlp_v", {})
        if not V: return det
        al = float(os.environ.get("EA_TLA", 0.5)); ss = np.asarray(det["scores"], float).copy(); sc = np.asarray(det["cls"]).copy(); ch = False
        for j in range(len(ss)):
            v = V.get(int(ids[j]))
            if v is None: continue
            ch = True
            if v[0] >= v[1]: ss[j] = max(ss[j], v[2]); sc[j] = v[3]
            else: ss[j] *= al
        r = dict(det); r["scores"] = ss; r["cls"] = sc; return r

    def _tlp_add(self, t, det, ids):
        # 학생이 놓친 Teacher(ts) 박스: ts→t 로 이어진 학생 트랙들 중 가까운 3개의 이동량 중앙값만큼 옮겨 점수 × EA_TLB(기본 .5) 로 추가
        import os
        ts, td = self.off_cur; h = getattr(self, "_tlp_h", {}).get(ts); um = getattr(self, "_tlp_um", {}).get(ts)
        if h is None or not um: return det
        be = float(os.environ.get("EA_TLB", 0.5)); b0, id0 = h; b1 = np.asarray(det["boxes"], float).reshape(-1, 4)
        pos = {int(k): i for i, k in enumerate(id0)}; P, D = [], []
        for j, k in enumerate(ids):
            i = pos.get(int(k))
            if i is None: continue
            P.append([(b0[i, 0] + b0[i, 2]) / 2, (b0[i, 1] + b0[i, 3]) / 2]); D.append([(b1[j, 0] + b1[j, 2] - b0[i, 0] - b0[i, 2]) / 2, (b1[j, 1] + b1[j, 3] - b0[i, 1] - b0[i, 3]) / 2])
        P, D = np.array(P).reshape(-1, 2), np.array(D).reshape(-1, 2)
        tb, tsc, tc = np.asarray(td["boxes"], float).reshape(-1, 4), np.asarray(td["scores"], float), np.asarray(td["cls"])
        nb, ns, nc = [], [], []
        for i in um:
            b = tb[i]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            d = np.median(D[np.argsort(np.hypot(P[:, 0] - cx, P[:, 1] - cy))[:3]], 0) if len(P) else np.zeros(2)
            nb.append([max(b[0] + d[0], 0), max(b[1] + d[1], 0), b[2] + d[0], b[3] + d[1]]); ns.append(tsc[i] * be); nc.append(tc[i])
        if not nb: return det
        r = dict(det); r["boxes"] = np.concatenate([b1, np.array(nb)]); r["scores"] = np.concatenate([np.asarray(det["scores"], float), np.array(ns)]); r["cls"] = np.concatenate([np.asarray(det["cls"]), np.array(nc, dtype=np.asarray(det["cls"]).dtype)]); return r

    def _fuse(self, td, det):
        # 지연된(오래된) Teacher 박스를 현재 프레임 학생 박스와 맞춰 쓴다. mode1: 매칭된 학생 박스 신뢰도를 Teacher 신뢰도로 올림. mode2: 매칭 안 된 Teacher 박스를 매칭쌍 중앙값 이동량만큼 옮겨 추가. mode3: mode2 인데 매칭쌍이 있을 때만 추가.
        tb, ts, tc = np.asarray(td["boxes"]), np.asarray(td["scores"]), np.asarray(td["cls"])
        sb, ss, sc = np.asarray(det["boxes"]), np.asarray(det["scores"]).copy(), np.asarray(det["cls"])
        if len(tb) == 0: return det
        pairs = []
        if len(sb):
            lt = np.maximum(tb[:, None, :2], sb[None, :, :2]); rb = np.minimum(tb[:, None, 2:], sb[None, :, 2:]); wh = np.clip(rb - lt, 0, None); inter = wh[..., 0] * wh[..., 1]
            at = (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1]); a_s = (sb[:, 2] - sb[:, 0]) * (sb[:, 3] - sb[:, 1])
            iou = inter / (at[:, None] + a_s[None] - inter + 1e-9); iou = np.where(tc[:, None] == sc[None, :], iou, 0); used = set()
            for i in np.argsort(-ts):
                j = int(np.argmax(iou[i]))
                if iou[i, j] >= 0.3 and j not in used: used.add(j); pairs.append((int(i), j))
        for i, j in pairs: ss[j] = max(ss[j], ts[i])
        ob, osc, oc = [sb], [ss], [sc]
        if self.off_fuse >= 2:
            pi = {p[0] for p in pairs}; un = [i for i in range(len(tb)) if i not in pi]
            if un and (pairs or self.off_fuse == 2):
                d = np.median(np.array([[(sb[j, 0] + sb[j, 2] - tb[i, 0] - tb[i, 2]) / 2, (sb[j, 1] + sb[j, 3] - tb[i, 1] - tb[i, 3]) / 2] for i, j in pairs]), 0) if pairs else np.zeros(2)
                nb = tb[un].astype(float).copy(); nb[:, [0, 2]] += d[0]; nb[:, [1, 3]] += d[1]; nb = np.clip(nb, 0, None)
                ob.append(nb); osc.append(ts[un] * 0.9); oc.append(tc[un])
        r = dict(det); r["boxes"] = np.concatenate(ob); r["scores"] = np.concatenate(osc); r["cls"] = np.concatenate(oc); return r

    def _trk(self, gs, b):
        # 박스 b(x1,y1,x2,y2) 안쪽 영역의 특징점을 프레임열 gs(ts..t)를 따라 프레임마다 LK 추적한다(프레임 간 이동이 작아 안정적). 단계마다 순방향-역방향 오차를 검사하고, 마지막에 RANSAC 유사변환으로 이동·크기 변화를 구한다. 반환: (새 박스, 추적 신뢰도)
        import cv2
        g0 = gs[0]; H, W = g0.shape[:2]; x1, y1, x2, y2 = [float(v) for v in b]; w, h = x2 - x1, y2 - y1
        if w < 6 or h < 6: return None, 0.0
        m = np.zeros_like(g0); px, py = 0.15 * w, 0.15 * h
        m[int(max(y1 + py, 0)):int(min(y2 - py, H)), int(max(x1 + px, 0)):int(min(x2 - px, W))] = 255
        p0 = cv2.goodFeaturesToTrack(g0, maxCorners=40, qualityLevel=0.01, minDistance=3, mask=m)
        if p0 is None or len(p0) < 6: return None, 0.0
        lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p, ok = p0, np.ones(len(p0), bool)
        for ga, gb in zip(gs[:-1], gs[1:]):
            pn, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, **lk); pb, st2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, pn, None, **lk)
            ok &= (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p - pb).reshape(-1, 2), axis=1) < 1.0); p = pn
            if ok.sum() < 6: return None, 0.0
        M, inl = cv2.estimateAffinePartial2D(p0[ok].reshape(-1, 2), p[ok].reshape(-1, 2), method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None or inl is None: return None, 0.0
        sc = float(np.clip(np.sqrt(abs(np.linalg.det(M[:, :2]))), 0.7, 1.5)); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        nc = M @ np.array([cx, cy, 1.0]); w1, h1 = w * sc, h * sc
        conf = float(inl.mean()) * float(ok.sum()) / float(len(p0))
        return np.array([nc[0] - w1 / 2, nc[1] - h1 / 2, nc[0] + w1 / 2, nc[1] + h1 / 2]), conf

    def _fuse4(self, t, det):
        import os, cv2
        ts_, td = self.off_cur; gs = [self._gb.get(k) for k in range(ts_, t + 1)]; g1 = self._gb.get(t)
        if g1 is None or any(g is None for g in gs) or len(td["boxes"]) == 0: return det
        fts, fcm = float(os.environ.get("EA_FTS", 0.3)), float(os.environ.get("EA_FCM", 0.5)); H, W = g1.shape[:2]
        tb, tsc, tc = np.asarray(td["boxes"], float), np.asarray(td["scores"], float), np.asarray(td["cls"])
        sb, ss, sc = np.asarray(det["boxes"], float), np.asarray(det["scores"], float).copy(), np.asarray(det["cls"])
        nb, nsc, nc = [], [], []; sup = float(os.environ.get("EA_SUP", 1)); repl = int(os.environ.get("EA_REPL", 0)); sup_b = []; rep = {}
        for i in range(len(tb)):
            if tsc[i] < 0.05: continue
            b, cf = self._trk(gs, tb[i]) if t > ts_ else (tb[i], 1.0)
            if b is None: sup_b.append((tb[i], 0.1, tc[i])); continue
            b = np.array([max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H)])
            if b[2] - b[0] < 4 or b[3] - b[1] < 4: continue
            sup_b.append((b, 0.3, tc[i])); sco = tsc[i] * min(1.0, cf); j = -1
            if len(sb):
                lt = np.maximum(b[:2], sb[:, :2]); rb = np.minimum(b[2:], sb[:, 2:]); wh = np.clip(rb - lt, 0, None); it = wh[:, 0] * wh[:, 1]
                iou = it / ((b[2] - b[0]) * (b[3] - b[1]) + (sb[:, 2] - sb[:, 0]) * (sb[:, 3] - sb[:, 1]) - it + 1e-9); iou = np.where(sc == tc[i], iou, 0)
                k = int(np.argmax(iou)); j = k if iou[k] >= 0.4 else -1
            if j >= 0:
                ss[j] = max(ss[j], sco)
                if repl: rep[j] = b
            elif tsc[i] >= fts and cf >= fcm: nb.append(b); nsc.append(sco); nc.append(tc[i])
        if sup < 1 and len(sb) and sup_b:
            for j in range(len(sb)):
                ok = False
                for bb, thr, cc in sup_b:
                    if cc != sc[j]: continue
                    lt = np.maximum(bb[:2], sb[j, :2]); rb = np.minimum(bb[2:], sb[j, 2:]); wh = np.clip(rb - lt, 0, None); it = wh[0] * wh[1]
                    if it / ((bb[2] - bb[0]) * (bb[3] - bb[1]) + (sb[j, 2] - sb[j, 0]) * (sb[j, 3] - sb[j, 1]) - it + 1e-9) >= thr: ok = True; break
                if not ok: ss[j] *= sup
        if rep: sb = sb.copy(); [sb.__setitem__(j, bb) for j, bb in rep.items()]
        r = dict(det); r["scores"] = ss
        if rep and not nb: r["boxes"] = sb
        if nb: r["boxes"] = np.concatenate([sb.reshape(-1, 4), np.array(nb)]); r["scores"] = np.concatenate([ss, np.array(nsc)]); r["cls"] = np.concatenate([sc, np.array(nc)])
        return r

    def _submit(self, t, env_id, do_edge=True, since=None):
        if getattr(self, '_orc', None): return
        """선별 -> 업링크 -> 서버 요청. 반환 후 state 는 adapting."""
        win, pol = self.win, self.policy
        if self.edge_fn is not None and do_edge:                                  # 엣지 즉시 단계: 최근 윈도우 프레임으로 라벨 없는 통계 정렬 어댑터를 만들어 바로 적용 (서버 왕복·학습 없음, 전송 0)
            fr = self.win_frames[-win:]; fr = fr[::max(1, len(fr) // 12)][:12]; ad_e = self.edge_fn(fr)
            self.prev_adapter = self.cur_adapter; _apply(self.det, ad_e); self.cur_adapter = ad_e; self.cur_env = env_id; self.last_change = t
            if self.use_registry and env_id < len(self.reg.adapters): self.reg.adapters[env_id] = ad_e
            self.events.append(("edge", t, env_id)); self.state = "recovered"; self.conf_hist.append((t, float(np.mean([f[1] for f in self.fbuf[-win:]]))))
            if self.server is None: return
        P = self.pool
        if since is not None:                                                    # 엣지 추적 모드: 환경이 바뀐 시점 이후의 프레임만 서버 학습 후보로 (바뀌기 전 프레임이 섞이면 어댑터가 나빠진다)
            P2 = [p for p in P if p["t"] > since]
            if len(P2) >= self.budget: P = P2
        if pol.kind == "drift" and pol.cp and pol.first_hit is not None and since is None:
            P2 = [p for p in P if p["t"] > pol.first_hit - win]               # 처음 판정된 윈도우의 시작 이후 프레임만
            if len(P2) >= self.budget: P = P2
        cands = {"uncert": np.array([p["u"] for p in P]), "emb": np.stack([p["e"] for p in P]), "ent": np.array([p["ent"] for p in P]), "age": np.array([t - p["t"] for p in P], float)}
        _sel = self.sel(cands, self.budget, self.rng); self.train_t = {P[i]["t"] for i in _sel}
        frames, nb = wire([P[i]["img"] for i in _sel], self.train_q); self.up += nb
        ho = None
        if self.srv_verify:                                                      # 서버 쪽 검증: 학습에 쓰지 않은 최근 프레임 ho_n 장 + 엣지가 그 프레임에서 낸 상자(현재 어댑터)를 함께 올린다. 서버가 Teacher 일치도를 후보/현재로 비교해 나쁜 어댑터는 보내지 않는다
            Pc = [p for p in P if p["t"] not in self.train_t]; Ph = Pc[-self.ho_n:]
            if self.ho_boxes and Pc:                                             # 적응형: 일치도는 박스 수가 적으면 잡음이 크므로(물체가 1~2개인 장면) 엣지가 본 박스가 ho_boxes 개 이상 모일 때까지(최대 ho_n 장) 최근 프레임부터 보탠다
                Ph, nb_ = [], 0; _apply(self.det, self.cur_adapter)
                for p in reversed(Pc):
                    Ph.insert(0, p); nb_ += len(self.det.infer(p["img"])["boxes"])
                    if nb_ >= self.ho_boxes or len(Ph) >= self.ho_n: break
            if Ph:
                hf, hb = wire([p["img"] for p in Ph], self.train_q); _apply(self.det, self.cur_adapter); dets = [self.det.infer(f) for f in [p["img"] for p in Ph]]
                nbox = sum(len(d["boxes"]) for d in dets); self.up += hb + 9 * nbox; self.edge_frames += len(Ph); ho = (hf, [(d["boxes"], d["scores"], d["cls"]) for d in dets])
        self.events.append(("tx", t, int(nb), len(frames)))                          # 측정점 t_up: 업링크 바이트(JPEG 합), 전송 프레임 수
        _ts = time.perf_counter(); out = self.server(frames, env_id); env_after = env_id if self.use_registry else 0
        _li = getattr(self.server, "last_info", None) or {}
        self.events.append(("srv", t, round(float(_li.get("sec", time.perf_counter() - _ts)), 2), int(_li.get("n_train", len(frames)))))   # t_srv_done 까지의 서버 소요(실측, 초)
        if isinstance(out, dict):
            out, nb = ((out, self.server.last_bytes) if getattr(self.server, "last_bytes", None) is not None else ship(out, getattr(self.det, "_base", None), self.codec))
            if not self.srv_verify: self.down += nb
            self.pending = {"handle": None, "ready_t": t + self.apply_delay, "ad": out, "env": env_after, "ho": ho, "nb": nb}
            self.events.append(("rx", t + self.apply_delay, int(nb)))                  # t_down: 다운링크 바이트(어댑터 부호화 후). 시각은 적용 지연 모델 기준
        else: self.pending = {"handle": out, "ready_t": None, "ad": None, "env": env_after, "ho": ho, "nb": 0}
        self.events.append(("trigger", t, env_id, len(frames))); self.state = "adapting"

    def _edge_apply(self, t, sig, fr):
        if self.srv_all and self.pending is not None: self.events.append(("cancel", t)); self.pending = None; self.want = None      # 서버 결과를 기다리는 중에 환경이 또 바뀌면 지난 환경용 결과는 버린다
        if getattr(self, '_orc', None): return
        pol = self.policy; i = self.reg.match(sig)
        if os.environ.get('EA_PREPRI') == '1' and getattr(self, '_pre_idx', None) and (i is None or i not in self._pre_idx):   # 저장 어댑터 우선: 매칭 실패이거나 엣지가 만든 항목과 매칭되면, 임계값의 1.5배 안에 드는 가장 가까운 저장 어댑터를 쓴다(엣지 항목이 저장 어댑터를 가로막는 것 방지)
            _pd = [(float(np.linalg.norm(sig - self.reg.sigs[k])), k) for k in self._pre_idx]; _pd.sort()
            if _pd and _pd[0][0] < 1.5 * self.reg.thr: i = _pd[0][1]; self.events.append(('prepri', t, int(i), round(_pd[0][0], 3)))
        self._off_unm = i is None; _d = [float(np.linalg.norm(sig - s_)) for s_ in self.reg.sigs]; self.events.append(("match", t, None if i is None else int(i), getattr(self, '_pre_env', {}).get(i), self._envs[t], round(min(_d), 3) if _d else None))
        if i is None: i = self.reg.add(sig)
        if self.reg.adapters[i] is None: self.reg.adapters[i] = self.edge_fn(fr)
        if self.verify_edge and self.lf_verify and i not in self.checked:        # 라벨 없는 검증(BoS 류 대용 지표): 같은 프레임에서 후보를 적용했을 때 평균 신뢰도가 가장 높은 쪽을 택한다. 전송 0, Teacher 불필요
            self.checked.add(i); pf = fr[:self.probe_n]; cands = [self.reg.adapters[i], {}, {}]; cm = []
            for ad in cands:
                _apply(self.det, ad); ds = list(map(self.det.infer, pf)); cm.append(float(np.mean([np.mean(d["scores"]) if len(d["scores"]) else 0.0 for d in ds])))
            _apply(self.det, self.cur_adapter); self.edge_frames += 2 * len(pf)
            best = 0 if cm[0] >= max(cm[1], cm[2]) - (float(os.environ['EA_PREVERIFY']) if (os.environ.get('EA_PREVERIFY') and i in getattr(self, '_pre_idx', ())) else self.lf_margin) else (1 if cm[1] >= cm[2] else 2)
            if best != 0: self.reg.adapters[i] = cands[best]; self.events.append(("reject_edge", t, i))
            self._agree = 1.0
            if self.fc_margin is not None and self.ref_fc is not None:                # 적용할 최선 후보의 일관성이 소스 기준보다 fc_margin 넘게 낮으면 서버 정련 요청(agree_thr 경로)
                _apply(self.det, cands[best]); fcv = self._flipcons(pf[:4]); _apply(self.det, self.cur_adapter)
                self._agree = 1.0 if fcv >= self.ref_fc - self.fc_margin else 0.0; self.events.append(("fc", t, round(fcv, 2), round(self.ref_fc, 2)))
            if self.srv_all and i != 0: self._agree = 0.0                                # 새 환경 서명마다 서버 정련을 한 번 요청 (헤드만 4비트 워밍업 서버라 다운링크가 거의 없고, 업링크는 적은 프레임으로 줄인다)
            self.events.append(("probe", t, i, [round(float(x), 2) for x in cm]))
        elif self.verify_edge and self.probe_fn is not None and i not in self.checked:        # 통계 정렬이 해로운 경우(내용 통계만 바뀐 환경 등)를 거른다: 같은 프레임을 Teacher 일치도로 평가 (EdgeSync-lite 의 프로브 재사용, 업링크 계산)
            self.checked.add(i); pf = fr[:self.probe_n]; sv, nb = wire(pf, self.probe_q, self.probe_scale); self.up += nb; cands = [self.reg.adapters[i], {}, self.cur_adapter]
            cm = []
            def score(ad):
                _apply(self.det, ad); ds = list(map(self.det.infer, pf)); cm.append(float(np.mean([np.mean(d["scores"]) if len(d["scores"]) else 0.0 for d in ds])))
                return self.probe_fn(sv, [(d["boxes"], d["scores"], d["cls"]) for d in ds])
            sc = [score(a_) for a_ in cands]; _apply(self.det, self.cur_adapter)
            best = 0 if sc[0] >= max(sc[1], sc[2]) + 0.02 else (1 if sc[1] >= sc[2] else 2)
            if best != 0 and self.conf_tie and sc[0] >= max(sc[1], sc[2]) - 0.02 and cm[0] >= max(cm[1], cm[2]) + self.conf_tie: best = 0   # 일치도 동률(재현율만 보는 측정은 오검출 증가를 못 본다)이면 라벨 없는 평균 신뢰도가 확실히 높은 후보를 채택
            if best != 0: self.reg.adapters[i] = cands[best]; self.events.append(("reject_edge", t, i))
            self._agree = sc[best]; self.events.append(("probe", t, i, [round(float(x), 2) for x in sc]))
            if self.confirm and best == 0: self.confirm_at = (i, t)
        if self.edge_delay > 0: self.edge_ready = (t + self.edge_delay, i, sig); self.last_sig = sig; self.last_change = t      # 엣지 계산 시간(순전파·접기)을 모사: 결정 후 edge_delay 프레임 뒤에 적용
        else: self._edge_commit(t, i, sig)
        self.conf_hist.clear()                                                   # 이전 서버 적용 기록이 남아 있으면 정당한 환경 변화 때 엉뚱한 어댑터로 롤백된다 (시드 66 에서 확인)
        if self.off_fn is not None and self.off_n2: self.off_left = max(self.off_left, self.off_n2)
        self.events.append(("edge", t, i)); self.state = "recovered"; pol.hits = 0; pol.last = t
        if self.agree_thr is not None and self.server is not None and self.pending is None and i not in self.refined and getattr(self, "_agree", 1.0) < self.agree_thr:   # 검증된 최선 후보의 Teacher 일치도가 아직 낮으면(통계 정렬로 부족한 국소 변화 등) 그때만 서버 정련 요청
            self.refined.add(i); self._agree = 1.0
            if self.min_post: self.want = (i, t - self.fast_n)
            else: self._submit(t, i, do_edge=False)

    def _edge_commit(self, t, i, sig):
        if self.off_stop and not self._off_unm: self.off_left = 0
        if self.off_adapt: self.off_ct, self.off_ref = (None if self._off_unm else t), None
        self.prev_adapter = self.cur_adapter; _apply(self.det, self.reg.adapters[i]); self.cur_adapter = self.reg.adapters[i]; self.cur_env = i; self.last_sig = sig; self.last_change = t; self.cur_pre = self.reg_pre.get(i)

    def _confirm(self, t):
        """히스테리시스: 후보를 적용한 뒤 새로 들어온 프레임 6장으로 (적용 중인 어댑터 vs 어댑터 없음)을 다시 비교해, 어댑터 없음이 같거나 낫다면 되돌리고 그 서명은 어댑터 없음으로 확정한다. 처음 6장 판정의 우연을 걸러낸다(적응 불필요 환경의 해악 방지)."""
        i, _ = self.confirm_at; self.confirm_at = None; pf = self.win_frames[-6:]; self.up += sum(jpeg_bytes(f) for f in pf)
        def score(ad):
            _apply(self.det, ad); return self.probe_fn(pf, [(d["boxes"], d["scores"], d["cls"]) for d in map(self.det.infer, pf)])
        cur = self.cur_adapter; sc_cur, sc_none = score(cur), score({})
        if sc_none >= sc_cur: self.reg.adapters[i] = {}; self.cur_adapter = {}; self.refined.add(i); self.events.append(("revert", t, i)); _apply(self.det, {})
        else: _apply(self.det, cur)

    def _fast_check(self, t):
        """윈도우 중간의 빠른 점검: 최근 fast_n 프레임의 평균 신뢰도가 기준보다 fast_margin 넘게 낮을 때만 서명을 계산한다 (신뢰도 모니터는 추가 연산이 없고, 서명은 그때만 몇 장으로 계산).
        서명이 바뀌지 않았으면 한 윈도우 동안 다시 점검하지 않는다."""
        if t < self.fast_block or len(self.win_frames) < self.fast_n or (self.pending is not None and not self.srv_all): return
        if float(np.mean([f[1] for f in self.fbuf[-self.fast_n:]])) >= self.ref_conf - self.fast_margin: return
        fr = self.win_frames[-self.fast_n::2]; self.edge_frames += len(fr); sig = self.edge_sig(fr)
        self.sig_dist = float(np.linalg.norm(sig - self.last_sig))
        if self.sig_dist > self.sig_thr: self._edge_apply(t, sig, fr)
        else: self.fast_block = t + self.win

    def _edge_track(self, t, cmean, trig):
        """엣지 추적 모드: 윈도우마다 채널 통계 서명(StatAligner.signature)을 구해 (1) 서명이 바뀌었거나 드리프트 판정이 나면 레지스트리에서 같은 환경을 찾아 그 어댑터를,
        없으면 라벨 없는 통계 정렬 어댑터(edge_fn)를 즉시 적용한다. (2) 적용 후 온전한 윈도우의 평균 신뢰도가 기준(첫 윈도우=소스 환경)보다 gate_margin 넘게 낮을 때만 서버 정련을 요청한다."""
        win, pol = self.win, self.policy; fr = self.win_frames[-win:]; fr = fr[::max(1, len(fr) // self.edge_n)][:self.edge_n]; self.edge_frames += len(fr); sig = self.edge_sig(fr)
        if self.ref_conf is None:
            self.ref_conf = cmean; self.last_sig = sig; i = self.reg.add(sig)
            for s_, ad_ in getattr(self, '_pre', []): j_ = self.reg.add(s_); self.reg.adapters[j_] = ad_; (None if os.environ.get('EA_PREVERIFY') else self.checked.add(j_)); self._pre_idx = getattr(self, '_pre_idx', set()); self._pre_idx.add(j_); self._pre_env = getattr(self, '_pre_env', {}); self._pre_env[j_] = self._pre_names[len(self._pre_env)]
            if self.fc_margin is not None: self.ref_fc = self._flipcons(fr[:6]); self.reg.adapters[i] = {}; self.cur_env = i; return
        if os.environ.get('EA_START') == '1' and not getattr(self, '_st_done', False) and getattr(self, '_pre', None):   # 스트림이 소스(맑음)가 아닌 환경에서 시작하면 첫 윈도우를 소스로 등록하지 않고 저장 어댑터와 매칭
            self._st_done = True; s0 = self.reg.sigs[0]; self.reg.sigs[0] = s0 + 1e6; j = self.reg.match(sig)
            if j is None: self.reg.sigs[0] = s0
            else: self.events.append(('start_match', t, int(j))); self._edge_apply(t, sig, fr); return
        self.sig_dist = float(np.linalg.norm(sig - self.last_sig)); changed = self.sig_dist > self.sig_thr; drift = trig and self.pending is None and t - self.last_change >= 2 * win
        if (changed or drift) and (self.pending is None or self.srv_all): self._edge_apply(t, sig, fr)
        elif self.server is not None and self.pending is None and t - win + 1 > self.last_change and self.cur_env not in self.refined and self.cur_env != 0 and cmean < self.ref_conf - self.gate_margin:
            self._submit(t, self.cur_env, do_edge=False, since=(self.last_change if self.gate_since else None))

    def _window_end(self, t):
        win, pol = self.win, self.policy
        self.wenv.append(self._envs[t - win + 1]); self.wff.append(np.stack(self.fbuf[-win:]))
        wf = window_features(np.stack(self.fbuf[-win:]), pol.cols)
        if pol.kind == "ams":
            th = [cv2.resize(f, (32, 20)).astype(np.float32) for f in self.win_frames[::5]]
            wf = np.array([np.mean([np.abs(a - b).mean() / 255.0 for a, b in zip(th[:-1], th[1:])])])
        if pol.kind == "edgesync":                                              # 프로브: 최근 윈도우에서 몇 장을 서버 Teacher 에 보내 일치도를 받는다 (업링크로 계산)
            ids = self.rng.choice(len(self.win_frames), min(pol.probe_n, len(self.win_frames)), replace=False)
            fr, nb = wire([self.win_frames[i] for i in ids], self.probe_q, self.probe_scale); self.up += nb
            wf = np.array([self.probe_fn(fr, [self.preds[t - win + 1 + i] for i in ids])])
        cmean = float(np.mean([f[1] for f in self.fbuf[-win:]]))
        es = env_signature(self.win_frames[-win:]) if (self.use_registry and self.edge_sig is None) else None
        if self.use_registry and self.edge_sig is None and not self.reg.sigs:                              # 시작 환경을 '기본 가중치'로 등록
            self.reg.add(es); self.reg.adapters[0] = {}; self.cur_env = 0
        known = self.reg.match(es, cmean) if (self.use_registry and self.edge_sig is None) else None
        verify = False                                                           # 재사용·적용한 어댑터의 라벨 없는 검증: 전환/적용 후 첫 온전한 윈도우의 신뢰도를 기대값으로 저장, 이후 그보다 verify_margin 넘게 낮으면 '다른 환경'으로 보고 새로 적응
        if self.verify_margin is not None and self.edge_sig is None and self.use_registry and self.cur_env is not None and self.pending is None and t - win + 1 > self.last_change:
            if self.cur_env not in self.reg.exp: self.reg.exp[self.cur_env] = cmean
            elif cmean < self.reg.exp[self.cur_env] - self.verify_margin: verify = True
        if self.conf_hist and t - self.conf_hist[-1][0] < 2 * win and cmean < self.conf_hist[-1][1] - self.rollback_margin and self.prev_adapter is not None:
            _apply(self.det, self.prev_adapter); self.cur_adapter = self.prev_adapter; self.events.append(("rollback", t)); self.conf_hist.clear(); self.state = "rollback"
        trig = pol.should_trigger(t, wf)
        if self.edge_sig is not None:
            self._edge_track(t, cmean, trig); self.win_frames = []; return
        if verify and not trig: trig = True; known = None; pol.hits = max(pol.hits, 1)
        if pol.kind == "drift" and pol.hits > 0 and self.pending is None and self.state in ("normal", "recovered", "switched", "rollback"): self.state = "drift"
        if self.use_registry and known is not None and known != self.cur_env and self.reg.adapters[known] is not None and self.pending is None:
            self.prev_adapter = self.cur_adapter                                 # 이미 본 환경으로 복귀: 재학습 없이 전환
            _apply(self.det, self.reg.adapters[known]); self.cur_adapter = self.reg.adapters[known]; self.cur_env = known
            self.last_change = t; self.events.append(("switch", t, known)); pol.hits = 0; pol.last = t - pol.cooldown + win; self.state = "switched"      # 재사용한 어댑터가 실제로 맞는지 다음 윈도우에서 다시 판정한다 (유사 환경 오인 시 새로 적응). 쿨다운은 한 윈도우만 적용
        elif trig and self.pending is None:
            env_id = (known if known is not None else self.reg.add(es)) if self.use_registry else len(self.events)
            self._submit(t, env_id)
        elif self.state == "normal" or self.state == "static": pass
        self.win_frames = []

    def result(self):
        win_map = windowed_map(
            self.preds, self.gts, self.n_cls, self.win
        ) if self.has_gt else np.array([])

        win_pr = windowed_pr(
            self.preds, self.gts, self.win,
            iou_thr=0.5, conf_thr=0.25
        ) if self.has_gt else []

        return {
            "preds": self.preds,
            "gts": self.gts,
            "events": self.events,
            "up_bytes": self.up,
            "down_bytes": self.down,
            "win_map": win_map,
            "win_precision": np.array([x["precision"] for x in win_pr]),
            "win_recall": np.array([x["recall"] for x in win_pr]),
            "win_f1": np.array([x["f1"] for x in win_pr]),
            "win_tp": np.array([x["tp"] for x in win_pr]),
            "win_fp": np.array([x["fp"] for x in win_pr]),
            "win_fn": np.array([x["fn"] for x in win_pr]),
            "win_frame_feats": np.stack(self.wff) if self.wff else None,
            "win_env": self.wenv,
            "lat_ms": float(np.mean(self.lat) * 1000),
            "edge_extra": self.edge_frames / max(len(self.preds), 1),
            "off_frames": self.off_count, "off_bytes": self.off_bytes
        }


def run_stream(stream, detector, policy, server, selector="hybrid", budget=16, win=50, pool_size=100, apply_delay=50, rollback_margin=0.05,
               use_registry=True, seed=0, n_cls=6, env_thr=0.08, probe_fn=None, edge_fn=None, edge_sig=None, sig_thr=0.25, gate_margin=0.08, fast_n=0, fast_margin=0.1, verify_edge=False, agree_thr=None, confirm=False, min_post=0, probe_n=6, probe_q=80, probe_scale=1.0, train_q=80, codec="auto", heldout=False, edge_delay=0, conf_tie=0.0, **extra):
    """stream: 항목마다 item["img"], item["gt"]=(boxes,cls), item["env"].  server(frames_bgr, env_id) -> adapter dict."""
    r = StreamRunner(detector, policy, server, selector, budget, win, pool_size, apply_delay, rollback_margin, use_registry, seed, n_cls, env_thr, probe_fn, edge_fn=edge_fn, edge_sig=edge_sig, sig_thr=sig_thr, gate_margin=gate_margin, fast_n=fast_n, fast_margin=fast_margin, verify_edge=verify_edge, agree_thr=agree_thr, confirm=confirm, min_post=min_post, probe_n=probe_n, probe_q=probe_q, probe_scale=probe_scale, train_q=train_q, codec=codec, heldout=heldout, edge_delay=edge_delay, conf_tie=conf_tie, **extra)
    for item in stream: r.step(item["img"], item["gt"], item["env"])
    return r.result()
