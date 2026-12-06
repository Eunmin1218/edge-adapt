"""results/*.json 에서 단계별·신호별 ablation 표를 만든다 -> results/stages.md.
열: 환경별 윈도우 mAP50 평균, 변화구간 mAP, 회복(윈도우), 업/다운 KB, 서버 호출, 거절 수, 이벤트에서 얻은 측정점(프레임 단위)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
ROWS = [("S0_A", "S0 적응 없음"), ("S1_edge", "S1 엣지 정렬만"), ("S2_edge_reg", "S2 +레지스트리"), ("S3_full", "S3 +서버(전체)"), ("ES_ref", "EdgeSync-lite")]
SIG = [("V_none", "검증 없음"), ("V_conf", "+평균 신뢰도"), ("V_conf_flip", "+뒤집기 일관성"), ("V_conf_flip_heldout", "+보류 프레임(전체)")]
ENVS = ["clear", "rain", "night", "fog"]

def load(tag):
    p = R / f"{tag}.json"
    return json.load(open(p)) if p.exists() else None

def env_means(d):
    wm, we = np.array(d["win_map"], float), np.array(d["win_env"]); return {e: (float(np.nanmean(wm[we == e])) if (we == e).any() else None) for e in ENVS}

def timing(d):
    """이벤트 -> 적응 1건당 측정점(프레임). 한 건 = edge 로 시작(엣지 즉시 단계)해 tx -> srv -> rx -> apply/reject 로 끝나는 묶음.
    t_edge_apply=edge, t_up=tx, srv_sec=서버 실측(초), t_down=rx(적용 지연 모델), t_cloud_apply=apply/reject. 서버를 안 쓰는 단계는 edge 만 채워진다."""
    out = []; cur = None
    for e in d["events"]:
        k = e[0]
        if k == "edge": cur = {"t_edge_apply": e[1]}; out.append(cur)
        elif k == "tx":
            if cur is None or "t_up" in cur: cur = {}; out.append(cur)
            cur["t_up"] = e[1]; cur["up_bytes"] = e[2]; cur["n_frames"] = e[3]
        elif k == "srv" and cur is not None: cur["srv_sec"] = e[2]
        elif k == "rx" and cur is not None: cur["t_down"] = e[1]; cur["down_bytes"] = e[2]
        elif k in ("apply", "reject") and cur is not None: cur["t_cloud_apply"] = e[1]; cur["verdict"] = k
    return out

def fmt(x, n=3): return "—" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))

def table(rows, suffix=""):
    h = "| 구성 | " + " | ".join(ENVS) + " | 변화구간 mAP | 업링크 KB | 다운링크 KB | 서버 호출 | 거절 |\n|---|" + "---|" * (len(ENVS) + 5) + "\n"
    for tag, name in rows:
        d = load(tag + suffix)
        if d is None: h += f"| {name} | " + " | ".join(["(미실행)"] * (len(ENVS) + 5)) + " |\n"; continue
        m = env_means(d); ev = d["events"]
        h += f"| {name} | " + " | ".join(fmt(m[e]) for e in ENVS) + f" | {fmt(d['map_shift_windows'])} | {d['up_bytes']/1024:.1f} | {d['down_bytes']/1024:.1f} | {sum(e[0]=='tx' for e in ev)} | {sum(e[0]=='reject' for e in ev)} |\n"
    return h

md = ["# 단계별 ablation (자동 생성)\n", "## T1. 단계별 기여 — 기본 스트림 (clear→rain→clear→night→clear→fog→clear)\n", table(ROWS),
      "\n## T1b. 복귀 환경 포함 스트림 (비·밤 시퀀스를 한 번 더 이어 붙임, 같은 프레임)\n", table(ROWS, "_recur"),
      "\n## T2. 라벨 없는 검증 신호를 하나씩 더하기 (S3 기준)\n", table(SIG)]
d = load("S3_full")
if d:
    md.append("\n## T3. 적응 1건당 측정점 (S3, 프레임 단위; 10Hz 이면 ÷10 = 초)\n\n| # | t_edge_apply | t_up | 업 바이트 | 서버 초(실측) | t_down | 다운 바이트 | t_cloud_apply | 판정 |\n|---|---|---|---|---|---|---|---|---|\n")
    for i, x in enumerate(timing(d)): md.append(f"| {i+1} | {fmt(x.get('t_edge_apply'))} | {fmt(x.get('t_up'))} | {fmt(x.get('up_bytes'))} | {fmt(x.get('srv_sec'),1)} | {fmt(x.get('t_down'))} | {fmt(x.get('down_bytes'))} | {fmt(x.get('t_cloud_apply'))} | {fmt(x.get('verdict'))} |\n")
(R / "stages.md").write_text("".join(md), encoding="utf-8"); print("".join(md))
