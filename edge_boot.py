"""엣지 실행기 (노트북). 서버(Colab)에서 엣지 실행 묶음(코드·학생 모델·저장 어댑터)을 받아 live\\ 에 풀고 엣지 노드를 실행한다.
사용 (PowerShell, C:\\edge-adapt 에서):
  .\\.venv\\Scripts\\python.exe edge_boot.py --server https://xxxx.trycloudflare.com --token TOKEN
  옵션: --source grad_eval | grad_eval_L1 | C:\\영상.mp4 | cam:0     --refresh (묶음 다시 받기)"""
import argparse, io, os, subprocess, sys, zipfile
from pathlib import Path
import requests

ap = argparse.ArgumentParser(); ap.add_argument('--server', required=True); ap.add_argument('--token', required=True)
ap.add_argument('--source', default='grad_eval'); ap.add_argument('--refresh', action='store_true'); ap.add_argument('--port', default='8700')
a = ap.parse_args()
LIVE = Path(__file__).resolve().parent / 'live'
if a.refresh or not (LIVE / 'scripts/edge_live.py').exists():
    print('downloading edge bundle from server ...', flush=True)
    r = requests.get(a.server.rstrip('/') + '/bundle/code.zip', headers={'x-token': a.token}, timeout=600); r.raise_for_status()
    LIVE.mkdir(exist_ok=True); zipfile.ZipFile(io.BytesIO(r.content)).extractall(LIVE)
    print('bundle %.1f MB -> %s' % (len(r.content) / 1e6, LIVE), flush=True)
sys.exit(subprocess.call([sys.executable, str(LIVE / 'scripts/edge_live.py'), '--server', a.server, '--token', a.token, '--source', a.source, '--port', a.port]))
