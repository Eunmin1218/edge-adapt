import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim import StreamRunner


# 실제 영상 대신 가상의 실험 결과 구성
runner = StreamRunner.__new__(StreamRunner)

runner.win = 2
runner.n_cls = 1
runner.has_gt = True

# 실제 정답: 프레임마다 자동차 2대
gt = (
    np.array([[0, 0, 10, 10], [20, 20, 30, 30]]),
    np.array([0, 0])
)

runner.gts = [gt for _ in range(4)]

# 정상 환경: 자동차 2대 모두 탐지
normal_pred = (
    np.array([[0, 0, 10, 10], [20, 20, 30, 30]]),
    np.array([0.80, 0.84]),
    np.array([0, 0])
)

# 변화 환경: 신뢰도는 상승하지만 자동차 1대 누락
drift_pred = (
    np.array([[0, 0, 10, 10]]),
    np.array([0.95]),
    np.array([0])
)

runner.preds = [
    normal_pred,
    normal_pred,
    drift_pred,
    drift_pred
]

# 프레임별 감지 신호 7개
runner.wff = [
    np.array([
        [2, 0.82, 0.02, 0.82, 0.02, 0, 0],
        [2, 0.82, 0.02, 0.82, 0.02, 0, 0]
    ]),
    np.array([
        [1, 0.95, 0, 0.95, 0, 0.5, 0.3],
        [1, 0.95, 0, 0.95, 0, 0, 0]
    ])
]

runner.wenv = ["clear", "night"]
runner.events = []
runner.up = 0
runner.down = 0
runner.lat = [0.01] * 4
runner.edge_frames = 0

# 실제 StreamRunner 평가 함수 실행
r = runner.result()

confidence = r["win_frame_feats"][:, :, 1].mean(axis=1)

print("Confidence:", confidence)
print("mAP50:", r["win_map"])
print("Precision:", r["win_precision"])
print("Recall:", r["win_recall"])
print("F1:", r["win_f1"])
print("TP:", r["win_tp"])
print("FP:", r["win_fp"])
print("FN:", r["win_fn"])
print("Environment:", r["win_env"])

# 예상 결과 검증
assert np.allclose(confidence, [0.82, 0.95])
assert np.allclose(r["win_precision"], [1.0, 1.0])
assert np.allclose(r["win_recall"], [1.0, 0.5])
assert r["win_map"][1] < r["win_map"][0]

print("\nIntegration Test PASSED")