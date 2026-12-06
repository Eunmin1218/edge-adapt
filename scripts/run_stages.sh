#!/usr/bin/env bash
# 멘토링 반영: 단계별 정량 ablation (S0 적응 없음 → S1 엣지 통계정렬만 → S2 +레지스트리 재사용 → S3 +서버 어댑터(전체 V7q)) 과
# 라벨 없는 검증 신호를 하나씩 더하는 ablation. 모든 실행은 같은 스트림·시드·적용 지연을 쓴다.
#   BUDGET=16 DELAY=100 SEED=0 bash scripts/run_stages.sh
set -e
B=${BUDGET:-16}; DELAY=${DELAY:-100}; SEED=${SEED:-0}
R="python scripts/run_experiment.py --budget $B --delay $DELAY --seed $SEED"
for sp in eval eval_recur; do
  suf=""; [ "$sp" = "eval_recur" ] && suf="_recur"
  $R --split $sp --method A --tag S0_A$suf                                              # S0: 적응 없음
  $R --split $sp --method V7 --v7opt stage=S1 --tag S1_edge$suf                         # S1: 엣지 통계정렬만(서버·레지스트리 없음)
  $R --split $sp --method V7 --v7opt stage=S2 --tag S2_edge_reg$suf                     # S2: S1 + 환경 서명 레지스트리 재사용
  $R --split $sp --method V7 --v7opt stage=S3 --tag S3_full$suf                         # S3: 전체(서버 어댑터 + 라벨 없는 검증)
  $R --split $sp --method ES --tag ES_ref$suf                                           # 기준: EdgeSync-lite
done
# 라벨 없는 검증 신호 ablation (S3 에서 하나씩 끔 / 하나씩 추가): 검증 없음 → +평균 신뢰도 → +뒤집기 일관성 → +보류 프레임 검증
$R --split eval --method V7 --v7opt "stage=S3,lf_verify=False,verify_edge=False,fc_margin=None,heldout=False" --tag V_none
$R --split eval --method V7 --v7opt "stage=S3,fc_margin=None,heldout=False" --tag V_conf
$R --split eval --method V7 --v7opt "stage=S3,heldout=False" --tag V_conf_flip
$R --split eval --method V7 --v7opt "stage=S3" --tag V_conf_flip_heldout
python scripts/stage_report.py
