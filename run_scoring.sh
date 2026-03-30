#!/bin/zsh
set -euo pipefail

echo "-----------------------------------------"
echo "FX scoring started: $(date)"
echo "-----------------------------------------"

# ================================
# conda 初期化
# ================================
source "$HOME/opt/anaconda3/etc/profile.d/conda.sh"
conda activate fx_modeling

# ================================
# プロジェクトディレクトリへ移動
# ================================
PROJECT_ROOT="$HOME/dev/fx_trade"
cd "$PROJECT_ROOT"

# ================================
# .env 読み込み（秘密情報）
# ================================
if [ -f "$PROJECT_ROOT/.env" ]; then
  set -a
  source "$PROJECT_ROOT/.env"
  set +a
else
  echo "[ERROR] .env file not found at $PROJECT_ROOT/.env"
  exit 1
fi

# ================================
# 必須環境変数チェック
# ================================
if [ -z "${TWELVEDATA_API_KEY:-}" ]; then
  echo "[ERROR] TWELVEDATA_API_KEY is not set"
  exit 1
fi

# Slackは任意（あってもなくてもOK）
if [ -z "${FX_SLACK_WEBHOOK_URL:-}" ]; then
  echo "[WARN] FX_SLACK_WEBHOOK_URL is not set (Slack通知なし)"
fi

# ================================
# スコアリング実行
# ================================
python src/fx_model/scoring.py \
  --write-log \
  --notify slack \
  --notify-on always

# ================================
# 完了ログ
# ================================
echo "-----------------------------------------"
echo "FX scoring finished: $(date)"
echo "-----------------------------------------"