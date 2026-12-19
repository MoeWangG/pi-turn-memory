#!/usr/bin/env bash
# 把现有的 pi 会话历史导入 turn-memory 存储：
#   切 turn → 生成摘要（本地模型）→ 建向量 → 灌进 ~/.pi/turn-memory/
#
# 需要：python3 + numpy；LM Studio 里的 text-embedding-bge-m3；
#       摘要模型（PTM_LLM_MODEL，默认 qwen3-4b-instruct-2507，可用环境变量覆盖）
# 用法：./scripts/import_history.sh
set -euo pipefail

cd "$(dirname "$0")/.."
export PTM_LLM_MODEL="${PTM_LLM_MODEL:-qwen3-4b-instruct-2507}"
python3 - <<'PY'
import importlib.util, sys
sys.exit(0 if importlib.util.find_spec("numpy") else 1)
PY
echo "==> 1/4 切 turn（读 ~/.pi/agent/sessions）"
python3 phase0/extract_turns.py

echo "==> 2/4 生成摘要（本地模型 ${PTM_LLM_MODEL}，断点续跑；第一次会跑比较久）"
echo "    想用更快的模型：PTM_LLM_MODEL=qwen3.5-4b ./scripts/import_history.sh"
echo "    想用质量更好的：PTM_LLM_MODEL=gemma-4-12b-coder-fable5-composer2.5 ./scripts/import_history.sh"
python3 phase0/summarize.py --workers 4

echo "==> 3/4 建向量（summary / user / concat 三套）"
python3 phase0/embed_index.py

echo "==> 4/4 灌进 ~/.pi/turn-memory/"
python3 phase1/seed_store.py

echo
echo "完成。在 pi 里敲 /reload 后，/turnmemory 应该能看到卡片数。"
echo "可选：再建故事线（更慢，见 docs/EXPERIMENTS.md）"
echo "  python3 phase2/build_storylines.py && python3 phase2/seed_storylines.py"
