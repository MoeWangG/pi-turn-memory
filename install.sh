#!/usr/bin/env bash
# pi-turn-memory 安装脚本：建软链 + 自检
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
EXT_DIR="${HOME}/.pi/agent/extensions"
SRC="$REPO/extension/turn-memory.ts"
LINK="$EXT_DIR/turn-memory.ts"

echo "==> pi-turn-memory 安装"

if [ ! -d "${HOME}/.pi/agent" ]; then
  echo "✗ 没找到 ~/.pi/agent —— 先安装 pi 再来" >&2
  exit 1
fi

mkdir -p "$EXT_DIR"
if [ -e "$LINK" ] && [ ! -L "$LINK" ]; then
  mv "$LINK" "$LINK.bak.$(date +%s)"
  echo "  已有同名文件，备份为 $LINK.bak.*"
fi
ln -sfn "$SRC" "$LINK"
echo "✓ 扩展已链接：$LINK -> $SRC"

command -v node >/dev/null 2>&1 && echo "✓ node $(node -v)" || echo "! 没找到 node（pi 自带的话可忽略）"
command -v python3 >/dev/null 2>&1 && echo "✓ python3 $(python3 -V 2>&1 | awk '{print $2}')" || echo "! 没找到 python3（只在导入历史时才需要）"

# LM Studio 自检 + 向量模型自动补齐（开箱即用）
LM_BASE="${PTM_LM_BASE:-http://127.0.0.1:1234/v1}"
if curl -s -m 2 "${LM_BASE}/models" >/dev/null 2>&1; then
  echo "✓ LM Studio 在线：$LM_BASE"
else
  echo "! LM Studio 没响应（$LM_BASE）—— 打开 LM Studio（或 lms server start）"
fi

if command -v lms >/dev/null 2>&1 && lms ls 2>/dev/null | grep -q "text-embedding-bge-m3"; then
  echo "✓ 已有 text-embedding-bge-m3（0.6 GB，必需）"
else
  echo "… 还没装 text-embedding-bge-m3（0.6 GB，必需）→ 尝试自动下载"
  if command -v lms >/dev/null 2>&1 && lms get text-embedding-bge-m3 -y >/dev/null 2>&1; then
    echo "✓ 已下载 text-embedding-bge-m3"
  else
    echo "! 自动下载没成 —— 手动：LM Studio 里搜 text-embedding-bge-m3 下载，或 lms get text-embedding-bge-m3 -y"
  fi
fi

if [ -f "${HOME}/.pi/agent/auth.json" ] && grep -q '"deepseek"' "${HOME}/.pi/agent/auth.json" 2>/dev/null; then
  echo "✓ 检测到 deepseek key → 摘要默认走云端（约 0.005 元/轮）"
  echo "  要全本地: export PTM_SUMMARY_BACKEND=lmstudio   不要摘要: export PTM_SUMMARY_BACKEND=off"
else
  echo "! 没检测到 deepseek key → 摘要走本地模型（PTM_SUMMARY_MODEL；没有这个模型就不生成摘要，其它功能照常）"
fi

cat <<'EOF'

==> 下一步
   1. 在 pi 里敲 /reload（或重启 pi）
   2. 敲 /turnmemory 看状态

   可选：把历史对话也导入
     ./scripts/import_history.sh

   更多：docs/DESIGN.md（设计） · docs/EXPERIMENTS.md（实验） · docs/MODELS.md（模型选型）
EOF
