#!/bin/bash
# 双击启动 Research Loop。第一次会准备运行环境，之后直接打开网页。
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
HOME_DIR="${RESEARCH_LOOP_HOME:-$HOME/ResearchLoop}"
OWN="$HOME_DIR/.venv/bin/python"
ready() { "$1" -c 'import sys, numpy, pandas, sklearn; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; }

for py in "$RESEARCH_LOOP_PYTHON" "$OWN" python3; do
  if [ -n "$py" ] && ready "$py"; then
    exec "$py" -m lib.graph_loop --home "$HOME_DIR" "$@"
  fi
done

base=""
for py in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$py" >/dev/null 2>&1 && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then base="$py"; break; fi
done
if [ -z "$base" ]; then
  echo "这台电脑还没有 Python 3.10 或更新的版本。"
  echo "请先到 https://www.python.org/downloads/ 下载安装，再双击一次。"
  read -r -p "按回车关闭。"
  exit 1
fi

echo "第一次使用，需要从网上下载计算组件（约 100 MB），放在 $HOME_DIR。"
read -r -p "现在下载吗？输入 y 回车继续：" ok
if [ "$ok" != "y" ] && [ "$ok" != "Y" ]; then echo "没有下载。"; exit 0; fi
mkdir -p "$HOME_DIR"
if "$base" -m venv "$HOME_DIR/.venv" && "$OWN" -m pip install --quiet --disable-pip-version-check numpy pandas scikit-learn; then
  exec "$OWN" -m lib.graph_loop --home "$HOME_DIR" "$@"
fi
echo "没有装好。请检查网络后再双击一次。"
read -r -p "按回车关闭。"
exit 1
