"""Phase 0 配置：路径 / 模型端点。全部可被环境变量覆盖。"""
import os

HOME = os.path.expanduser("~")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

SESSIONS_DIR = os.environ.get("PTM_SESSIONS_DIR", os.path.join(HOME, ".pi", "agent", "sessions"))

# LM Studio（OpenAI 兼容）
BASE_URL = os.environ.get("PTM_BASE_URL", "http://127.0.0.1:1234/v1")
API_KEY = os.environ.get("PTM_API_KEY", "lmstudio")
EMBED_MODEL = os.environ.get("PTM_EMBED_MODEL", "text-embedding-bge-m3")
LLM_MODEL = os.environ.get("PTM_LLM_MODEL", "qwen3-4b-instruct-2507")

TURNS_FILE = os.path.join(DATA_DIR, "turns.jsonl")
SUMMARIES_FILE = os.path.join(DATA_DIR, "summaries.jsonl")
EMB_FILE = os.path.join(DATA_DIR, "embeddings.npz")
EVAL_QUERIES_FILE = os.path.join(PROJECT_ROOT, "phase0", "eval_queries.json")
EVAL_RESULT_FILE = os.path.join(DATA_DIR, "eval_result.json")

# 机器人/自动化会话（heartbeat / waker-chat / tmp）默认不进评测语料
SKIP_BOT_SESSIONS = os.environ.get("PTM_SKIP_BOT", "1") == "1"
