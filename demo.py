"""Run the local Qwen demo and keep a readable transcript."""
import io
import os
import shutil
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from urllib.request import urlopen
from assistant import ask, lookup

ROOT = Path(__file__).resolve().parent
MODEL = "qwen3-profile:1.7b"
QUESTION = "请调用 profile 工具，列出该用户偏好的三个电影类型及各自的评分样本数，用中文回答。"


def online():
    try:
        with urlopen("http://127.0.0.1:11434/api/version", timeout=2) as res:
            return res.status == 200
    except OSError:
        return False


def run():
    print(f"用户画像 Agent  |  {MODEL}  |  MovieLens 用户 1")
    print(QUESTION)
    answer = ask(QUESTION, 1, MODEL)
    if not answer.strip():
        raise ValueError("未收到模型回答")
    print("\n模型回答\n" + answer)
    print("\n核对工具返回值（类型 / 评分条数 / 平滑高分率）")
    for genre, count, rate in lookup("profile", 1)["top_genres"]:
        print(f"{genre:12} {count:3}  {rate:.1%}")


if __name__ == "__main__":
    server = None
    try:
        if not online():
            exe = shutil.which("ollama")
            if not exe:
                raise SystemExit("请先安装 Ollama")
            server = subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL)
            for _ in range(30):
                if online():
                    break
                time.sleep(.5)
        print("正在请求本机模型，首次加载需要一点时间…", flush=True)
        output = io.StringIO()
        with redirect_stdout(output):
            run()
        print(output.getvalue())
        (ROOT / "演示结果.txt").write_text(output.getvalue(), encoding="utf-8")
    finally:
        if server and server.poll() is None:
            server.terminate()
            server.wait(timeout=15)
