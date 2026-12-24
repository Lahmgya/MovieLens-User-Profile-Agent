"""Read-only profile lookup with optional local tool calling."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def lookup(tool, uid):
    if tool == "metrics":
        return json.loads((ROOT / "metrics.json").read_text())
    if tool == "profile":
        users = json.loads((ROOT / "profiles.json").read_text())
        return users.get(str(uid), {"error": "未知用户"})
    raise ValueError("不支持的工具")


def ask(question, uid, model):
    tools = [{"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": {}, "required": []}}}
        for name, desc in [("profile", "查询当前用户的评分记录与偏好"),
                           ("metrics", "查询离线预测指标与分组表现")]]
    messages = [{"role": "system", "content":
                 "先调用工具，再用中文简答。高分为至少4星。top_genres依次是类型、样本数、平滑高分率。只引用工具返回的数字，禁止推测身份。"},
                {"role": "user", "content": question}]
    for _ in range(3):
        body = dict(model=model, messages=messages, tools=tools, stream=False, think=False, options={"temperature": 0, "num_predict": 256})
        req = Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as response:
            reply = json.load(response)["message"]
        if not reply.get("tool_calls"):
            if len(messages) == 2:
                raise ValueError("模型没有调用工具，未生成报告")
            return reply["content"]
        messages.append(reply)
        for call in reply["tool_calls"]:
            tool = call["function"]["name"]
            result = lookup(tool, uid)
            print(f"调用工具  {tool}  |  用户 {uid}", flush=True)
            messages.append(dict(role="tool", tool_name=tool, content=json.dumps(result)))
    raise ValueError("已达到工具调用轮数上限")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, default=1)
    parser.add_argument("--model", help="本机已安装、支持工具调用的 Ollama 模型名")
    parser.add_argument("--ask", default="该用户偏好哪些类型？给出样本数和高分率。")
    args = parser.parse_args()
    if args.model:
        try:
            print(f"本地模型  {args.model}\n问题  {args.ask}", flush=True)
            answer = ask(args.ask, args.user, args.model)
            if not answer.strip():
                raise ValueError("模型回答为空")
            print("模型回答\n" + answer)
            raise SystemExit(0)
        except (OSError, ValueError, KeyError) as error:
            raise SystemExit(f"模型调用失败：{error}")
    print(json.dumps(lookup("profile", args.user), ensure_ascii=False, indent=2))
