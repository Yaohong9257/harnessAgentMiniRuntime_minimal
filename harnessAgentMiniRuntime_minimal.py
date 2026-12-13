"""
最小可运行的 Agent Runtime 示例

相比原版的删减：

1. 去掉 PermissionManager（权限检查）
   - 工具调用直接执行，不再区分 EXECUTE / CONFIRM / DENY。
   - 同时去掉只服务于权限分支的 confirmToUser()。

2. 去掉 StateManager（状态管理 / Checkpoint 持久化）
   - 不再落盘 ./agent_checkpoints/*.json。
   - 任务状态（loop_count、status、final_answer）直接放在实例属性上。
   - 去掉 saveState() / resumeTask()，运行完即结束，不支持断点恢复。

3. 保留的核心闭环
   receive(task) -> prepareMessage -> 循环 [ requestLLM -> 执行 tool_calls -> 回填 tool 消息 ]
   -> 没有 tool_calls 时输出最终回答。

运行：
    python harnessAgentMiniRuntime_minimal.py "你的任务"
    python harnessAgentMiniRuntime_minimal.py           # 使用默认示例任务

依赖：本地 Ollama（http://localhost:11434）与一个支持 tool calling 的模型。
"""

import os
import sys
import json
import uuid
import traceback

import requests


# ── Ollama 配置 & 工具定义 ────────────────────────────────────
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3.8:27b-mlx"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取指定路径的文件内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "创建或写入指定路径的文本文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


class MiniAgentRuntime:

    MAX_LOOP_COUNT = 10

    class ToolExecutor:

        def __init__(self):
            # 工具注册表：工具名称 -> 工具函数
            self.registry = {
                "read_file": self.read_file,
                "write_file": self.write_file,
            }

        def execCalling(self, function, params):
            print(f"[ToolExecutor] 执行工具: {function}")
            print(f"[ToolExecutor] 参数: {params}")

            try:
                tool = self.registry.get(function)

                if tool is None:
                    return {"success": False, "error": f"工具不存在{function}"}

                if not isinstance(params, dict):
                    return {"success": False, "error": "工具参数必须是 JSON Object"}

                data = tool(**params)

                return {"success": True, "data": data}

            except Exception as e:
                print(f"[ToolExecutor] 工具执行异常: {type(e).__name__}: {e}")
                traceback.print_exc()

                return {
                    "success": False,
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "traceback": traceback.format_exc(),
                }

        # 注意：实例方法必须有 self
        def read_file(self, path):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"文件不存在:{path}")

            with open(path, "r", encoding="utf-8") as f:
                return f.read()

        def write_file(self, path, content, overwrite=False):
            if os.path.exists(path) and not overwrite:
                raise FileExistsError(path)

            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)

            with open(path, "w", encoding="utf-8") as f:
                f.write(content)

            return {"path": path, "size": len(content), "success": True}

    # Runtime 初始化
    def __init__(self, context=None):
        self.context = context

        self.toolExecutor = self.ToolExecutor()

        self.messageList = []
        self.loopCount = 0
        self.status = "IDLE"
        self.finalAnswer = None

    # 接收任务并开跑
    def receive(self, task):
        print(f"[Runtime] 接收任务: {task}")

        self.messageList = self.prepareMessage(task)
        self.loopCount = 0
        self.status = "RUNNING"
        self.finalAnswer = None

        self.agentLoop()

        return self.finalAnswer

    # Agent Loop
    def agentLoop(self):
        try:
            while self.loopCount < self.MAX_LOOP_COUNT:

                self.loopCount += 1

                print(f"\n========== Agent Loop {self.loopCount} ==========")

                # 1. 请求 LLM，获取完整 Assistant Message
                assistant_message = self.requestLLM(self.messageList)
                print(assistant_message)

                # 2. 保存完整 Assistant Message
                self.messageList.append(assistant_message)

                # 3. 提取工具调用
                tool_calls = assistant_message["tool_calls"]

                # 4. 没有工具调用，说明本轮任务完成
                if not tool_calls:
                    self.finalAnswer = assistant_message["content"]
                    self.status = "COMPLETED"

                    print("Agent 最终回答：", self.finalAnswer)
                    print("[Runtime] Task Finished")
                    return

                # 5. 直接执行所有工具调用（无权限检查）
                for tc in tool_calls:
                    toolCallId = tc["id"]
                    function = tc["function"]
                    params = tc["params"]

                    result = self.toolExecutor.execCalling(function, params)

                    # 6. 将工具结果追加到消息列表
                    self.messageList.append({
                        "role": "tool",
                        "name": function,
                        "tool_call_id": toolCallId,
                        "result": result,
                    })

            # 超出最大循环次数
            self.status = "FAILED"
            print("[Runtime] Max loop count reached")

        except Exception as e:
            print(f"[Runtime] Error: {e}")
            print(traceback.format_exc())

            self.status = "FAILED"

    # 初始化消息
    def prepareMessage(self, task):
        return [{"role": "user", "content": task}]

    # 请求 Ollama
    def requestLLM(self, messageList):
        print("[Runtime] → Ollama request")

        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": self._to_ollama_messages(messageList),
                "tools": TOOLS,
                "stream": False,
            },
            timeout=120,
        )
        response.raise_for_status()

        msg = response.json()["message"]

        # 统一返回完整 Assistant Message
        assistant_message = {
            "role": "assistant",
            "content": msg.get("content", ""),
            "tool_calls": [],
        }

        for tc in msg.get("tool_calls", []):
            assistant_message["tool_calls"].append({
                "id": tc.get("id") or str(uuid.uuid4()),
                "function": tc["function"]["name"],
                "params": tc["function"]["arguments"],
            })

        return assistant_message

    # 内部消息格式 -> Ollama 消息格式
    def _to_ollama_messages(self, messageList):
        ollama_messages = []

        for msg in messageList:

            if msg["role"] == "assistant" and msg.get("tool_calls"):
                ollama_messages.append({
                    "role": "assistant",
                    "content": msg.get("content", ""),
                    "tool_calls": [
                        {
                            "function": {
                                "name": tc["function"],
                                "arguments": tc["params"],
                            }
                        }
                        for tc in msg["tool_calls"]
                    ],
                })

            elif msg["role"] == "tool":
                ollama_messages.append({
                    "role": "tool",
                    "tool_name": msg["name"],
                    "content": json.dumps(msg["result"], ensure_ascii=False),
                })

            else:
                ollama_messages.append({
                    "role": msg["role"],
                    "content": msg.get("content", ""),
                })

        return ollama_messages


def main():
    task = " ".join(sys.argv[1:]).strip() or (
        "将 /tmp/tmp.md "
        "文件里的表格提取出来，存到同级单独的markdown文件里"
    )

    agent = MiniAgentRuntime()
    agent.receive(task)
    print(f"\n[Runtime] 结束状态: {agent.status}")


if __name__ == "__main__":
    main()
