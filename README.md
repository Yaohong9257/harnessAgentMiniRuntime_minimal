最小可运行的 Agent Runtime 示例

1. 保留的核心闭环
   receive(task) -> prepareMessage -> 循环 [ requestLLM -> 执行 tool_calls -> 回填 tool 消息 ]
   -> 没有 tool_calls 时输出最终回答。

运行：
    python harnessAgentMiniRuntime_minimal.py "你的任务"
    python harnessAgentMiniRuntime_minimal.py           # 使用默认示例任务

依赖：本地 Ollama（http://localhost:11434）与一个支持 tool calling 的模型。
