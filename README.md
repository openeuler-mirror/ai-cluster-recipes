# aidc-ai-infra-tui

面向 **openEuler / AI Infra** 推理集群的终端 UI(TUI)工具集,围绕 **MindIE-Motor**(Coordinator + Prefill/Decode 引擎)构建;提供运维控制台、扩缩容流程演示和三个专项验证工具。

## 组件

| 文件 | 用途 | 说明 |
| --- | --- | --- |
| `config.toml` | 环境配置 | 所有部署相关取值集中在此文件;各工具启动时用标准库(`tomllib`)直接解析,缺少必需键会显式报错;迁移到其他集群只需编辑此文件 |
| `main.py` | 运维控制台 | Logo → 环境检查(六项)→ 节点信息(每卡 AI 核利用率、HBM、温度、功耗、驻留实例)→ 特性选择 → 状态栏;其他工具可嵌入同一屏幕运行 |
| `autoscale.py` | 扩缩容演示 | 环境自检 → 稳态基线 → 注入负载并扩容 → 满载观察 → 停止负载并缩容 → 总结;负载由容器内的 `vllm bench serve` 生成 |
| `benchmark.py` | 基准测试 | 遍历输入长度 × 并发数的笛卡尔积逐组执行;输出长度固定为 128,结果表展示 TTFT / TPOT / 端到端时间 |
| `kv_affinity.py` | KV 缓存亲和性验证 | 会话 1 多轮预热建立 KV 归属,随后生成会话 2,两会话并发发送;会话 1 应通过 `kv_cache_affinity` 回到持有实例,会话 2 通过 `load_balance` 分流到其他实例 |
| `mooncake_pool.py` | KV 存储池化验证 | 预热 Mooncake KV 存储,随后以并发 1 顺序执行多轮,每轮向前一轮 prompt 末尾追加 4096 token;报告存储容量与用量,以及每请求命中率(分为前缀缓存与外部前缀缓存) |

## 用法

```bash
python3 main.py            # 交互式:方向键选择,Enter 进入,q 退出

python3 autoscale.py       # 独立运行;Ctrl-C 退出
python3 benchmark.py
python3 kv_affinity.py
python3 mooncake_pool.py
```

## 环境要求

- Python 3.11+ 与 POSIX 终端(安装 `tomli` backport 后,Python 3.8–3.10 亦可运行)
- 主机上装有 `kubectl`,且在目标 namespace 拥有 RBAC 权限;`npu-smi`、`docker`、`hostname -I` 为状态面板提供数据
- 可访问推理集群:
  - Coordinator NodePort(默认 `http://<node-ip>:31015`,OpenAI 兼容的 `/v1/completions` 接口)
  - 可观测性指标端点(默认走本地端口转发,`http://127.0.0.1:31017/metrics`)
- 部分工具在容器内生成负载,依赖 `vllm bench serve` 与容器内 tokenizer 路径

## 注意事项

- 验证工具会变更集群状态(扩容与缩容);`kv_affinity.py` 退出时会恢复 `minReplicas=1`,请仅在测试 namespace 中运行。
- 运行产物写入脚本旁的 `log/` 目录(各工具报告、扩缩容基准日志、基准测试分组日志与缓存结果);该目录自动创建,已被 git 忽略。
