# AI智能客服系统 — 项目文档

> 基于 LangGraph + RAG 的智能客服助手，面向跨境电商（智能家居品类），具备多轮对话、知识库检索、工具调用、人工兜底、评估体系。

---

## 1. 系统架构

```
用户输入 (Streamlit / FastAPI)
         │
         ▼
┌─────────────────────────────────────────────────┐
│                  LangGraph 引擎                   │
│                                                  │
│  classify ──┬── retrieve ──┬── generate ── END   │
│  (意图分类)  │  (向量检索)   │  (回复生成)    │     │
│             ├── order_query ─┘           │      │
│             │  (订单查询)                 │      │
│             ├── address_change ─┘        │      │
│             │  (地址修改)                 │      │
│             └── human_fallback ──────────┘      │
│                (人工兜底)                        │
└─────────────────────────────────────────────────┘
         │                │              │
         ▼                ▼              ▼
   ┌──────────┐   ┌──────────┐   ┌──────────────┐
   │ Chroma   │   │ 千问 LLM  │   │ 工具层       │
   │ 向量库   │   │ qwen-plus│   │ 订单/地址/   │
   │ embedding│   │          │   │ 兜底工单     │
   └──────────┘   └──────────┘   └──────────────┘
         │
         ▼
   test_product.txt
   (10个文档块：产品参数、FAQ)
```

### 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| 对话引擎 | LangGraph 1.2 | StateGraph 管理多轮状态 + 条件路由 |
| LLM | 千问 qwen-plus | DashScope OpenAI 兼容接口 |
| Embedding | 千问 text-embedding-v2 | DashScope 原生 SDK (1536维) |
| 向量数据库 | Chroma 1.5 | 持久化存储，语义相似度检索 |
| 后端框架 | FastAPI + uvicorn | REST API，自动生成 Swagger 文档 |
| 演示界面 | Streamlit 1.57 | 即时聊天 UI，侧边栏监控面板 |
| 评估框架 | RAGAS 0.4 | 四维量化：精确度/忠实度/相关性/召回率 |
| Token 监控 | tiktoken | 实时累计 + 阈值告警 |
| 缓存 | 内存 LRU + TTL | SHA256 键，自动过期淘汰 |

---

## 2. 已完成功能清单

### 2.1 对话引擎 (LangGraph)

| 功能 | 说明 | 对应文件 |
|------|------|------|
| 状态管理 | `CustomerServiceState` 统一管理消息、意图、检索结果、工具结果、置信度 | [src/graph/state.py](src/graph/state.py) |
| 意图分类 | LLM 分类 + 关键词兜底，4种意图：订单查询/地址修改/知识问答/人工兜底 | [src/graph/nodes.py](src/graph/nodes.py#L25) |
| 条件路由 | `route_by_intent` 按意图分发到不同处理节点 | [src/graph/router.py](src/graph/router.py#L22) |
| 回复生成 | 拼装检索结果+工具数据+用户画像，送入 LLM 生成回复 | [src/graph/nodes.py](src/graph/nodes.py#L96) |
| 置信度检查 | 低置信度 (<0.6) 自动转人工，避免胡说 | [src/graph/nodes.py](src/graph/nodes.py#L139) |
| API 容错 | `classify_node` LLM 异常时自动切关键词分类，保证服务不中断 | [src/graph/nodes.py](src/graph/nodes.py#L40) |

### 2.2 RAG 检索管线

| 功能 | 说明 | 对应文件 |
|------|------|------|
| 文档切分 | 按段落/标题自动切 `test_product.txt` 为 10 个语义块 | [src/seed_data.py](src/seed_data.py) |
| 向量化 | 千问 text-embedding-v2 生成 1536 维向量 | [src/rag/retriever.py](src/rag/retriever.py) |
| 语义检索 | `retrieve_node` 从 Chroma 取 Top-3，相似度阈值 0.8 过滤 | [src/graph/nodes.py](src/graph/nodes.py#L57) |
| 上下文组装 | 拼接 用户画像 + 检索文档，截断到 2000 tokens | [src/rag/context.py](src/rag/context.py#L29) |
| 来源引用 | 回复末尾附 `📎 参考来源: xxx` | [src/graph/nodes.py](src/graph/nodes.py#L115) |

### 2.3 工具层

| 功能 | 说明 | 对应文件 |
|------|------|------|
| 订单查询 | 按 user_id/order_id 查订单状态、商品、地址、时间 | [src/tools/orders.py](src/tools/orders.py) |
| 地址修改 | 查当前地址 + 修改为新地址，返回新旧对比 | [src/tools/address.py](src/tools/address.py) |
| 人工兜底 | 生成工单号，进入人工队列，提供状态追踪 | [src/tools/fallback.py](src/tools/fallback.py) |

### 2.4 记忆系统

| 功能 | 说明 | 对应文件 |
|------|------|------|
| 用户画像 | 偏好设置、历史摘要、最后活跃时间 | [src/memory/user_memory.py](src/memory/user_memory.py) |
| 对话历史 | 每轮记录 Q&A + 时间戳，限 50 条 | [src/memory/user_memory.py](src/memory/user_memory.py#L19) |
| 上下文窗口 | 最近 20 轮自动裁旧 | [src/memory/conversation.py](src/memory/conversation.py) |

### 2.5 工程配套

| 功能 | 说明 | 对应文件 |
|------|------|------|
| Token 监控 | tiktoken 实时统计，超 100,000 告警 | [src/monitoring/token_tracker.py](src/monitoring/token_tracker.py) |
| 响应缓存 | 相同用户+相同问题 SHA256 去重，TTL 1小时，LRU 淘汰 | [src/monitoring/cache.py](src/monitoring/cache.py) |
| RAGAS 评估 | context_precision / faithfulness / answer_relevancy / context_recall | [src/evaluation/ragas_eval.py](src/evaluation/ragas_eval.py) |

### 2.6 多入口

| 入口 | 用途 | 启动命令 |
|------|------|------|
| Streamlit | 🎯 可视化聊天 + 侧边栏监控 | `streamlit run streamlit_app.py` |
| FastAPI | REST API 服务 (含 Swagger 文档) | `python -m src.main` → :8000 |
| CLI 演示 | 7 场景自动化回归测试 | `python demo.py` |
| RAGAS 评估 | 四维量化报告 | `python eval_demo.py` |
| 知识库初始化 | 从 txt 文件导入向量库 | `python -m src.seed_data` |

---

## 3. 生产上线待办

### 3.1 数据持久化 (优先级：高)

| 项目 | 现状 | 方案 |
|------|------|------|
| 用户数据 | `UserMemory` 内存 dict，重启丢失 | SQLAlchemy + PostgreSQL/MySQL |
| 订单数据 | `orders.py` 硬编码 2 条 mock | 对接平台订单服务 API |
| 地址数据 | `address.py` 内存 dict | 写入用户表或 CRM 系统 |
| 工单数据 | `fallback.py` 内存 list | 对接工单系统或写入 tickets 表 |
| 对话历史 | `ConversationStore` 内存 dict | Redis / DB chat_history 表 |
| 向量库 | `Chroma` 本地文件 | 迁移到 Qdrant / Pinecone / Weaviate 云端 |

### 3.2 认证与安全 (优先级：高)

| 项目 | 说明 |
|------|------|
| 用户登录 | JWT 或 OAuth2，接平台现有账号体系 |
| API 鉴权 | FastAPI 中间件校验 token，禁止未授权访问 |
| 密钥管理 | `.env` 文件不提交，生产用环境变量或 Vault |
| 敏感信息 | 地址、手机号脱敏记录日志 |

### 3.3 工具对接真实 API (优先级：高)

| 模块 | 当前 | 需改造 |
|------|------|------|
| [src/tools/orders.py](src/tools/orders.py) | mock dict | `GET /api/orders?user_id=xxx` |
| [src/tools/address.py](src/tools/address.py) | mock dict | `GET/POST /api/users/address` |
| [src/tools/fallback.py](src/tools/fallback.py) | 内存队列 | 工单系统 API / 企业微信通知 |

### 3.4 性能与并发 (优先级：中)

| 项目 | 现状 | 方案 |
|------|------|------|
| 并发处理 | 单线程同步 `invoke` | 改为 `ainvoke` + FastAPI async |
| 流式输出 | LLM 全部生成完才返回 | `ChatOpenAI(streaming=True)` + SSE |
| 连接池 | 每次请求新建连接 | httpx 连接池复用 |
| 队列 | 无 | 高并发时引入 Redis Queue / Celery |

### 3.5 知识库管理 (优先级：中)

| 项目 | 现状 | 方案 |
|------|------|------|
| 文档导入 | 手动跑 `seed_data.py` | 后台管理页面上传 + 自动切分入库 |
| 增量更新 | 全量重建 Chroma | 增量 upsert + 版本管理 |
| 多源对接 | 仅本地 txt | 接 FAQ 系统 / 商品 CMS / Confluence |

### 3.6 运维与监控 (优先级：中)

| 项目 | 现状 | 方案 |
|------|------|------|
| 日志 | `print` 警告 | structlog / loguru 结构化日志 |
| 指标 | tiktoken 内存计数 | Prometheus + Grafana 面板 |
| 告警 | 控制台 warn | 钉钉/飞书/企业微信 Webhook |
| 容器化 | 裸跑 | Dockerfile + docker-compose |
| CI/CD | 无 | GitHub Actions 跑 demo.py + eval_demo.py |

### 3.7 效果优化 (优先级：低)

| 项目 | 说明 |
|------|------|
| Prompt 调优 | 按真实对话日志迭代 System Prompt |
| 混合检索 | BM25 + 向量融合，提升召回 |
| Rerank | 粗排后加精排模型 |
| 多语言 | 英文客户自动切换英文回复 |
| A/B 测试 | 多版 prompt/模型并行对比 |

---

## 4. 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置千问 API (编辑 .env)
# LLM_API_KEY=sk-xxx
# LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 3. 初始化知识库
python -m src.seed_data

# 4. 启动 Streamlit 演示
streamlit run streamlit_app.py

# 或者启动 API 服务
python -m src.main
# → http://localhost:8000/docs 查看接口文档
```

## 5. 项目结构

```
demo1/
├── .env                        # API 密钥配置 (不提交)
├── .env.example                # 配置模板
├── requirements.txt            # 依赖清单
├── test_product.txt            # 知识库源文件
├── streamlit_app.py            # Streamlit 可视化界面
├── demo.py                     # CLI 回归测试
├── eval_demo.py                # RAGAS 评估脚本
└── src/
    ├── main.py                 # FastAPI 入口
    ├── config.py               # 配置管理 (pydantic-settings)
    ├── seed_data.py            # 知识库初始化
    ├── graph/
    │   ├── state.py            # 对话状态 TypedDict
    │   ├── nodes.py            # 6 个图节点 (分类/检索/订单/地址/生成/兜底)
    │   └── router.py           # StateGraph 编译 + 条件路由
    ├── rag/
    │   ├── retriever.py        # Chroma + 千问 Embedding
    │   └── context.py          # 意图分类 + 上下文组装
    ├── memory/
    │   ├── user_memory.py      # 用户画像 + 交互历史
    │   └── conversation.py     # 多轮对话管理
    ├── tools/
    │   ├── orders.py           # 订单查询工具
    │   ├── address.py          # 地址修改工具
    │   └── fallback.py         # 人工兜底工单
    ├── monitoring/
    │   ├── token_tracker.py    # Token 用量监控
    │   └── cache.py            # 响应缓存
    ├── evaluation/
    │   └── ragas_eval.py       # RAGAS 四维评估
    └── api/
        └── routes.py           # REST API 路由 (chat/orders/address/token-usage)
```