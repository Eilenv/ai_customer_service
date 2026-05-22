# AI智能客服系统 — 具备高级 RAG 能力

> 基于 **LangGraph + Chroma + 千问大模型** 的智能客服助手，面向跨境电商场景（智能家居品类），支持多轮对话、知识库检索、工具调用、人工兜底、量化评估。

---

## 项目亮点

- **LangGraph 状态机**：7 节点 StateGraph 管理对话状态与任务路由，非简单的 if-else
- **完整 RAG 管线**：文档切分 → 向量化 → 语义检索 → 上下文组装 → 来源引用
- **双模式运行**：有 API Key 走真实 LLM，无 Key 自动切关键词兜底，演示不受限
- **评估闭环**：RAGAS 四维量化 + Token 监控 + 缓存层，工程意识拉满
- **多入口**：Streamlit 可视化演示 + FastAPI REST 接口 + CLI 自动化测试

---

## 项目结构

```
demo1/
├── README.md
├── PROJECT_DOCS.md             # 详细技术文档（架构图、功能表、上线待办）
├── requirements.txt
├── .env.example                # 配置模板（可安全提交）
├── .gitignore
├── test_product.txt            # 知识库源文件
├── streamlit_app.py            # 可视化聊天界面
├── demo.py                     # CLI 自动化验证（8 场景）
├── eval_demo.py                # RAGAS 评估脚本
├── src/
│   ├── main.py                 # FastAPI 入口
│   ├── config.py               # 配置管理
│   ├── seed_data.py            # 知识库初始化
│   ├── graph/                  # LangGraph 引擎
│   │   ├── state.py            #   对话状态定义
│   │   ├── nodes.py            #   6 个图节点
│   │   └── router.py           #   条件路由 + 图编译
│   ├── rag/                    # RAG 检索
│   │   ├── retriever.py        #   Chroma + 千问 Embedding
│   │   └── context.py          #   意图分类 + 上下文组装
│   ├── tools/                  # 工具层
│   │   ├── orders.py           #   订单查询
│   │   ├── address.py          #   地址修改
│   │   └── fallback.py         #   人工兜底
│   ├── memory/                 # 记忆系统
│   │   ├── user_memory.py      #   用户画像
│   │   └── conversation.py     #   对话历史
│   ├── monitoring/             # 工程配套
│   │   ├── token_tracker.py    #   Token 监控
│   │   └── cache.py            #   响应缓存
│   ├── evaluation/             # 评估
│   │   └── ragas_eval.py       #   RAGAS 四维评估
│   └── api/
│       └── routes.py           # REST API 路由
```

---

## 核心架构

```
用户输入
    │
    ▼
┌─────────────────────────────────────────────┐
│              LangGraph 对话引擎               │
│                                              │
│  classify ──┬── retrieve ──┬── generate ── END│
│  (意图分类)  │  (向量检索)   │  (回复生成)      │
│             ├── order_query ─┘               │
│             ├── address_change ─┘            │
│             └── human_fallback ──────────────┘│
└─────────────────────────────────────────────┘
    │              │               │
    ▼              ▼               ▼
┌──────┐   ┌──────────┐   ┌──────────────┐
│Chroma│   │ 千问 LLM  │   │ 工具层       │
│向量库│   │ qwen-plus│   │ 订单/地址/   │
└──────┘   └──────────┘   │ 兜底         │
                          └──────────────┘
```

### 技术栈

| 层级 | 技术 |
|------|------|
| 对话引擎 | LangGraph 1.2 |
| 大模型 | 千问 qwen-plus (OpenAI 兼容协议) |
| 向量化 | 千问 text-embedding-v2 (1536维) |
| 向量数据库 | Chroma |
| 后端框架 | FastAPI + uvicorn |
| 演示界面 | Streamlit 1.57 |
| 评估框架 | RAGAS 0.4 |
| Token 监控 | tiktoken |

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的千问 API Key：
# LLM_API_KEY=sk-xxx
# LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

> 兼容 OpenAI / DeepSeek 等任何 OpenAI 协议 API，改 base_url 即可。

### 3. 初始化知识库

```bash
python -m src.seed_data
```

将 `test_product.txt`（智能家居产品参数 + FAQ）切分为 10 个文档块，向量化导入 Chroma。

### 4. 启动演示

```bash
# 可视化聊天界面 → http://localhost:8501
streamlit run streamlit_app.py

# 或启动 API 服务 → http://localhost:8000/docs
python -m src.main
```

### 5. 无需 API Key 也能跑

不配 API Key 时，Streamlit 自动切到**模拟模式**——基于关键词匹配 `test_product.txt` 返回结果，可体验完整的对话流程、缓存、Token 追踪、人工兜底。

---

## 核心功能

### 对话引擎

| 能力 | 说明 |
|------|------|
| 多轮对话 | LangGraph StateGraph 保持上下文 |
| 意图分类 | LLM 分类 + 关键词兜底，4 种意图 |
| 条件路由 | 按意图分发到不同处理节点 |
| 置信度检查 | 低置信度 (<0.6) 自动转人工 |
| API 容错 | LLM 异常时自动切关键词分类 |

### RAG 检索

| 能力 | 说明 |
|------|------|
| 知识库 | `test_product.txt` 10 个文档块 |
| 语义检索 | Top-3 + 相似度阈值 0.8 |
| 上下文组装 | 用户画像 + 检索文档 + 工具结果 |
| 来源引用 | 回复末尾附参考来源 |

### 工具层

| 工具 | 功能 |
|------|------|
| 订单查询 | 按用户/订单号查订单状态和详情 |
| 地址修改 | 查当前地址 + 修改为新地址 |
| 人工兜底 | 生成工单，进入人工队列 |

### 工程配套

| 能力 | 说明 |
|------|------|
| Token 监控 | 实时累计 + 阈值告警 |
| 响应缓存 | SHA256 去重 + TTL + LRU |
| RAGAS 评估 | 四维量化（精确度/忠实度/相关性/召回率） |

---

## 演示对话示例

```
用户: 帮我查一下订单 ORD-1001
客服: 已查到订单 ORD-1001：机械键盘 ×1 ¥399 已发货。
     收货地址：北京市朝阳区xxx路1号。
     📎 参考来源: 订单数据库

用户: 智能插座的MOQ是多少？
客服: 智能插座 SH-P01 的最小起订量是 100 个，批发价 $12.5/个。
     📎 参考来源: 知识库 [来源1]

用户: 我要投诉
客服: 已为您转接人工客服（工单号: TKT-xxxx），预计10分钟内联系您。
```

---

## 验证脚本

```bash
# 8 场景自动化回归测试（无 API Key 也能跑 7 个）
python demo.py

# RAGAS 四维评估报告（需要 API Key）
python eval_demo.py
```

---

## API 接口

启动 `python -m src.main` 后，访问 http://localhost:8000/docs 查看 Swagger 文档。

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/v1/chat` | 对话 |
| GET | `/api/v1/orders` | 查订单 |
| GET | `/api/v1/address` | 查地址 |
| POST | `/api/v1/address` | 改地址 |
| GET | `/api/v1/token-usage` | Token 用量 |
| GET | `/api/v1/health` | 健康检查 |

---

## 详细文档

技术架构、功能清单、上线待办 见 [PROJECT_DOCS.md](PROJECT_DOCS.md)。