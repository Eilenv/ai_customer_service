from fastapi import FastAPI

from src.api.routes import router

app = FastAPI(
    title="AI智能客服系统",
    description="基于 LangGraph + RAG 的智能客服助手，支持订单查询、地址修改、知识库检索、人工兜底",
    version="0.1.0",
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
