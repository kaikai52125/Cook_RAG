"""
基于FastAPI的图RAG烹饪助手后端
"""
import os
import json
import time
import asyncio
from typing import Dict, List, Optional, Any
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import logging

# 导入现有的图RAG系统
from main import AdvancedGraphRAGSystem
from config import DEFAULT_CONFIG

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="尝尝咸淡RAG烹饪助手",
    description="基于图RAG的智能烹饪问答系统",
    version="1.0.0"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境中应限制来源
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量
rag_system = None
system_status = "未初始化"
conversation_history = []


# 数据模型
class QuestionRequest(BaseModel):
    question: str
    stream: bool = True
    explain_routing: bool = False


class SystemStatusResponse(BaseModel):
    status: str
    message: str
    stats: Optional[Dict[str, Any]] = None


class ConversationItem(BaseModel):
    question: str
    answer: str
    timestamp: str
    strategy: Optional[str] = None
    complexity: Optional[float] = None


class KnowledgeBaseStats(BaseModel):
    recipes_count: int
    ingredients_count: int
    documents_count: int
    chunks_count: int
    vector_records: int
    categories: List[str]


# 系统初始化
@app.on_event("startup")
async def startup_event():
    """启动时初始化系统"""
    global rag_system, system_status
    try:
        logger.info("正在初始化图RAG系统...")
        system_status = "初始化中"

        # 在后台初始化系统
        asyncio.create_task(initialize_system_background())

    except Exception as e:
        logger.error(f"系统启动失败: {e}")
        system_status = f"初始化失败: {str(e)}"


async def initialize_system_background():
    """后台初始化系统"""
    global rag_system, system_status
    try:
        # 创建系统实例
        rag_system = AdvancedGraphRAGSystem()

        # 初始化系统
        rag_system.initialize_system()

        # 构建知识库
        rag_system.build_knowledge_base()

        system_status = "就绪"
        logger.info("✅ 图RAG系统初始化完成")

    except Exception as e:
        system_status = f"初始化失败: {str(e)}"
        logger.error(f"后台初始化失败: {e}")


# API端点
@app.get("/")
async def root():
    """根端点"""
    return {
        "message": "欢迎使用尝尝咸淡RAG烹饪助手",
        "status": "运行中",
        "version": "1.0.0"
    }


@app.get("/status", response_model=SystemStatusResponse)
async def get_status():
    """获取系统状态"""
    global rag_system, system_status

    stats = None
    if rag_system and rag_system.system_ready:
        try:
            # 获取系统统计信息
            data_stats = rag_system.data_module.get_statistics()
            route_stats = rag_system.query_router.get_route_statistics()

            stats = {
                "data_stats": data_stats,
                "route_stats": route_stats,
                "system_ready": rag_system.system_ready
            }
        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")

    return SystemStatusResponse(
        status=system_status,
        message="系统运行状态",
        stats=stats
    )


@app.post("/ask")
async def ask_question(request: QuestionRequest):
    """问答接口"""
    global rag_system, conversation_history

    if not rag_system or not rag_system.system_ready:
        raise HTTPException(status_code=503, detail="系统未就绪，请稍后重试")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        # 如果是流式输出
        if request.stream:
            return StreamingResponse(
                stream_answer(request.question, request.explain_routing),
                media_type="text/plain"
            )
        else:
            # 非流式输出
            answer, analysis = rag_system.ask_question_with_routing(
                request.question,
                stream=False,
                explain_routing=request.explain_routing
            )

            # 保存到对话历史
            conversation_item = ConversationItem(
                question=request.question,
                answer=answer,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                strategy=analysis.recommended_strategy.value if analysis else None,
                complexity=analysis.query_complexity if analysis else None
            )
            conversation_history.append(conversation_item)

            return {
                "question": request.question,
                "answer": answer,
                "strategy": analysis.recommended_strategy.value if analysis else None,
                "complexity": analysis.query_complexity if analysis else None,
                "relationship_intensity": analysis.relationship_intensity if analysis else None,
                "timestamp": conversation_item.timestamp
            }

    except Exception as e:
        logger.error(f"问答处理失败: {e}")
        raise HTTPException(status_code=500, detail=f"处理问题时出错: {str(e)}")


async def stream_answer(question: str, explain_routing: bool):
    """流式输出回答"""
    global rag_system, conversation_history

    try:
        full_answer = ""

        # 如果有路由解释，先输出
        if explain_routing and rag_system.query_router:
            explanation = rag_system.query_router.explain_routing_decision(question)
            yield f"🔍 路由分析: {explanation}\n\n"

        # 获取流式回答
        result, analysis = rag_system.ask_question_with_routing(
            question,
            stream=True,
            explain_routing=explain_routing
        )

        # 注意：这里需要适配实际的流式输出
        # 假设result是一个生成器
        if hasattr(result, '__iter__') and not isinstance(result, str):
            for chunk in result:
                full_answer += chunk
                yield chunk
        else:
            full_answer = result
            yield result

        # 保存到对话历史
        conversation_item = ConversationItem(
            question=question,
            answer=full_answer,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            strategy=analysis.recommended_strategy.value if analysis else None,
            complexity=analysis.query_complexity if analysis else None
        )
        conversation_history.append(conversation_item)

    except Exception as e:
        error_msg = f"❌ 处理问题时出错: {str(e)}"
        logger.error(error_msg)
        yield error_msg


@app.get("/conversation", response_model=List[ConversationItem])
async def get_conversation_history(limit: int = 20):
    """获取对话历史"""
    global conversation_history
    return conversation_history[-limit:] if conversation_history else []


@app.get("/stats/knowledge-base", response_model=KnowledgeBaseStats)
async def get_knowledge_base_stats():
    """获取知识库统计"""
    global rag_system

    if not rag_system or not rag_system.system_ready:
        raise HTTPException(status_code=503, detail="系统未就绪")

    try:
        # 获取数据统计
        data_stats = rag_system.data_module.get_statistics()
        milvus_stats = rag_system.index_module.get_collection_stats()

        return KnowledgeBaseStats(
            recipes_count=data_stats.get('total_recipes', 0),
            ingredients_count=data_stats.get('total_ingredients', 0),
            documents_count=data_stats.get('total_documents', 0),
            chunks_count=data_stats.get('total_chunks', 0),
            vector_records=milvus_stats.get('row_count', 0),
            categories=list(data_stats.get('categories', {}).keys())[:10]
        )

    except Exception as e:
        logger.error(f"获取知识库统计失败: {e}")
        raise HTTPException(status_code=500, detail="获取统计信息失败")


@app.post("/system/rebuild")
async def rebuild_knowledge_base():
    """重建知识库"""
    global rag_system, system_status

    if not rag_system:
        raise HTTPException(status_code=503, detail="系统未初始化")

    try:
        system_status = "重建中"

        # 在后台重建
        asyncio.create_task(rebuild_knowledge_base_background())

        return {"message": "知识库重建已开始，请稍后检查状态"}

    except Exception as e:
        system_status = "重建失败"
        logger.error(f"重建知识库失败: {e}")
        raise HTTPException(status_code=500, detail=f"重建失败: {str(e)}")


async def rebuild_knowledge_base_background():
    """后台重建知识库"""
    global rag_system, system_status
    try:
        rag_system._rebuild_knowledge_base()
        system_status = "就绪"
    except Exception as e:
        system_status = f"重建失败: {str(e)}"
        logger.error(f"后台重建失败: {e}")


@app.get("/system/routes")
async def get_route_statistics():
    """获取路由统计"""
    global rag_system

    if not rag_system or not rag_system.system_ready:
        raise HTTPException(status_code=503, detail="系统未就绪")

    try:
        route_stats = rag_system.query_router.get_route_statistics()
        return route_stats
    except Exception as e:
        logger.error(f"获取路由统计失败: {e}")
        raise HTTPException(status_code=500, detail="获取路由统计失败")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)