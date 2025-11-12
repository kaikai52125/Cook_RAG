"""
尝尝咸淡RAG烹饪助手 - 前端界面
基于Streamlit构建
"""
import streamlit as st
import requests
import json
import time
from datetime import datetime
import pandas as pd

# 配置页面
st.set_page_config(
    page_title="尝尝咸淡RAG烹饪助手",
    page_icon="👨‍🍳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 后端API地址
API_BASE = "http://localhost:8000"

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B35;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2E86AB;
        margin-bottom: 1rem;
    }
    .answer-box {
        background-color: #f0f8ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2E86AB;
        margin: 1rem 0;
    }
    .stats-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
    }
    .strategy-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 15px;
        font-size: 0.875rem;
        font-weight: bold;
        margin: 0.25rem;
    }
    .traditional-badge {
        background-color: #e3f2fd;
        color: #1976d2;
    }
    .graph-badge {
        background-color: #e8f5e8;
        color: #388e3c;
    }
    .combined-badge {
        background-color: #fff3e0;
        color: #f57c00;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """初始化session state"""
    if 'conversation' not in st.session_state:
        st.session_state.conversation = []
    if 'last_answer' not in st.session_state:
        st.session_state.last_answer = ""
    if 'system_status' not in st.session_state:
        st.session_state.system_status = "unknown"


def call_api(endpoint, method='GET', data=None):
    """调用后端API"""
    try:
        url = f"{API_BASE}{endpoint}"
        if method == 'GET':
            response = requests.get(url)
        elif method == 'POST':
            response = requests.post(url, json=data)

        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API调用失败: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("无法连接到后端服务，请确保后端正在运行")
        return None
    except Exception as e:
        st.error(f"请求出错: {str(e)}")
        return None


def display_strategy_badge(strategy):
    """显示策略徽章"""
    if strategy == "hybrid_traditional":
        return '<span class="strategy-badge traditional-badge">🔍 传统检索</span>'
    elif strategy == "graph_rag":
        return '<span class="strategy-badge graph-badge">🕸️ 图RAG检索</span>'
    elif strategy == "combined":
        return '<span class="strategy-badge combined-badge">🔄 组合策略</span>'
    else:
        return '<span class="strategy-badge">❓ 未知策略</span>'


def main():
    """主界面"""
    # 初始化session state
    init_session_state()

    # 页面标题
    st.markdown('<h1 class="main-header">👨‍🍳 尝尝咸淡RAG烹饪助手</h1>', unsafe_allow_html=True)

    # 侧边栏
    with st.sidebar:
        st.header("系统控制")

        # 系统状态
        st.subheader("系统状态")
        status_data = call_api("/status")

        if status_data:
            status = status_data.get('status', '未知')
            st.session_state.system_status = status

            if status == "就绪":
                st.success("✅ 系统就绪")
            elif status == "初始化中":
                st.warning("🔄 系统初始化中...")
            elif "失败" in status:
                st.error(f"❌ {status}")
            else:
                st.info(f"ℹ️ {status}")

            # 显示统计信息
            if status_data.get('stats'):
                stats = status_data['stats']
                if stats.get('data_stats'):
                    data_stats = stats['data_stats']
                    st.metric("菜谱数量", data_stats.get('total_recipes', 0))
                    st.metric("食材数量", data_stats.get('total_ingredients', 0))

        # 知识库管理
        st.subheader("知识库管理")
        if st.button("🔄 重建知识库", use_container_width=True):
            with st.spinner("正在重建知识库..."):
                result = call_api("/system/rebuild", method='POST')
                if result:
                    st.success("重建任务已开始")
                    time.sleep(2)
                    st.rerun()

        # 路由统计
        st.subheader("检索策略统计")
        route_stats = call_api("/system/routes")
        if route_stats:
            total = route_stats.get('total_queries', 0)
            if total > 0:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("传统检索", route_stats.get('traditional_count', 0))
                with col2:
                    st.metric("图RAG", route_stats.get('graph_rag_count', 0))
                with col3:
                    st.metric("组合策略", route_stats.get('combined_count', 0))

        # 清空对话
        st.subheader("对话管理")
        if st.button("🗑️ 清空对话历史", use_container_width=True):
            st.session_state.conversation = []
            st.success("对话历史已清空")
            st.rerun()

    # 主内容区 - 分标签页
    tab1, tab2, tab3 = st.tabs(["💬 智能问答", "📊 系统统计", "📝 对话历史"])

    with tab1:
        display_chat_interface()

    with tab2:
        display_system_stats()

    with tab3:
        display_conversation_history()


def display_chat_interface():
    """显示聊天界面"""
    st.markdown('<h2 class="sub-header">💬 智能烹饪问答</h2>', unsafe_allow_html=True)

    # 问题输入区
    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_input(
            "输入您的烹饪问题:",
            placeholder="例如：如何做红烧肉？什么食材适合夏天？鸡肉可以和什么蔬菜搭配？",
            label_visibility="collapsed"
        )

    with col2:
        explain_routing = st.checkbox("显示路由分析", value=False)

    # 提问按钮
    if st.button("🚀 发送问题", use_container_width=True, type="primary"):
        if question.strip():
            ask_question(question, explain_routing)
        else:
            st.warning("请输入问题")

    # 显示最新回答
    if st.session_state.last_answer:
        st.markdown("### 💡 回答")
        st.markdown(f'<div class="answer-box">{st.session_state.last_answer}</div>', unsafe_allow_html=True)


def ask_question(question, explain_routing):
    """向API发送问题并处理回答"""
    with st.spinner("🤔 正在思考..."):
        data = {
            "question": question,
            "stream": False,  # 使用非流式以便显示完整信息
            "explain_routing": explain_routing
        }

        response = call_api("/ask", method='POST', data=data)

        if response:
            # 保存回答
            st.session_state.last_answer = response.get('answer', '')

            # 添加到对话历史
            conversation_item = {
                "question": question,
                "answer": response.get('answer', ''),
                "strategy": response.get('strategy'),
                "complexity": response.get('complexity'),
                "timestamp": response.get('timestamp', datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            }
            st.session_state.conversation.append(conversation_item)

            # 显示策略信息
            strategy = response.get('strategy')
            complexity = response.get('complexity')

            if strategy:
                st.markdown(f"**检索策略:** {display_strategy_badge(strategy)}", unsafe_allow_html=True)

            if complexity:
                st.markdown(f"**查询复杂度:** {complexity:.2f}")


def display_system_stats():
    """显示系统统计信息"""
    st.markdown('<h2 class="sub-header">📊 系统统计</h2>', unsafe_allow_html=True)

    # 获取知识库统计
    kb_stats = call_api("/stats/knowledge-base")

    if kb_stats:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("菜谱数量", kb_stats.get('recipes_count', 0))
        with col2:
            st.metric("食材数量", kb_stats.get('ingredients_count', 0))
        with col3:
            st.metric("文档数量", kb_stats.get('documents_count', 0))
        with col4:
            st.metric("文本块数", kb_stats.get('chunks_count', 0))

        # 向量索引统计
        st.markdown("### 向量索引")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("向量记录数", kb_stats.get('vector_records', 0))

        # 分类信息
        if kb_stats.get('categories'):
            st.markdown("### 主要分类")
            categories = kb_stats['categories']
            st.write(", ".join(categories))

    # 路由统计详情
    st.markdown("### 检索策略分布")
    route_stats = call_api("/system/routes")
    if route_stats and route_stats.get('total_queries', 0) > 0:
        total = route_stats['total_queries']
        data = {
            '策略': ['传统检索', '图RAG检索', '组合策略'],
            '次数': [
                route_stats.get('traditional_count', 0),
                route_stats.get('graph_rag_count', 0),
                route_stats.get('combined_count', 0)
            ],
            '占比': [
                f"{(route_stats.get('traditional_count', 0) / total * 100):.1f}%",
                f"{(route_stats.get('graph_rag_count', 0) / total * 100):.1f}%",
                f"{(route_stats.get('combined_count', 0) / total * 100):.1f}%"
            ]
        }
        df = pd.DataFrame(data)
        st.dataframe(df, use_container_width=True, hide_index=True)


def display_conversation_history():
    """显示对话历史"""
    st.markdown('<h2 class="sub-header">📝 对话历史</h2>', unsafe_allow_html=True)

    # 从API获取对话历史
    conversation_data = call_api("/conversation?limit=50")

    if conversation_data:
        # 也显示本地session中的对话
        all_conversations = st.session_state.conversation.copy()

        # 合并API返回的数据（避免重复）
        for item in conversation_data:
            if item not in all_conversations:
                all_conversations.append(item)

        if not all_conversations:
            st.info("暂无对话历史")
            return

        # 按时间倒序排列
        all_conversations.sort(key=lambda x: x.get('timestamp', ''), reverse=True)

        for i, conv in enumerate(all_conversations):
            with st.expander(f"💬 {conv.get('question', '')[:50]}...", expanded=i == 0):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"**问题:** {conv.get('question', '')}")
                    st.markdown(f"**回答:** {conv.get('answer', '')}")
                with col2:
                    if conv.get('strategy'):
                        st.markdown(display_strategy_badge(conv.get('strategy')), unsafe_allow_html=True)
                    if conv.get('complexity'):
                        st.markdown(f"复杂度: `{conv.get('complexity', 0):.2f}`")
                    if conv.get('timestamp'):
                        st.caption(f"时间: {conv.get('timestamp')}")

                st.divider()
    else:
        # 如果API不可用，显示本地session中的对话
        if st.session_state.conversation:
            for i, conv in enumerate(reversed(st.session_state.conversation)):
                with st.expander(f"💬 {conv.get('question', '')[:50]}...", expanded=i == 0):
                    st.markdown(f"**问题:** {conv.get('question', '')}")
                    st.markdown(f"**回答:** {conv.get('answer', '')}")
                    if conv.get('strategy'):
                        st.markdown(f"**策略:** {display_strategy_badge(conv.get('strategy'))}", unsafe_allow_html=True)
                    if conv.get('timestamp'):
                        st.caption(f"时间: {conv.get('timestamp')}")
        else:
            st.info("暂无对话历史")


if __name__ == "__main__":
    main()