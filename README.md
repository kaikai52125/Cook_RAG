## Cook_RAG

![c495c7410000f28c85f94dace4b97287](asset/1.png)

### 1. 朴素RAG_version 1.0

基于Langchain开发

+ 数据模块

  + 加载md文件(来自[HowToCook](https://github.com/Anduin2017/HowToCook?tab=readme-ov-file))
  + 元数据增强：提取菜品分类 难度等级等
  + 按标题分块 (MarkdownHeaderTextSplitter)
  + 建立父子关系

+ 索引构建与检索优化

  + 使用混合检索 (向量检索+BM25关键词检索)
  + 嵌入模型使用bge-small-zh-v1.5
  + 使用FAISS作为向量库 **版本更新** 替换为Redis Stack
  + ReRank：使用RRF对检索的文档进行排序
  + 元数据过滤

+ 生成集成

  + 智能查询路由 LLM+prompt

    ​	分为列表查询 详细查询 一般查询

  + 查询重写优化

    ​	详细查询和一般查询先经过重写的LLM判断

  + 多模式生成

    ​	根据路由的方式进行最后的生成

存在的问题：

+ 不支持复杂的关系查询
+ 跨文档关联困难
+ 推理能力有限

### 2. Graph RAG_version 2.0

#### 2.1 技术准备

+ Neo4j
+ milvus
+ Docker
+ Streamlit
+ FastAPI

#### 2.2 实现流程

+ 准备图数据

  ​	使用LLM进行分析获取

+ 构建知识库

  + 加载图数据 (菜谱节点 食材节点 步骤节点)

  + 构建文档 (比初始文档具备更多的信息)

  + 分块 与v1类似

  + 构建Milvus索引(构建的文档chunks) 

  + 构建图结构索引

    + 对三大节点的实体键值对创建 索引映射entity name-> entity IDs

    + 对关系键值对进行创建 索引映射 relation name-> relation IDs 多对一 增强后的关系

      例如：

      if 初始key为 REQUIRES ---> extend(["食材搭配"，。。。])

      if 需要LLM增强 ---> LLM生成3-5个相关的主题关键词，用于索引和检索

+ 生成

  + 决策路由 LLM分析--->JSON

    + 传统混合检索(向量检索+双层检索)

      双层检索替换掉原先的BM25 充分利用图信息

      实体级别 + 主题级别

      ​	先有LLM负责从Q提取

      ​	从之前构建的索引中获取对应的结果 并将距离相近的也用于增强内容

    + 图检索

      先通过LLM进行决策 LLM--->图检索方式(多跳 子图 实体关系)--->graph_query

      + 多跳推理

        源实体---->[1..n]---->目标实体

        计算相关性

        计算综合评分 短路径+高度节点+相关性

        ![379ac0747a43ca96c2fd3e525f31003e](./asset/2.png)

      + 子图

        + 根据源实体获取指定深度的邻居

          计算指标 邻居数 相关性

        + 图结构推理---待完善

          识别推理模式

          构建推理链

          验证可信度

      + 实体间关系  多跳简化版

        查询特定实体间的直接关系

        构建路径信息

    + 两者组合

      不同来源的文档通过Round-Robin组合

  + 流式输出 根据query的形式做对应的回答

案例路由测试：

图RAG策略 多跳简化版本entity_relation 直接查询两个实体的联系

```python
❓ 用户问题: 黄瓜和鸡蛋能一起做吗
执行智能查询路由...
2025-11-12 12:09:50,779 - rag_modules.intelligent_query_router - INFO - 开始智能路由: 黄瓜和鸡蛋能一起做吗
2025-11-12 12:09:50,779 - rag_modules.intelligent_query_router - INFO - 分析查询特征: 黄瓜和鸡蛋能一起做吗
2025-11-12 12:10:00,602 - httpx - INFO - HTTP Request: POST https://api.moonshot.cn/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-12 12:10:00,606 - rag_modules.intelligent_query_router - INFO - 查询分析完成: graph_rag (置信度: 0.82)
2025-11-12 12:10:00,606 - rag_modules.intelligent_query_router - INFO - 🕸️ 使用图RAG检索
2025-11-12 12:10:00,606 - rag_modules.graph_rag_retrieval - INFO - 开始图RAG检索: 黄瓜和鸡蛋能一起做吗
2025-11-12 12:10:07,285 - httpx - INFO - HTTP Request: POST https://api.moonshot.cn/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-12 12:10:07,286 - rag_modules.graph_rag_retrieval - INFO - 查询类型: entity_relation
2025-11-12 12:10:07,286 - rag_modules.graph_rag_retrieval - INFO - 执行多跳遍历: ['黄瓜', '鸡蛋'] -> ['菜品']
2025-11-12 12:10:07,286 - rag_modules.graph_rag_retrieval - INFO - 查找实体关系: ['黄瓜', '鸡蛋']
GraphQuery(query_type=<QueryType.ENTITY_RELATION: 'entity_relation'>, source_entities=['黄瓜', '鸡蛋'], target_entities=['菜品'], relation_types=['CAN_BE_COMBINED_IN', 'INGREDIENT_OF'], max_depth=2, max_nodes=50, constraints=None)
2025-11-12 12:10:07,381 - rag_modules.graph_rag_retrieval - INFO - 多跳遍历完成，找到 50 条路径
2025-11-12 12:10:07,382 - rag_modules.graph_rag_retrieval - INFO - 图RAG检索完成，返回 5 个结果
2025-11-12 12:10:07,382 - rag_modules.intelligent_query_router - INFO - 路由完成，返回 5 个结果
```

组合策略 

```python
❓ 用户问题: 鸡肉和什么蔬菜搭配合适
执行智能查询路由...
2025-11-12 12:03:56,653 - httpx - INFO - HTTP Request: POST https://api.moonshot.cn/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-12 12:03:56,656 - rag_modules.intelligent_query_router - INFO - 查询分析完成: combined (置信度: 0.90)
2025-11-12 12:03:56,656 - rag_modules.intelligent_query_router - INFO - 🔄 使用组合检索策略
2025-11-12 12:03:56,656 - rag_modules.hybrid_retrieval - INFO - 开始混合检索: 鸡肉和什么蔬菜搭配合适
2025-11-12 12:03:56,656 - rag_modules.hybrid_retrieval - INFO - 开始双层检索: 鸡肉和什么蔬菜搭配合适
2025-11-12 12:04:01,372 - httpx - INFO - HTTP Request: POST https://api.moonshot.cn/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-12 12:04:01,377 - rag_modules.hybrid_retrieval - INFO - 关键词提取完成 - 实体级: ['鸡肉', '西兰花', '胡萝卜', '彩椒', '洋葱', '蘑菇', '芹菜', '芦笋', '青豆', '玉米'], 主题级: ['家常搭配', '营养均衡', '高蛋白', '低脂', '快手菜', '清炒', '炖煮']
2025-11-12 12:04:01,396 - rag_modules.hybrid_retrieval - INFO - 实体级检索完成，返回 8 个结果
2025-11-12 12:04:01,400 - rag_modules.hybrid_retrieval - INFO - 主题级检索完成，返回 2 个结果
2025-11-12 12:04:01,400 - rag_modules.hybrid_retrieval - INFO - 双层检索完成，返回 2 个文档
2025-11-12 12:04:01,746 - rag_modules.hybrid_retrieval - INFO - Round-robin合并：从总共4个结果合并为2个文档
2025-11-12 12:04:01,746 - rag_modules.hybrid_retrieval - INFO - 混合检索完成，返回 2 个文档
2025-11-12 12:04:01,746 - rag_modules.graph_rag_retrieval - INFO - 开始图RAG检索: 鸡肉和什么蔬菜搭配合适
2025-11-12 12:04:07,747 - httpx - INFO - HTTP Request: POST https://api.moonshot.cn/v1/chat/completions "HTTP/1.1 200 OK"
2025-11-12 12:04:07,747 - rag_modules.graph_rag_retrieval - INFO - 查询类型: multi_hop
2025-11-12 12:04:07,747 - rag_modules.graph_rag_retrieval - INFO - 执行多跳遍历: ['鸡肉'] -> ['蔬菜']
🔄 使用策略: combined
📊 复杂度: 0.45, 关系密集度: 0.65
📋 找到 5 个相关文档: 无骨肉（猪肉、牛肉、鸡肉、鱼丸、火腿肠）(graph_path, 97.567), 鸡肉(dual_level, 0.900), 鸡肉(graph_path, 97.567)
    等 5 个结果...
🎯 智能生成回答...
2025-11-12 12:04:07,899 - rag_modules.graph_rag_retrieval - INFO - 多跳遍历完成，找到 20 条路径
2025-11-12 12:04:07,899 - rag_modules.graph_rag_retrieval - INFO - 图RAG检索完成，返回 3 个结果
2025-11-12 12:04:07,899 - rag_modules.intelligent_query_router - INFO - 路由完成，返回 5 个结果
```

