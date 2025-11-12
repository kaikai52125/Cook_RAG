"""
真正的图RAG检索模块
基于图结构的知识推理和检索，而非简单的关键词匹配
"""

import json
import logging
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Any, Optional, Set
from dataclasses import dataclass
from enum import Enum

from langchain_core.documents import Document
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)

class QueryType(Enum):
    """查询类型枚举"""
    ENTITY_RELATION = "entity_relation"  # 实体关系查询：A和B有什么关系？
    MULTI_HOP = "multi_hop"  # 多跳查询：A通过什么连接到C？
    SUBGRAPH = "subgraph"  # 子图查询：A相关的所有信息
    PATH_FINDING = "path_finding"  # 路径查找：从A到B的最佳路径
    CLUSTERING = "clustering"  # 聚类查询：和A相似的都有什么？

@dataclass
class GraphQuery:
    """图查询结构"""
    query_type: QueryType
    source_entities: List[str]
    target_entities: List[str] = None
    relation_types: List[str] = None
    max_depth: int = 1
    max_nodes: int = 50
    constraints: Dict[str, Any] = None

@dataclass
class GraphPath:
    """图路径结构"""
    nodes: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    path_length: int
    relevance_score: float
    path_type: str

@dataclass
class KnowledgeSubgraph:
    """知识子图结构"""
    central_nodes: List[Dict[str, Any]]
    connected_nodes: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    graph_metrics: Dict[str, float]
    reasoning_chains: List[List[str]]

class GraphRAGRetrieval:
    """
    真正的图RAG检索系统
    核心特点：
    1. 查询意图理解：识别图查询模式
    2. 多跳图遍历：深度关系探索
    3. 子图提取：相关知识网络
    4. 图结构推理：基于拓扑的推理
    5. 动态查询规划：自适应遍历策略
    """
    
    def __init__(self, config, llm_client):
        self.config = config
        self.llm_client = llm_client
        self.driver = None
        
        # 图结构缓存
        self.entity_cache = {}
        self.relation_cache = {}
        self.subgraph_cache = {}
        
    def initialize(self):
        """初始化图RAG检索系统"""
        logger.info("初始化图RAG检索系统...")
        
        # 连接Neo4j
        try:
            self.driver = GraphDatabase.driver(
                self.config.neo4j_uri, 
                auth=(self.config.neo4j_user, self.config.neo4j_password)
            )
            # 测试连接
            with self.driver.session() as session:
                session.run("RETURN 1")
            logger.info("Neo4j连接成功")
        except Exception as e:
            logger.error(f"Neo4j连接失败: {e}")
            return
        
        # 预热：构建实体和关系索引
        self._build_graph_index()
        
    def _build_graph_index(self):
        """构建图索引以加速查询"""
        logger.info("构建图结构索引...")
        
        try:
            with self.driver.session() as session:
                # 构建实体索引 - 修复Neo4j语法兼容性问题
                entity_query = """
                MATCH (n)
                WHERE n.nodeId IS NOT NULL
                WITH n, COUNT { (n)--() } as degree
                RETURN labels(n) as node_labels, n.nodeId as node_id, 
                       n.name as name, n.category as category, degree
                ORDER BY degree DESC
                LIMIT 1000
                """
                
                result = session.run(entity_query)
                for record in result:
                    node_id = record["node_id"]
                    self.entity_cache[node_id] = {
                        "labels": record["node_labels"],
                        "name": record["name"],
                        "category": record["category"],
                        "degree": record["degree"]
                    }
                
                # 构建关系类型索引
                relation_query = """
                MATCH ()-[r]->()
                RETURN type(r) as rel_type, count(r) as frequency
                ORDER BY frequency DESC
                """
                
                result = session.run(relation_query)
                for record in result:
                    rel_type = record["rel_type"]
                    self.relation_cache[rel_type] = record["frequency"]
                    
                logger.info(f"索引构建完成: {len(self.entity_cache)}个实体, {len(self.relation_cache)}个关系类型")
                
        except Exception as e:
            logger.error(f"构建图索引失败: {e}")
    
    def understand_graph_query(self, query: str) -> GraphQuery:
        """
        理解查询的图结构意图
        这是图RAG的核心：从自然语言到图查询的转换
        """
        prompt = f"""
        作为图数据库专家，分析以下查询的图结构意图：
        
        查询：{query}
        
        请识别：
        1. 查询类型：
           - entity_relation: 询问实体间的直接关系（如：鸡肉和胡萝卜能一起做菜吗？）
           - multi_hop: 需要多跳推理（如：鸡肉配什么蔬菜？需要：鸡肉→菜品→食材→蔬菜）
           - subgraph: 需要完整子图（如：荤菜有什么？需要荤菜相关的完整知识网络）
           - path_finding: 路径查找（如：从食材到成品菜的制作路径）
           
        
        2. 核心实体：查询中的关键实体名称
        3. 目标实体：期望找到的实体类型
        4. 关系类型：涉及的关系类型
        5. 遍历深度：需要的图遍历深度（1-3跳）
        
        示例：
        查询："鸡肉配什么蔬菜好？"
        分析：这是multi_hop查询，需要通过"鸡肉→使用鸡肉的菜品→这些菜品使用的蔬菜"的路径推理
        
        返回JSON格式：
        {{
            "query_type": "multi_hop",
            "source_entities": ["鸡肉"],
            "target_entities": ["蔬菜"],
            "relation_types": ["REQUIRES", "BELONGS_TO_CATEGORY"],
            "max_depth": 3,
            "reasoning": "需要多跳推理：鸡肉→菜品→食材→蔬菜",
            "max_nodes": 10
        }}
        """
        
        try:
            response = self.llm_client.chat.completions.create(
                model=self.config.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1000
            )
            
            result = json.loads(response.choices[0].message.content.strip())
            
            return GraphQuery(
                query_type=QueryType(result.get("query_type", "subgraph")),
                source_entities=result.get("source_entities", []),
                target_entities=result.get("target_entities", []),
                relation_types=result.get("relation_types", []),
                max_depth=result.get("max_depth", 2),
                max_nodes=50
            )
            
        except Exception as e:
            logger.error(f"查询意图理解失败: {e}")
            # 降级方案：默认子图查询
            return GraphQuery(
                query_type=QueryType.SUBGRAPH,
                source_entities=[query],
                max_depth=2
            )
    
    def multi_hop_traversal(self, graph_query: GraphQuery) -> List[GraphPath]:
        """
        多跳图遍历：这是图RAG的核心优势
        通过图结构发现隐含的知识关联
        """
        logger.info(f"执行多跳遍历: {graph_query.source_entities} -> {graph_query.target_entities}")
        
        paths = []
        
        if not self.driver:
            logger.error("Neo4j连接未建立")
            return paths
            
        try:
            with self.driver.session() as session:
                # 构建多跳遍历查询
                source_entities = graph_query.source_entities
                target_entities = graph_query.target_entities or []
                max_depth = graph_query.max_depth

                # 根据查询类型选择不同的遍历策略
                if graph_query.query_type == QueryType.MULTI_HOP:
                    # 构建多跳查询 - 保持返回字段不变
                    cypher_query = f"""
                    // 多跳推理查询
                    UNWIND $source_entities as source_name
                    MATCH (source)
                    WHERE source.name CONTAINS source_name OR source.nodeId = source_name

                    // 执行多跳遍历
                    MATCH path = (source)-[*1..{max_depth}]-(target)
                    WHERE NOT source = target
                    {"AND ANY(target_name IN $target_entities WHERE target.name CONTAINS target_name OR target.nodeId = target_name)" if target_entities else ""}

                    // 计算路径相关性
                    WITH path, source, target,
                         length(path) as path_len,
                         relationships(path) as rels,
                         nodes(path) as path_nodes

                    // 路径评分：短路径 + 高度数节点 + 关系类型匹配
                    WITH path, source, target, path_len, rels, path_nodes,
                         (1.0 / path_len) + 
                         (REDUCE(s = 0.0, n IN path_nodes | s + SIZE([(n)--() | 1])) / 10.0 / size(path_nodes)) +
                         (CASE WHEN ANY(r IN rels WHERE type(r) IN $relation_types) THEN 0.3 ELSE 0.0 END) as relevance

                    ORDER BY relevance DESC
                    LIMIT 20

                    RETURN path, source, target, path_len, rels, path_nodes, relevance
                    """

                    # 准备查询参数
                    params = {
                        "source_entities": source_entities,
                        "relation_types": graph_query.relation_types or []
                    }

                    # 添加目标相关参数
                    if target_entities:
                        params["target_labels"] = target_entities
                        params["target_entities"] = target_entities

                    result = session.run(cypher_query, params)

                    for record in result:
                        path_data = self._parse_neo4j_path(record)
                        if path_data:
                            paths.append(path_data)
                
                elif graph_query.query_type == QueryType.ENTITY_RELATION:
                    # 实体间关系查询
                    paths.extend(self._find_entity_relations(graph_query, session))
                
                elif graph_query.query_type == QueryType.PATH_FINDING:
                    # 最短路径查找
                    paths.extend(self._find_shortest_paths(graph_query, session))
                    
        except Exception as e:
            logger.error(f"多跳遍历失败: {e}")

        logger.info(f"多跳遍历完成，找到 {len(paths)} 条路径")
        return paths
    
    def extract_knowledge_subgraph(self, graph_query: GraphQuery) -> KnowledgeSubgraph:
        """
        提取知识子图：获取实体相关的完整知识网络
        这体现了图RAG的整体性思维
        """
        logger.info(f"提取知识子图: {graph_query.source_entities}")
        #print(graph_query)
        if not self.driver:
            logger.error("Neo4j连接未建立")
            return self._fallback_subgraph_extraction(graph_query)
        
        try:
            with self.driver.session() as session:
                # 简化的子图提取（不依赖APOC）
                cypher_query = f"""
                        // 找到源实体
                        UNWIND $source_entities as entity_name
                        MATCH (source)
                        WHERE source.name CONTAINS entity_name 
                           OR source.nodeId = entity_name

                        // 获取指定深度的邻居
                        MATCH (source)-[r*1..{graph_query.max_depth}]-(neighbor)
                        WITH source, collect(DISTINCT neighbor) as neighbors, 
                             collect(DISTINCT r) as relationships

                        // 计算图指标
                        WITH source, neighbors, relationships,
                             size(neighbors) as node_count,
                             size(relationships) as rel_count

                        RETURN 
                            source,
                            neighbors[0..$max_nodes] as nodes,
                            relationships[0..$max_nodes] as rels,
                            {{
                                node_count: node_count,
                                relationship_count: rel_count,
                                density: CASE WHEN node_count > 1 THEN toFloat(rel_count) / (node_count * (node_count - 1) / 2) ELSE 0.0 END
                            }} as metrics
                        """

                result = session.run(cypher_query, {
                    "source_entities": graph_query.source_entities,
                    "max_nodes": graph_query.max_nodes
                })

                records = list(result)  # 获取所有记录

                if records:
                    # 如果有多个记录，选择第一个或者合并它们
                    # 这里选择第一个记录作为示例
                    record = records[0]
                    logger.info(f"找到 {len(records)} 条记录，使用第一条")

                    # 调试：打印记录内容
                    logger.info(f"记录内容: {record}")

                    return self._build_knowledge_subgraph(record)
                    
        except Exception as e:
            logger.error(f"子图提取失败: {e}")
            
        # 降级方案：简单邻居查询
        logger.info("使用降级方案 简单邻居查询")
        return self._fallback_subgraph_extraction(graph_query)
    
    def graph_structure_reasoning(self, subgraph: KnowledgeSubgraph, query: str) -> List[str]:
        """
        基于图结构的推理：这是图RAG的智能之处
        不仅检索信息，还能进行逻辑推理
        """
        reasoning_chains = []
        
        try:
            # 1. 识别推理模式
            reasoning_patterns = self._identify_reasoning_patterns(subgraph)
            logger.info(f"识别推理模式：{reasoning_patterns}")
            # 2. 构建推理链
            for pattern in reasoning_patterns:
                chain = self._build_reasoning_chain(pattern, subgraph)
                if chain:
                    reasoning_chains.append(chain)
            logger.info(f"识别推理链：{reasoning_chains}")
            # 3. 验证推理链的可信度
            validated_chains = self._validate_reasoning_chains(reasoning_chains, query)
            
            logger.info(f"图结构推理完成，生成 {len(validated_chains)} 条推理链")
            return validated_chains
            
        except Exception as e:
            logger.error(f"图结构推理失败: {e}")
            return []
    
    def adaptive_query_planning(self, query: str) -> List[GraphQuery]:
        """
        自适应查询规划：根据查询复杂度动态调整策略
        """
        # 分析查询复杂度
        complexity_score = self._analyze_query_complexity(query)
        
        query_plans = []
        
        if complexity_score < 0.3:
            # 简单查询：直接邻居查询
            plan = GraphQuery(
                query_type=QueryType.ENTITY_RELATION,
                source_entities=[query],
                max_depth=1,
                max_nodes=20
            )
            query_plans.append(plan)
            
        elif complexity_score < 0.7:
            # 中等复杂度：多跳查询
            plan = GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[query],
                max_depth=2,
                max_nodes=50
            )
            query_plans.append(plan)
            
        else:
            # 复杂查询：子图提取 + 推理
            plan1 = GraphQuery(
                query_type=QueryType.SUBGRAPH,
                source_entities=[query],
                max_depth=3,
                max_nodes=100
            )
            plan2 = GraphQuery(
                query_type=QueryType.MULTI_HOP,
                source_entities=[query],
                max_depth=3,
                max_nodes=50
            )
            query_plans.extend([plan1, plan2])
            
        return query_plans
    
    def graph_rag_search(self, query: str, top_k: int = 5) -> List[Document]:
        """
        图RAG主搜索接口：整合所有图RAG能力
        """
        logger.info(f"开始图RAG检索: {query}")
        
        if not self.driver:
            logger.warning("Neo4j连接未建立，返回空结果")
            return []
        
        # 1. 查询意图理解
        graph_query = self.understand_graph_query(query)
        logger.info(f"查询类型: {graph_query.query_type.value}")
        
        results = []
        
        try:
            # 2. 根据查询类型执行不同策略
            if graph_query.query_type in [QueryType.MULTI_HOP, QueryType.PATH_FINDING]:
                # 多跳遍历
                paths = self.multi_hop_traversal(graph_query)
                results.extend(self._paths_to_documents(paths, query))
                
            elif graph_query.query_type == QueryType.SUBGRAPH:
                # 子图提取
                subgraph = self.extract_knowledge_subgraph(graph_query)
                
                # 图结构推理
                reasoning_chains = self.graph_structure_reasoning(subgraph, query)
                
                results.extend(self._subgraph_to_documents(subgraph, reasoning_chains, query))
                
            elif graph_query.query_type == QueryType.ENTITY_RELATION:
                # 实体关系查询
                paths = self.multi_hop_traversal(graph_query)
                #logger.info(paths[0])
                results.extend(self._paths_to_documents(paths, query))
            
            # 3. 图结构相关性排序
            results = self._rank_by_graph_relevance(results, query)
            
            logger.info(f"图RAG检索完成，返回 {len(results[:top_k])} 个结果")
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"图RAG检索失败: {e}")
            return []
    
    # ========== 辅助方法 ==========
    
    def _parse_neo4j_path(self, record) -> Optional[GraphPath]:
        """解析Neo4j路径记录"""
        try:
            path_nodes = []
            for node in record["path_nodes"]:
                path_nodes.append({
                    "id": node.get("nodeId", ""),
                    "name": node.get("name", ""),
                    "labels": list(node.labels),
                    "properties": dict(node)
                })
            
            relationships = []
            for rel in record["rels"]:
                relationships.append({
                    "type": type(rel).__name__,
                    "properties": dict(rel)
                })
            
            return GraphPath(
                nodes=path_nodes,
                relationships=relationships,
                path_length=record["path_len"],
                relevance_score=record["relevance"],
                path_type="multi_hop"
            )
            
        except Exception as e:
            logger.error(f"路径解析失败: {e}")
            return None

    def _build_knowledge_subgraph(self, record) -> KnowledgeSubgraph:
        """构建知识子图对象"""
        try:
            # 调试：打印记录结构
            logger.info(f"记录键: {record.keys()}")

            # 安全地提取源节点
            source_node = record["source"]
            central_nodes = [self._node_to_dict(source_node)]

            # 安全地提取连接节点
            connected_nodes = []
            if record["nodes"]:
                for node in record["nodes"]:
                    connected_nodes.append(self._node_to_dict(node))

            # 安全地提取关系
            relationships = []
            if record["rels"]:
                for rel in record["rels"]:
                    # 处理路径关系列表的情况
                    if hasattr(rel, '__iter__') and not isinstance(rel, (str, dict)):
                        # 如果是关系列表，遍历每个关系
                        for single_rel in rel:
                            relationships.append(self._relationship_to_dict(single_rel))
                    else:
                        # 单个关系
                        relationships.append(self._relationship_to_dict(rel))

            # 安全地提取指标
            metrics = {}
            if record["metrics"]:
                metrics = dict(record["metrics"])

            return KnowledgeSubgraph(
                central_nodes=central_nodes,
                connected_nodes=connected_nodes,
                relationships=relationships,
                graph_metrics=metrics,
                reasoning_chains=[]
            )
        except Exception as e:
            logger.error(f"构建知识子图失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return KnowledgeSubgraph(
                central_nodes=[],
                connected_nodes=[],
                relationships=[],
                graph_metrics={},
                reasoning_chains=[]
            )

    def _node_to_dict(self, node):
        """将 Neo4j 节点转换为字典"""
        if hasattr(node, 'items'):
            # 如果节点已经有 items 方法（已经是类似字典的对象）
            return dict(node.items())
        else:
            # 否则提取节点的属性
            node_dict = {}
            if hasattr(node, 'id'):
                node_dict['id'] = node.id
            if hasattr(node, 'labels'):
                node_dict['labels'] = list(node.labels)
            if hasattr(node, '_properties'):
                node_dict.update(node._properties)
            return node_dict

    def _relationship_to_dict(self, rel):
        """将 Neo4j 关系转换为字典"""
        if hasattr(rel, 'items'):
            # 如果关系已经有 items 方法（已经是类似字典的对象）
            return dict(rel.items())
        else:
            # 否则提取关系的属性
            rel_dict = {}
            if hasattr(rel, 'id'):
                rel_dict['id'] = rel.id
            if hasattr(rel, 'type'):
                rel_dict['type'] = rel.type
            if hasattr(rel, '_properties'):
                rel_dict.update(rel._properties)
            return rel_dict
    
    def _paths_to_documents(self, paths: List[GraphPath], query: str) -> List[Document]:
        """将图路径转换为Document对象"""
        documents = []
        
        for i, path in enumerate(paths):
            # 构建路径描述
            path_desc = self._build_path_description(path)
            
            doc = Document(
                page_content=path_desc,
                metadata={
                    "search_type": "graph_path",
                    "path_length": path.path_length,
                    "relevance_score": path.relevance_score,
                    "path_type": path.path_type,
                    "node_count": len(path.nodes),
                    "relationship_count": len(path.relationships),
                    "recipe_name": path.nodes[0].get("name", "图结构结果") if path.nodes else "图结构结果"
                }
            )
            documents.append(doc)
            
        return documents
    
    def _subgraph_to_documents(self, subgraph: KnowledgeSubgraph, 
                              reasoning_chains: List[str], query: str) -> List[Document]:
        """将知识子图转换为Document对象"""
        documents = []
        
        # 子图整体描述
        subgraph_desc = self._build_subgraph_description(subgraph)
        
        doc = Document(
            page_content=subgraph_desc,
            metadata={
                "search_type": "knowledge_subgraph",
                "node_count": len(subgraph.connected_nodes),
                "relationship_count": len(subgraph.relationships),
                "graph_density": subgraph.graph_metrics.get("density", 0.0),
                "reasoning_chains": reasoning_chains,
                "recipe_name": subgraph.central_nodes[0].get("name", "知识子图") if subgraph.central_nodes else "知识子图"
            }
        )
        documents.append(doc)
        
        return documents
    
    def _build_path_description(self, path: GraphPath) -> str:
        """构建路径的自然语言描述"""
        if not path.nodes:
            return "空路径"
            
        desc_parts = []
        for i, node in enumerate(path.nodes):
            desc_parts.append(node.get("name", f"节点{i}"))
            if i < len(path.relationships):
                rel_type = path.relationships[i].get("type", "相关")
                desc_parts.append(f" --{rel_type}--> ")
        
        return "".join(desc_parts)
    
    def _build_subgraph_description(self, subgraph: KnowledgeSubgraph) -> str:
        """构建子图的自然语言描述"""
        central_names = [node.get("name", "未知") for node in subgraph.central_nodes]
        node_count = len(subgraph.connected_nodes)
        rel_count = len(subgraph.relationships)
        
        return f"关于 {', '.join(central_names)} 的知识网络，包含 {node_count} 个相关概念和 {rel_count} 个关系。"
    
    def _rank_by_graph_relevance(self, documents: List[Document], query: str) -> List[Document]:
        """基于图结构相关性排序"""
        return sorted(documents, 
                     key=lambda x: x.metadata.get("relevance_score", 0.0), 
                     reverse=True)
    
    def _analyze_query_complexity(self, query: str) -> float:
        """分析查询复杂度"""
        complexity_indicators = ["什么", "如何", "为什么", "哪些", "关系", "影响", "原因"]
        score = sum(1 for indicator in complexity_indicators if indicator in query)
        return min(score / len(complexity_indicators), 1.0)

    def _identify_reasoning_patterns(self, subgraph: KnowledgeSubgraph) -> List[str]:
        """识别推理模式"""
        patterns = []

        # 分析图结构特征
        node_count = len(subgraph.central_nodes) + len(subgraph.connected_nodes)
        relationship_count = len(subgraph.relationships)

        if relationship_count == 0:
            return ["孤立节点"]

        # 分析关系类型分布
        rel_types = {}
        for rel in subgraph.relationships:
            rel_type = rel.get('type', '未知关系')
            rel_types[rel_type] = rel_types.get(rel_type, 0) + 1

        # 根据关系类型识别模式
        for rel_type, count in rel_types.items():
            if any(keyword in rel_type.upper() for keyword in ['INGREDIENT', 'CONTAIN', 'HAS', 'BELONGS_TO_CATEGORY']):
                patterns.append("组成关系")
            elif any(keyword in rel_type.upper() for keyword in ['CAUSE', 'EFFECT', 'LEAD']):
                patterns.append("因果关系")
            elif any(keyword in rel_type.upper() for keyword in ['SIMILAR', 'LIKE', 'SAME']):
                patterns.append("相似关系")
            elif any(keyword in rel_type.upper() for keyword in ['BELONG', 'CATEGORY', 'TYPE']):
                patterns.append("分类关系")
            elif any(keyword in rel_type.upper() for keyword in ['REPLACE', 'ALTERNATIVE', 'SUBSTITUTE']):
                patterns.append("替代关系")

        # 基于图结构特征识别模式
        if node_count > 10 and relationship_count > 15:
            patterns.append("复杂网络关系")

        # 基于节点标签识别模式
        all_nodes = subgraph.central_nodes + subgraph.connected_nodes
        node_labels = {}
        for node in all_nodes:
            labels = node.get('labels', [])
            for label in labels:
                node_labels[label] = node_labels.get(label, 0) + 1

        # 添加基于标签的推理模式
        if any('食材' in str(label) for label in node_labels.keys()):
            patterns.append("食材关联")
        if any('菜系' in str(label) for label in node_labels.keys()):
            patterns.append("菜系关联")
        if any('营养' in str(label) for label in node_labels.keys()):
            patterns.append("营养关联")

        # 去重并返回
        return list(set(patterns))

    def _build_reasoning_chain(self, pattern: str, subgraph: KnowledgeSubgraph) -> Optional[str]:
        """构建推理链"""
        try:
            all_nodes = subgraph.central_nodes + subgraph.connected_nodes
            relationships = subgraph.relationships

            if pattern == "组成关系":
                return self._build_composition_chain(all_nodes, relationships)
            elif pattern == "因果关系":
                return self._build_causality_chain(all_nodes, relationships)
            elif pattern == "相似关系":
                return self._build_similarity_chain(all_nodes, relationships)
            elif pattern == "分类关系":
                return self._build_classification_chain(all_nodes, relationships)
            elif pattern == "替代关系":
                return self._build_substitution_chain(all_nodes, relationships)
            elif pattern == "食材关联":
                return self._build_ingredient_chain(all_nodes, relationships)
            elif pattern == "菜系关联":
                return self._build_cuisine_chain(all_nodes, relationships)
            elif pattern == "营养关联":
                return self._build_nutrition_chain(all_nodes, relationships)
            elif pattern == "复杂网络关系":
                return self._build_complex_network_chain(all_nodes, relationships)
            else:
                return self._build_general_chain(all_nodes, relationships, pattern)

        except Exception as e:
            logger.error(f"构建推理链失败: {e}")
            return None

    def _validate_reasoning_chains(self, chains: List[str], query: str) -> List[str]:
        """验证推理链"""
        if not chains:
            return []

        validated_chains = []

        for chain in chains:
            # 1. 基本验证：非空且有一定长度
            if not chain :
                continue

            # 2. 与查询的相关性验证
            if self._is_relevant_to_query(chain, query):
                validated_chains.append(chain)

        # 3. 去重和排序
        unique_chains = list(set(validated_chains))

        # 4. 根据长度和质量排序（较长的推理链通常更详细）
        sorted_chains = sorted(unique_chains, key=lambda x: len(x), reverse=True)

        # 5. 限制返回数量
        return sorted_chains[:5]

    # 以下是具体的推理链构建方法
    def _build_composition_chain(self, nodes, relationships):
        """构建组成关系推理链"""
        composition_rels = [r for r in relationships if any(keyword in r.get('type', '').upper()
                                                            for keyword in ['INGREDIENT', 'CONTAIN', 'HAS', 'PART'])]

        if not composition_rels:
            return None

        # 找到最有代表性的组成关系
        rel = composition_rels[0]
        start_node = self._find_node_by_id(nodes, rel.get('start_node'))
        end_node = self._find_node_by_id(nodes, rel.get('end_node'))

        if start_node and end_node:
            start_name = start_node.get('name', '未知')
            end_name = end_node.get('name', '未知')
            return f"组成关系：{start_name} →{rel.get('type', '包含')}→ {end_name}"

        return None

    def _build_causality_chain(self, nodes, relationships):
        """构建因果关系推理链"""
        causality_rels = [r for r in relationships if any(keyword in r.get('type', '').upper()
                                                          for keyword in ['CAUSE', 'EFFECT', 'LEAD', 'RESULT'])]

        if not causality_rels:
            return None

        rel = causality_rels[0]
        start_node = self._find_node_by_id(nodes, rel.get('start_node'))
        end_node = self._find_node_by_id(nodes, rel.get('end_node'))

        if start_node and end_node:
            start_name = start_node.get('name', '未知')
            end_name = end_node.get('name', '未知')
            return f"因果关系：{start_name} →{rel.get('type', '导致')}→ {end_name}"

        return None

    def _build_similarity_chain(self, nodes, relationships):
        """构建相似关系推理链"""
        similarity_rels = [r for r in relationships if any(keyword in r.get('type', '').upper()
                                                           for keyword in ['SIMILAR', 'LIKE', 'SAME', 'RELATED'])]

        if not similarity_rels:
            return None

        rel = similarity_rels[0]
        start_node = self._find_node_by_id(nodes, rel.get('start_node'))
        end_node = self._find_node_by_id(nodes, rel.get('end_node'))

        if start_node and end_node:
            start_name = start_node.get('name', '未知')
            end_name = end_node.get('name', '未知')
            return f"相似关系：{start_name} ←{rel.get('type', '相似于')}→ {end_name}"

        return None

    def _build_classification_chain(self, nodes, relationships):
        """构建分类关系推理链"""
        classification_rels = [r for r in relationships if any(keyword in r.get('type', '').upper()
                                                               for keyword in ['BELONG', 'CATEGORY', 'TYPE', 'CLASS'])]

        if not classification_rels:
            return None

        rel = classification_rels[0]
        start_node = self._find_node_by_id(nodes, rel.get('start_node'))
        end_node = self._find_node_by_id(nodes, rel.get('end_node'))

        if start_node and end_node:
            start_name = start_node.get('name', '未知')
            end_name = end_node.get('name', '未知')
            return f"分类关系：{start_name} →{rel.get('type', '属于')}→ {end_name}"

        return None

    def _build_substitution_chain(self, nodes, relationships):
        """构建替代关系推理链"""
        substitution_rels = [r for r in relationships if any(keyword in r.get('type', '').upper()
                                                             for keyword in ['REPLACE', 'ALTERNATIVE', 'SUBSTITUTE'])]

        if not substitution_rels:
            return None

        rel = substitution_rels[0]
        start_node = self._find_node_by_id(nodes, rel.get('start_node'))
        end_node = self._find_node_by_id(nodes, rel.get('end_node'))

        if start_node and end_node:
            start_name = start_node.get('name', '未知')
            end_name = end_node.get('name', '未知')
            return f"替代关系：{start_name} →{rel.get('type', '可替代')}→ {end_name}"

        return None

    def _build_ingredient_chain(self, nodes, relationships):
        """构建食材关联推理链"""
        ingredient_nodes = [n for n in nodes if any('食材' in str(label) for label in n.get('labels', []))]

        if len(ingredient_nodes) < 2:
            return None

        # 找到食材之间的关系
        ingredient_rels = []
        for rel in relationships:
            start_node = self._find_node_by_id(nodes, rel.get('start_node'))
            end_node = self._find_node_by_id(nodes, rel.get('end_node'))

            if start_node and end_node and any('食材' in str(label) for label in start_node.get('labels', [])) and any(
                    '食材' in str(label) for label in end_node.get('labels', [])):
                ingredient_rels.append(rel)

        if ingredient_rels:
            rel = ingredient_rels[0]
            start_node = self._find_node_by_id(nodes, rel.get('start_node'))
            end_node = self._find_node_by_id(nodes, rel.get('end_node'))

            if start_node and end_node:
                start_name = start_node.get('name', '未知')
                end_name = end_node.get('name', '未知')
                return f"食材关联：{start_name} 与 {end_name} 通过 {rel.get('type', '关联')} 关系相连"

        return f"食材网络：发现 {len(ingredient_nodes)} 种相关食材"

    def _build_cuisine_chain(self, nodes, relationships):
        """构建菜系关联推理链"""
        cuisine_nodes = [n for n in nodes if any('菜系' in str(label) for label in n.get('labels', []))]

        if not cuisine_nodes:
            return None

        cuisine_names = [n.get('name', '未知') for n in cuisine_nodes[:3]]
        return f"菜系关联：发现相关菜系 {', '.join(cuisine_names)}"

    def _build_nutrition_chain(self, nodes, relationships):
        """构建营养关联推理链"""
        nutrition_nodes = [n for n in nodes if any('营养' in str(label) for label in n.get('labels', []))]

        if not nutrition_nodes:
            return None

        nutrition_names = [n.get('name', '未知') for n in nutrition_nodes[:3]]
        return f"营养关联：发现营养相关元素 {', '.join(nutrition_names)}"

    def _build_complex_network_chain(self, nodes, relationships):
        """构建复杂网络推理链 - 完整版"""
        if not nodes:
            return "网络为空，无法进行分析"

        node_count = len(nodes)
        rel_count = len(relationships)

        # 1. 基础网络分析
        density = rel_count / (node_count * (node_count - 1)) if node_count > 1 else 0

        # 2. 节点类型分析
        label_distribution = {}
        for node in nodes:
            for label in node.get('labels', []):
                label_distribution[label] = label_distribution.get(label, 0) + 1

        # 3. 关系类型分析
        rel_type_distribution = {}
        for rel in relationships:
            rel_type = rel.get('type', '未知关系')
            rel_type_distribution[rel_type] = rel_type_distribution.get(rel_type, 0) + 1

        # 4. 中心性分析 - 找到关键节点
        node_centrality = {}
        for rel in relationships:
            start_id = rel.get('start_node')
            end_id = rel.get('end_node')
            node_centrality[start_id] = node_centrality.get(start_id, 0) + 1
            node_centrality[end_id] = node_centrality.get(end_id, 0) + 1

        # 找到度数最高的节点
        top_nodes = []
        for node_id, degree in sorted(node_centrality.items(), key=lambda x: x[1], reverse=True)[:5]:
            node = self._find_node_by_id(nodes, node_id)
            if node:
                top_nodes.append((node, degree))

        # 5. 路径分析 - 检查是否存在特定模式
        has_composition = any('INGREDIENT' in rel_type.upper() or 'HAS' in rel_type.upper()
                              for rel_type in rel_type_distribution.keys())
        has_categorization = any('CATEGORY' in rel_type.upper() or 'BELONGS' in rel_type.upper()
                                 for rel_type in rel_type_distribution.keys())
        has_similarity = any('SIMILAR' in rel_type.upper() or 'LIKE' in rel_type.upper()
                             for rel_type in rel_type_distribution.keys())

        # 6. 构建推理洞察
        insights = []

        # 网络规模洞察
        if node_count > 50:
            insights.append("这是一个大规模的知识网络")
        elif node_count > 20:
            insights.append("这是一个中等规模的知识网络")
        else:
            insights.append("这是一个聚焦的知识网络")

        # 网络密度洞察
        if density > 0.1:
            insights.append("网络连接密集，概念间关联丰富")
        elif density > 0.02:
            insights.append("网络连接适中，呈现典型的知识图谱特征")
        else:
            insights.append("网络连接较为稀疏，概念间关联较为专一")

        # 关键节点洞察
        if top_nodes:
            node_names = [f"{node.get('name', '未知节点')}({degree}连接)" for node, degree in top_nodes[:3]]
            insights.append(f"网络中的关键概念包括：{', '.join(node_names)}")

        # 节点类型洞察
        if label_distribution:
            main_labels = sorted(label_distribution.items(), key=lambda x: x[1], reverse=True)[:3]
            label_desc = [f"{label}({count})" for label, count in main_labels]
            insights.append(f"主要概念类型：{', '.join(label_desc)}")

        # 关系类型洞察
        if rel_type_distribution:
            main_rels = sorted(rel_type_distribution.items(), key=lambda x: x[1], reverse=True)[:3]
            rel_desc = [f"{rel_type}({count})" for rel_type, count in main_rels]
            insights.append(f"主要关联类型：{', '.join(rel_desc)}")

        # 模式识别洞察
        pattern_insights = []
        if has_composition:
            pattern_insights.append("组成关系")
        if has_categorization:
            pattern_insights.append("分类关系")
        if has_similarity:
            pattern_insights.append("相似关系")

        if pattern_insights:
            insights.append(f"识别出{len(pattern_insights)}种主要关联模式：{', '.join(pattern_insights)}")

        # 7. 应用价值分析
        application_insights = []

        # 检查是否是食材相关网络
        ingredient_count = sum(1 for label in label_distribution.keys() if '食材' in str(label))
        if ingredient_count > 5:
            application_insights.append("食材搭配分析")

        # 检查是否是菜系相关网络
        cuisine_count = sum(1 for label in label_distribution.keys() if '菜系' in str(label))
        if cuisine_count > 2:
            application_insights.append("菜系对比分析")

        # 检查是否是菜品相关网络
        dish_count = sum(1 for label in label_distribution.keys() if '菜品' in str(label))
        if dish_count > 3:
            application_insights.append("菜品推荐")

        if application_insights:
            insights.append(f"此网络可用于：{', '.join(application_insights)}")

        # 8. 构建完整的推理链
        reasoning_parts = []

        # 网络概览
        reasoning_parts.append(f"分析发现一个包含 {node_count} 个概念和 {rel_count} 条关联的知识网络")

        # 添加所有洞察
        reasoning_parts.extend(insights)

        # 网络质量评估
        if node_count >= 10 and rel_count >= 15 and density > 0.01:
            reasoning_parts.append("网络结构完整，支持深入的知识推理")
        elif node_count >= 5:
            reasoning_parts.append("网络结构清晰，可用于基础分析")
        else:
            reasoning_parts.append("网络规模较小，建议扩展查询范围")

        # 返回完整的推理链
        return "。".join(reasoning_parts) + "。"
    def _build_general_chain(self, nodes, relationships, pattern):
        """构建通用推理链"""
        if not relationships:
            return f"{pattern}：图中未发现明显关系"

        # 使用第一个关系构建通用链
        rel = relationships[0]
        start_node = self._find_node_by_id(nodes, rel.get('start_node'))
        end_node = self._find_node_by_id(nodes, rel.get('end_node'))

        if start_node and end_node:
            start_name = start_node.get('name', '未知')
            end_name = end_node.get('name', '未知')
            return f"{pattern}：{start_name} →{rel.get('type', '关联')}→ {end_name}"

        return f"{pattern}：图中发现 {len(relationships)} 条关系"

    def _find_node_by_id(self, nodes, node_id):
        """根据节点ID查找节点"""
        for node in nodes:
            if node.get('id') == node_id:
                return node
        return None

    def _is_relevant_to_query(self, chain, query):
        """检查推理链是否与查询相关"""
        if not query:
            return True

        # 简单的关键词匹配
        query_keywords = set(query.lower().split())
        chain_keywords = set(chain.lower().split())

        # 如果有共同关键词，则认为相关
        common_keywords = query_keywords.intersection(chain_keywords)
        return len(common_keywords) > 0
    
    def _find_entity_relations(self, graph_query: GraphQuery, session) -> List[GraphPath]:
        """查找实体间关系"""
        logger.info(f"查找实体关系: {graph_query.source_entities}")
        print(graph_query)
        paths = []

        try:
            # 构建实体关系查询 - 修正target匹配方式
            cypher_query = """
            // 查找实体间的直接关系
            UNWIND $source_entities as source_name
            MATCH (source)
            WHERE source.name CONTAINS source_name OR source.nodeId = source_name

            // 查找直接相连的关系
            MATCH (source)-[r]-(target)
            WHERE source <> target
            AND (
                NOT($target_entities IS NULL) AND $target_entities <> [] OR
                ANY(target_name IN $target_entities WHERE
                    target.name CONTAINS target_name OR
                    target.nodeId = target_name
                )
            )

            WITH source, target, r, type(r) as rel_type
            ORDER BY source.name, rel_type

            // 构建路径信息
            WITH collect(DISTINCT {
                source: source,
                target: target,
                relationship: r,
                type: rel_type
            }) as relations

            UNWIND relations as rel
            RETURN
                rel.source as source,
                rel.target as target,
                rel.relationship as relationship,
                rel.type as rel_type,
                1 as path_length,
                1.0 as relevance  // 直接关系相关性最高
            LIMIT $limit
            """

            result = session.run(cypher_query, {
                "source_entities": graph_query.source_entities,
                "target_entities": graph_query.target_entities or [],
                "limit": graph_query.max_nodes
            })

            for record in result:

                path = GraphPath(
                    nodes=[
                        {
                            "id": record["source"].get("nodeId", ""),
                            "name": record["source"].get("name", ""),
                            "labels": list(record["source"].labels),
                            "properties": dict(record["source"])
                        },
                        {
                            "id": record["target"].get("nodeId", ""),
                            "name": record["target"].get("name", ""),
                            "labels": list(record["target"].labels),
                            "properties": dict(record["target"])
                        }
                    ],
                    relationships=[{
                        "type": record["rel_type"],
                        "properties": dict(record["relationship"])
                    }],
                    path_length=record["path_length"],
                    relevance_score=record["relevance"],
                    path_type="direct_relation"
                )

                paths.append(path)

        except Exception as e:
            logger.error(f"实体关系查找失败: {e}")

        return paths

    def _find_shortest_paths(self, graph_query: GraphQuery, session) -> List[GraphPath]:
        """查找最短路径"""
        return []
    
    def _fallback_subgraph_extraction(self, graph_query: GraphQuery) -> KnowledgeSubgraph:
        """降级子图提取"""
        return KnowledgeSubgraph(
            central_nodes=[],
            connected_nodes=[],
            relationships=[],
            graph_metrics={},
            reasoning_chains=[]
        )
    
    def close(self):
        """关闭资源连接"""
        if hasattr(self, 'driver') and self.driver:
            self.driver.close()
            logger.info("图RAG检索系统已关闭") 