from neo4j import GraphDatabase

# 连接到 Neo4j 数据库（假设 Neo4j 在 localhost:7687 上运行）
uri = "bolt://localhost:7687"  # 修改为你的 Neo4j 连接 URI
username = "neo4j"  # 默认用户名
password = "all-in-rag"  # 替换为你的 Neo4j 密码

# 初始化 Neo4j 数据库驱动
driver = GraphDatabase.driver(uri, auth=(username, password))


def test_direct_relationship_query():
    cypher_query = f"""
                    // 找到源实体
                    UNWIND ['川菜'] as entity_name
                    MATCH (source)
                    WHERE source.name CONTAINS entity_name 
                       OR source.nodeId = entity_name

                    // 获取指定深度的邻居
                    MATCH (source)-[r*1..2]-(neighbor)
                    WITH source, collect(DISTINCT neighbor) as neighbors, 
                         collect(DISTINCT r) as relationships
                    WHERE size(neighbors) <= 50

                    // 计算图指标
                    WITH source, neighbors, relationships,
                         size(neighbors) as node_count,
                         size(relationships) as rel_count

                    RETURN 
                        source,
                        neighbors[0..50] as nodes,
                        relationships[0..50] as rels,
                        {{
                            node_count: node_count,
                            relationship_count: rel_count,
                            density: CASE WHEN node_count > 1 THEN toFloat(rel_count) / (node_count * (node_count - 1) / 2) ELSE 0.0 END
                        }} as metrics
                    """

    # 执行查询
    with driver.session() as session:
        result = session.run(cypher_query, {
            "source_entities": ['川菜'],
            "max_nodes": 50
        })

        # 打印每一条查询结果
        for record in result:
            print(record)


# 调用测试函数
if __name__ == "__main__":
    test_direct_relationship_query()