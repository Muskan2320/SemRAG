import networkx as nx

def build_knowledge_graph(entities, relations):
    """
    Build a Knowledge Graph using NetworkX.
    Nodes = entities
    Edges = relationships
    """
    G = nx.Graph()

    # entities are plain strings
    for entity in entities:
        G.add_node(entity)

    for e1, rel, e2 in relations:
        G.add_edge(e1, e2, relation=rel)

    return G