import networkx as nx
import community as community_louvain

def detect_communities(G):
    """
    Detect communities in a knowledge graph using Louvain.
    Returns a dict: node -> community_id
    """
    partition = community_louvain.best_partition(G)
    return partition
