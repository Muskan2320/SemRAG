def kg_to_context(G):
    lines = []

    for node in G.nodes():
        neighbors = list(G.neighbors(node))
        if neighbors:
            line = f"{node} is related to {', '.join(neighbors)}."
            lines.append(line)

    return "\n".join(lines)
