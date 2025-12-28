import re

def extract_relations(texts, entities):
    relations = []

    for text in texts:
        present = [
            e for e in entities
            if re.search(rf"\b{re.escape(e)}\b", text)
        ]

        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                relations.append(
                    (present[i], "related_to", present[j])
                )

    return relations
