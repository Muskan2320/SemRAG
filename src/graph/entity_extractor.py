import spacy

nlp = spacy.load("en_core_web_sm")

def extract_entities(texts):
    entities = set()

    for text in texts:
        doc = nlp(text)
        for ent in doc.ents:
            cleaned = ent.text.strip()
            if (
                len(cleaned) > 3
                and cleaned.lower() not in {"one", "two"}
                and not cleaned.isupper()
                and not cleaned.islower()
            ):
                entities.add(cleaned)
                
    return list(entities)
