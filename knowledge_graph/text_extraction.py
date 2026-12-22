import asyncio

from cognee.infrastructure.llm.extraction.knowledge_graph.extract_content_graph import (
    extract_content_graph,
)
from cognee.low_level import DataPoint, Edge

from schema_fr import GrapheEngipedia  # replace with your schema module

TEXTS = {
    "ICAFD": "ICAFD\n\nL'Ingénieur Cadrage Amont Fiabilité Durabilité (ICAFD)",
    "Aidco": """Aidco

Aidco est la société constituée des deux principaux constructeurs iraniens,
Iran Khodro et SAIPA qui à eux deux assurent plus de 90% de la production
iranienne. Voir aussi :

  * Renault Pars""",
}

STRICT_PROMPT = """Extrais un graphe de connaissances à partir du texte fourni.

Règles :
- Utilise uniquement ce qui est écrit explicitement dans le texte, sans connaissance externe.
- Copie les noms tels qu'ils apparaissent dans le texte.
- Une même entité a un seul type.
- La présence de deux entités dans le texte ne suffit pas à les relier.
- Une mention "Voir aussi" n'est pas une relation.
- Si aucune relation du schéma ne correspond exactement, n'en crée aucune.

Précisions :
- "A fabrique B" : B est un produit matériel ou logiciel, jamais une société.
- "A fait_partie_de_organisation B" : la société A est membre du groupe B.
  Exemple : "Aidco est constituée d'Iran Khodro et SAIPA"
  → Iran Khodro fait_partie_de_organisation Aidco
  → SAIPA fait_partie_de_organisation Aidco

Une liste vide est une réponse correcte."""


def print_graph(root):
    nodes, relations, visited = set(), set(), set()
    stack = [root]
    while stack:
        item = stack.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        if item is not root:
            nodes.add(f"{type(item).__name__}: {item.name}")
        for field in type(item).model_fields:
            value = getattr(item, field)
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, Edge):
                    relations.add(f"{child.source.name} --{child.relationship_type}--> {child.target.name}")
                    stack.extend([child.source, child.target])
                elif isinstance(child, DataPoint):
                    if item is not root:
                        relations.add(f"{item.name} --{field}--> {child.name}")
                    stack.append(child)
    print("Nodes:", *sorted(nodes), sep="\n  ")
    print("Relations:", *sorted(relations), sep="\n  ")


async def main():
    for text_label, text in TEXTS.items():
        for prompt_label, prompt in [("DEFAULT", None), ("STRICT", STRICT_PROMPT)]:
            for run in range(3):
                result = await extract_content_graph(text, GrapheEngipedia, custom_prompt=prompt)
                print(f"\n=== {text_label} | {prompt_label} run {run + 1} ===")
                print_graph(result)


asyncio.run(main())