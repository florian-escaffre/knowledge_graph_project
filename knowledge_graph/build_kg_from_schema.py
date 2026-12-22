import asyncio
import json
import os
from collections import Counter
import cognee
from cognee import visualize_graph
#from schema import EngipediaGraph
from schema_fr import GrapheEngipedia

# Avoid importing s3fs (AWS variables injected by Onyxia)
for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
    os.environ.pop(k, None)

N_ARTICLES = 2
DATASET = "engipedia2_test"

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

# Minimal test: send the first 10 Engipedia articles to Cognee, build the graph, save an HTML visualization.
data = json.load(open("data/engipedia_fr_store.json", encoding="utf-8"))
ents = list(data["entities"].values())[:N_ARTICLES]


async def main():
    # WARNING: wipes all existing cognee data
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)

    for e in ents:
        await cognee.add(  # type: ignore[misc]
            f"{e['_term']}\n\n{e['_text']}",
            dataset_name=DATASET,
        )

    await cognee.cognify(
        graph_model=GrapheEngipedia, # type: ignore[arg-type]
        datasets=[DATASET],
        custom_prompt=STRICT_PROMPT,
        summary_method="from_extraction",
    )   
    await visualize_graph("data/kg/graph_test_schema_2.html", dataset=DATASET)

    # Check: node types present
    try:
        from cognee.infrastructure.databases.graph import get_graph_engine
        engine = await get_graph_engine()
        nodes, edges = await engine.get_graph_data()
        print("Node types:", Counter(n[1].get("type") for n in nodes))
        print("Nodes:", len(nodes), "| Edges:", len(edges))
    except Exception as exc:
        print("Could not count nodes:", exc)

asyncio.run(main())