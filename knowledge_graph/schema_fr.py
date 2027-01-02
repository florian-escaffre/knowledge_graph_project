from cognee.low_level import DataPoint, Edge


class Technologie(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Plateforme(DataPoint):
    """Vehicle platform or platform family (e.g. CMF-CD is a family, P32S one of its platforms)."""
    name: str
    description: str | None = None
    appartient_a_famille: list[Edge["Plateforme", "Plateforme"]] = []  # platform -> family
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Site(DataPoint):
    """Plant or production site (e.g. an assembly plant in a given city)."""
    name: str
    description: str | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Produit(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    construit_sur: list[Plateforme] | None = None
    fabrique_sur_site: list[Site] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Systeme(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    fait_partie_du_produit: list[Produit] | None = None
    utilise: list[Technologie] | None = None
    s_integre_avec: list[Edge["Systeme", "Systeme"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Composant(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    fait_partie_du_systeme: list[Systeme] | None = None
    fait_partie_du_composant: list[Edge["Composant", "Composant"]] = []
    utilise: list[Technologie] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Organisation(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    fabrique: list[Produit] | None = None
    fournisseur_de: list[Edge["Organisation", "Organisation"]] = []
    partenaire_de: list[Edge["Organisation", "Organisation"]] = []
    fait_partie_de_organisation: list[Edge["Organisation", "Organisation"]] = []  # member -> group (was composee_de, reversed by most models)
    detient_participation_dans: list[Edge["Organisation", "Organisation"]] = []  # shareholder -> company (owns a share, not a member)
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


# --- 3 new types -------------------------------------------------------------

class Processus(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    s_applique_a: list[Produit] | None = None
    precede: list[Edge["Processus", "Processus"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Document(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    decrit_produit: list[Produit] | None = None
    decrit_systeme: list[Systeme] | None = None
    decrit_composant: list[Composant] | None = None
    decrit_processus: list[Processus] | None = None
    produit_par: list[Organisation] | None = None
    reference: list[Edge["Document", "Document"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class ApplicationNumerique(DataPoint):
    """Internal software tool or digital application (e.g. IRIS)."""
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    calcule: list[Document] | None = None  # indicators / documents the application produces
    utilisee_par: list[Organisation] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Role(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    membre_de: list[Organisation] | None = None
    rend_compte_a: list[Edge["Role", "Role"]] = []
    responsable_processus: list[Processus] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Jalon(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    fait_partie_du_processus: list[Processus] | None = None
    necessite: list[Document] | None = None
    a_pour_responsable: list[Role] | None = None
    precede: list[Edge["Jalon", "Jalon"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Projet(DataPoint):
    name: str
    description: str | None = None  # one sentence from the text, with its figures and dates
    developpe: list[Produit] | None = None
    utilise: list[Technologie] | None = None
    suit: list[Processus] | None = None
    a_pour_jalon: list[Jalon] | None = None
    est_porte_par: list[Organisation] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class GrapheEngipedia(DataPoint):
    technologies: list[Technologie] = []
    plateformes: list[Plateforme] = []
    sites: list[Site] = []
    produits: list[Produit] = []
    systemes: list[Systeme] = []
    composants: list[Composant] = []
    organisations: list[Organisation] = []
    processus: list[Processus] = []
    documents: list[Document] = []
    applications: list[ApplicationNumerique] = []
    roles: list[Role] = []
    jalons: list[Jalon] = []
    projets: list[Projet] = []
    metadata: dict = {"index_fields": [], "transparent": True}

# Extraction prompt that goes with this schema. Examples are invented on purpose
# (not taken from the evaluation articles), so the evaluation is not biased.
EXTRACTION_PROMPT = """Extrais un graphe de connaissances à partir du texte fourni.

Règles :
- Utilise uniquement ce qui est écrit explicitement dans le texte, sans connaissance externe.
- Copie les noms tels qu'ils apparaissent dans le texte.
- Une même entité a un seul type et un seul nom : si le texte donne plusieurs noms
  (ex. "le modèle X, appelé Y dans ce pays"), crée une seule entité nommée X.
- La présence de deux entités dans le texte ne suffit pas à les relier.
- Une mention "Voir aussi" n'est pas une relation.
- Si aucune relation du schéma ne correspond exactement, n'en crée aucune.

Description :
- Pour chaque entité, "description" est une phrase courte reprise du texte, avec ses chiffres,
  pourcentages, dates et lieux (ex. "société créée en 2004, détenue à 60 % par P").

Types :
- Une plateforme ou une famille de plateformes est une Plateforme, jamais un Produit.
- Une usine ou un site de production est un Site.
- Un indicateur, une définition, une norme ou un tableau de suivi est un Document, jamais une Technologie.
- Un outil informatique ou une application interne est une ApplicationNumerique.

Relations :
- "A fabrique B" : B est un produit matériel ou logiciel, jamais une société.
- "A fait_partie_de_organisation B" : la société A est membre du groupe B.
  Exemple : "Le groupe G est constitué des sociétés S1 et S2"
  → S1 fait_partie_de_organisation G ; S2 fait_partie_de_organisation G
- "A detient_participation_dans B" : A possède des parts de la société B.
  Exemple : "La société B est détenue à 60 % par P et à 40 % par Q"
  → P detient_participation_dans B ; Q detient_participation_dans B
  Une participation n'est pas une appartenance : ne pas utiliser fait_partie_de_organisation.
- "A calcule B" : l'application A produit l'indicateur ou le document B.
- "V construit_sur P" : le véhicule V est construit sur la plateforme P.
- "P appartient_a_famille F" : la plateforme P fait partie de la famille de plateformes F.
  Exemple : "La famille F est constituée des plateformes P1 et P2"
  → P1 appartient_a_famille F ; P2 appartient_a_famille F (jamais F appartient_a_famille P1)
- "V fabrique_sur_site S" : le produit V est fabriqué dans l'usine S.

Relations et descriptions :
- Quand une phrase relie deux entités, crée la relation dans le champ prévu. La description peut
  répéter l'information, mais elle ne remplace jamais la relation.
  Exemple : "La société S, constituée des sociétés A et B, produit le modèle M dans l'usine U"
  → A fait_partie_de_organisation S ; B fait_partie_de_organisation S ; S fabrique M ;
    M fabrique_sur_site U
  (et non pas seulement une description de S qui cite A, B et M).
- "A calcule I" : l'application A calcule l'indicateur I. "D decrit_processus P" : le document D
  décrit ou mesure le processus P.

Une liste vide est correcte seulement si le texte ne relie aucune entité."""