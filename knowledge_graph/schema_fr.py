from cognee.low_level import DataPoint, Edge


class Technologie(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Produit(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Systeme(DataPoint):
    name: str
    fait_partie_du_produit: list[Produit] | None = None
    utilise: list[Technologie] | None = None
    s_integre_avec: list[Edge["Systeme", "Systeme"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Composant(DataPoint):
    name: str
    fait_partie_du_systeme: list[Systeme] | None = None
    fait_partie_du_composant: list[Edge["Composant", "Composant"]] = []
    utilise: list[Technologie] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Organisation(DataPoint):
    name: str
    fabrique: list[Produit] | None = None
    fournisseur_de: list[Edge["Organisation", "Organisation"]] = []
    partenaire_de: list[Edge["Organisation", "Organisation"]] = []
    fait_partie_de_organisation: list[Edge["Organisation", "Organisation"]] = []  # member -> group (was composee_de, reversed by most models)
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


# --- 3 new types -------------------------------------------------------------

class Processus(DataPoint):
    name: str
    s_applique_a: list[Produit] | None = None
    precede: list[Edge["Processus", "Processus"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Document(DataPoint):
    name: str
    decrit_produit: list[Produit] | None = None
    decrit_systeme: list[Systeme] | None = None
    decrit_composant: list[Composant] | None = None
    decrit_processus: list[Processus] | None = None
    produit_par: list[Organisation] | None = None
    reference: list[Edge["Document", "Document"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Role(DataPoint):
    name: str
    membre_de: list[Organisation] | None = None
    rend_compte_a: list[Edge["Role", "Role"]] = []
    responsable_processus: list[Processus] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Jalon(DataPoint):
    name: str
    fait_partie_du_processus: list[Processus] | None = None
    necessite: list[Document] | None = None
    a_pour_responsable: list[Role] | None = None
    precede: list[Edge["Jalon", "Jalon"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Projet(DataPoint):
    name: str
    developpe: list[Produit] | None = None
    utilise: list[Technologie] | None = None
    suit: list[Processus] | None = None
    a_pour_jalon: list[Jalon] | None = None
    est_porte_par: list[Organisation] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class GrapheEngipedia(DataPoint):
    technologies: list[Technologie] = []
    produits: list[Produit] = []
    systemes: list[Systeme] = []
    composants: list[Composant] = []
    organisations: list[Organisation] = []
    processus: list[Processus] = []
    documents: list[Document] = []
    roles: list[Role] = []
    jalons: list[Jalon] = []
    projets: list[Projet] = []
    metadata: dict = {"index_fields": [], "transparent": True}