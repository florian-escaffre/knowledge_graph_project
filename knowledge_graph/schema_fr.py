from cognee.low_level import DataPoint, Edge


class Technologie(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Produit(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Organisation(DataPoint):
    name: str
    fabrique: list[Produit] | None = None
    fournisseur_de: list[Edge["Organisation", "Organisation"]] = []
    partenaire_de: list[Edge["Organisation", "Organisation"]] = []
    composee_de: list[Edge["Organisation", "Organisation"]] = []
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


class Projet(DataPoint):
    name: str
    developpe_produit: list[Produit] | None = None
    developpe_systeme: list[Systeme] | None = None
    utilise: list[Technologie] | None = None
    detenu_par: list[Organisation] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Role(DataPoint):
    name: str
    membre_de: list[Organisation] | None = None
    rend_compte_a: list[Edge["Role", "Role"]] = []
    travaille_sur: list[Projet] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class GrapheEngipedia(DataPoint):
    roles: list[Role] = []
    projets: list[Projet] = []
    composants: list[Composant] = []
    systemes: list[Systeme] = []
    organisations: list[Organisation] = []
    produits: list[Produit] = []
    technologies: list[Technologie] = []
    metadata: dict = {"index_fields": [], "transparent": True}