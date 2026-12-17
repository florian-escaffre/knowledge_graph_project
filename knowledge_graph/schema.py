from cognee.low_level import DataPoint, Edge


class Technology(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Product(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class System(DataPoint):
    name: str
    part_of_product: list[Product] | None = None
    uses: list[Technology] | None = None
    integrates_with: list[Edge["System", "System"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Component(DataPoint):
    name: str
    part_of_system: list[System] | None = None
    part_of_component: list[Edge["Component", "Component"]] = []
    uses: list[Technology] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Organization(DataPoint):
    name: str
    manufactures: list[Product] | None = None
    supplier_of: list[Edge["Organization", "Organization"]] = []
    partner_of: list[Edge["Organization", "Organization"]] = []
    composed_of: list[Edge["Organization", "Organization"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


# --- 3 new types -------------------------------------------------------------

class Process(DataPoint):
    name: str
    applies_to: list[Product] | None = None
    precedes: list[Edge["Process", "Process"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Document(DataPoint):
    name: str
    describes_product: list[Product] | None = None
    describes_system: list[System] | None = None
    describes_component: list[Component] | None = None
    describes_process: list[Process] | None = None
    produced_by: list[Organization] | None = None
    references: list[Edge["Document", "Document"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Role(DataPoint):
    name: str
    member_of: list[Organization] | None = None
    reports_to: list[Edge["Role", "Role"]] = []
    responsible_for_process: list[Process] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Milestone(DataPoint):
    name: str
    part_of_process: list[Process] | None = None
    requires: list[Document] | None = None
    has_responsible: list[Role] | None = None
    precedes: list[Edge["Milestone", "Milestone"]] = []
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Project(DataPoint):
    name: str
    develops: list[Product] | None = None
    uses: list[Technology] | None = None
    follows: list[Process] | None = None
    has_milestone: list[Milestone] | None = None
    carried_out_by: list[Organization] | None = None
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class EngipediaGraph(DataPoint):
    technologies: list[Technology] = []
    products: list[Product] = []
    systems: list[System] = []
    components: list[Component] = []
    organizations: list[Organization] = []
    processes: list[Process] = []
    documents: list[Document] = []
    roles: list[Role] = []
    milestones: list[Milestone] = []
    projects: list[Project] = []
    metadata: dict = {"index_fields": [], "transparent": True}
