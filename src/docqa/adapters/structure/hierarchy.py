"""
Hierarchy propagation: turn a flat element stream (some tagged as TITLE with a
heading_level) into a section tree, and stamp each element with its section_path.

Pure post-processing — no rules, no per-page model calls. Heading levels come
from the model (VLM for scans, LLM outline for native text); this module only
carries the active lineage forward across the document, stitching sections that
span pages because the lineage is never reset at a page boundary.
"""
from __future__ import annotations

from docqa.kernel.contracts import HierarchyBuilder, SectionNode
from docqa.kernel.model import ElementType, ParsedElement

_SEP = " › "


def assign_section_paths(elements: list[ParsedElement]) -> None:
    """Set `section_path` on every element in place via active-lineage carry-forward."""
    lineage: dict[int, str] = {}
    for el in sorted(elements, key=lambda e: (e.page_num, e.reading_order)):
        if el.element_type == ElementType.TITLE and el.heading_level:
            lvl = el.heading_level
            title = " ".join((el.text or "").split())  # collapse PDF line breaks in headings
            if title:
                lineage[lvl] = title
                for deeper in [k for k in lineage if k > lvl]:  # prune obsolete sub-levels
                    del lineage[deeper]
        el.section_path = _SEP.join(lineage[k] for k in sorted(lineage))


class LineageHierarchyBuilder(HierarchyBuilder):
    """Builds the section tree from heading_level-tagged elements (after assignment)."""

    def build(self, elements: list[ParsedElement]) -> list[SectionNode]:
        assign_section_paths(elements)
        nodes: dict[str, SectionNode] = {}
        order: list[str] = []
        for el in sorted(elements, key=lambda e: (e.page_num, e.reading_order)):
            path = el.section_path
            if not path:
                continue
            node = nodes.get(path)
            if node is None:
                titles = path.split(_SEP)
                node = SectionNode(
                    level=len(titles),
                    title=titles[-1],
                    section_path=path,
                    page_first=el.page_num,
                    page_last=el.page_num,
                )
                nodes[path] = node
                order.append(path)
            else:
                node.page_first = min(node.page_first, el.page_num)
                node.page_last = max(node.page_last, el.page_num)

        # Link children to parents by path prefix; return top-level nodes.
        roots: list[SectionNode] = []
        for path in order:
            node = nodes[path]
            parent_path = _SEP.join(path.split(_SEP)[:-1])
            parent = nodes.get(parent_path)
            if parent is not None:
                parent.children.append(node)
            else:
                roots.append(node)
        return roots


def print_tree(nodes: list[SectionNode], indent: int = 0) -> None:
    """Debug helper: pretty-print the section tree with page spans."""
    for n in nodes:
        span = f"p{n.page_first}" if n.page_first == n.page_last else f"p{n.page_first}-{n.page_last}"
        print(f"{'  ' * indent}{'#' * n.level} {n.title}  [{span}]")
        print_tree(n.children, indent + 1)
