import ast
import json
import re
from pathlib import Path

REPO = Path("sionna")
OUT_DIR = Path("sionna_forge_corpus")
OUT_DIR.mkdir(exist_ok=True)


def clean_notebook(nb_path: Path) -> str:
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    blocks = [f"# Tutorial: {nb_path.stem}\n"]
    for cell in data.get("cells", []):
        src = "".join(cell.get("source", [])).strip()
        if not src:
            continue
        # Strip base64 inline images if present in markdown
        src = re.sub(r"!\[.*?\]\(data:image/[^)]+\)", "", src)
        if cell.get("cell_type") == "markdown":
            blocks.append(src)
        elif cell.get("cell_type") == "code":
            blocks.append(f"```python\n{src}\n```")
    return "\n\n".join(blocks)


def extract_api_signatures(py_path: Path, root: Path) -> str:
    source = py_path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""

    mod_name = ".".join(py_path.relative_to(root).with_suffix("").parts)
    lines = [f"## Module `{mod_name}`"]
    mod_doc = ast.get_docstring(tree)
    if mod_doc:
        lines.append(mod_doc.strip())

    found = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            found = True
            bases = [ast.unparse(b) for b in node.bases]
            lines.append(f"\n### `class {node.name}({', '.join(bases)})`")
            cdoc = ast.get_docstring(node)
            if cdoc:
                lines.append(cdoc.strip()[:1200])
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (
                    item.name in ("__init__", "call", "build") or not item.name.startswith("_")
                ):
                    sig = ast.unparse(item.args)
                    lines.append(f"- `def {item.name}({sig})`")
                    fdoc = ast.get_docstring(item)
                    if fdoc:
                        first_para = fdoc.strip().split("\n\n")[0]
                        lines.append(f"  {first_para[:400]}")
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            found = True
            sig = ast.unparse(node.args)
            lines.append(f"\n### `def {node.name}({sig})`")
            fdoc = ast.get_docstring(node)
            if fdoc:
                lines.append(fdoc.strip()[:800])

    return "\n".join(lines) if found else ""


def write_chunks(prefix: str, sections: list[str], max_chars: int = 45000):
    chunk, size, idx = [], 0, 1
    for sec in sections:
        if size + len(sec) > max_chars and chunk:
            (OUT_DIR / f"{prefix}_{idx:02d}.md").write_text("\n\n---\n\n".join(chunk), encoding="utf-8")
            chunk, size, idx = [], 0, idx + 1
        chunk.append(sec)
        size += len(sec)
    if chunk:
        (OUT_DIR / f"{prefix}_{idx:02d}.md").write_text("\n\n---\n\n".join(chunk), encoding="utf-8")


def main():
    # 1. Extract PHY tutorials (PyTorch v2.2.1 gold standard)
    tut_sections = []
    for nb in sorted((REPO / "tutorials").rglob("*.ipynb")):
        if "rt" not in nb.parts:
            tut_sections.append(clean_notebook(nb))
    write_chunks("01_sionna_phy_tutorials", tut_sections)

    # 2. Extract docs & install/migration guides
    doc_sections = []
    for doc_file in sorted(REPO.rglob("*")):
        if doc_file.suffix in (".md", ".rst") and any(p in doc_file.parts for p in ("doc", "skills", "README.md")):
            if "rt" not in doc_file.parts:
                text = doc_file.read_text(encoding="utf-8", errors="ignore").strip()
                if text:
                    doc_sections.append(f"# Doc: {doc_file.relative_to(REPO)}\n\n{text}")
    write_chunks("02_sionna_docs_guides", doc_sections)

    # 3. Extract sionna.phy API signatures & docstrings
    api_sections = []
    phy_root = REPO / "src"
    for py_file in sorted((phy_root / "sionna" / "phy").rglob("*.py")):
        extracted = extract_api_signatures(py_file, phy_root)
        if extracted:
            api_sections.append(extracted)
    write_chunks("03_sionna_phy_api", api_sections)

    files = sorted(OUT_DIR.glob("*.md"))
    total_kb = sum(f.stat().st_size for f in files) / 1024
    print(f"Generated {len(files)} Markdown files ({total_kb:.1f} KB total) in {OUT_DIR}/")


if __name__ == "__main__":
    main()