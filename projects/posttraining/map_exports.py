"""Editable Graphviz workflows for an independent, screenshot-only transfer check.

The renderer owns the directed edges. The model receives only raster crops.
Each word in the routes field describes one chain in reading-order node IDs.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from map_palette import COLORS

# Topic, columns, start/gate/finish, labels, fixed routes, one reversible link, decision change.
WORKFLOWS = (
    (
        "News desk",
        3,
        "ABC",
        "Draft Edit Publish Pitch Rewrite Schedule Hold Archive Print",
        "ABC ADE FC DGH FIH ED EB",
        "EF",
        "flip",
    ),
    (
        "Expenses",
        3,
        "AEI",
        "Claim Verify Query Triage Sign Reply Revise Ledger Pay",
        "ABEHI ADG CB FC EF BE",
        "GH",
        "flip",
    ),
    (
        "Software release",
        3,
        "BEH",
        "Mirror Commit Patch Test Approve Rebuild Logs Deploy Queue",
        "BEH BC FIH BADG HG DE FE",
        "CF",
        "flip",
    ),
    (
        "Translation",
        3,
        "DBF",
        "Assign Review Format Text Translate Send Defer Glossary Print",
        "DABCF DE DGH IF IH BE EB",
        "EF",
        "flip",
    ),
    (
        "Warehouse",
        4,
        "ABH",
        "Pick Check Pack Ship List Sort Label Handoff Stock Recount Hold Return",
        "ABCDH AEF GH EIJKL LK HG FB",
        "FG",
        "flip",
    ),
    (
        "Course credits",
        3,
        "AEK",
        "Apply Verify Issue Class Assess Resit Hours Record Index Appeal Credit File",
        "ABEH HI CF EF IL HK ADG GJ DE CB",
        "JK",
        "flip",
    ),
    (
        "Print studio",
        4,
        "EGL",
        "Brief Design Draft Sample Intake Color Proof Trim Quote Revise Pack Mail",
        "EFGHL EABCD HD BC KL IJ JF EI",
        "JK",
        "flip",
    ),
    (
        "Library",
        3,
        "BGJ",
        "Count Request Search Fetch Waitlist Notify ID Desk Renew Issue Receipt Shelve",
        "BADGJ BE EH EF CFI GH IH KL LI KJ",
        "HK",
        "flip",
    ),
    (
        "Purchasing",
        3,
        "AEI",
        "Order Plan Quote Sort Sign Vendor Amend Batch Buy",
        "ABEHI ADGHI BC CF FI ED",
        "FE",
        "both",
    ),
    (
        "Field survey",
        4,
        "AFD",
        "Start Assign Visit Report Plan Consent Check Sync Queue Draft Map Store",
        "ABFGHD ABCD EIJK AE JF KG",
        "KL",
        "both",
    ),
    (
        "Training",
        3,
        "AEI",
        "Enroll Lab Notes Read Exam Grade Repeat Index Badge",
        "ABEHI ADG DE EB CF FE",
        "BC",
        "neither",
    ),
    (
        "Repairs",
        4,
        "EGL",
        "Inspect Quote Amend Query Ticket Parts Check Dispatch Log Return Test Finish",
        "EFGHL EABC CB BF CD HD EI IJ LK",
        "JK",
        "neither",
    ),
)
# Line style, marker, background, stroke, shape, width, arrow scale, dpi, flip x/y.
THEMES = (
    ("solid", "normal", "#ffffff", "#233952", "rounded", 2.7, 1.9, 96, False, False),
    ("dashed", "vee", "#172331", "#e3edf9", "square", 3.0, 2.0, 112, True, False),
    ("solid", "onormal", "#faf8f3", "#47352c", "square", 2.1, 2.15, 128, False, True),
    ("solid", "open", "#eff5f6", "#1c4852", "rounded", 3.3, 1.85, 100, True, True),
)


def graph(index, theme, reverse):
    title, cols, roles, names, routes, edit, kind = WORKFLOWS[index]
    names = names.split()
    assert len(names) % cols == 0 and len(set(roles)) == 3
    rows = len(names) // cols
    style, arrow, background, ink, corners, pen, scale, dpi, flip_x, flip_y = THEMES[theme]
    ids = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(names)]
    role = dict(zip(roles, "SGT", strict=True))

    def coord(c):
        row, col = divmod(ids.index(c), cols)
        return (rows - 1 - row if flip_y else row, cols - 1 - col if flip_x else col)

    ordered = sorted(ids, key=coord)
    keys = {c: role.get(c, f"N{i + 1}") for i, c in enumerate(ordered)}
    name = {keys[c]: names[ids.index(c)] for c in ids}
    links = {(a, b) for route in routes.split() for a, b in zip(route, route[1:], strict=False)}
    assert tuple(edit) not in links and tuple(reversed(edit)) not in links
    links.add(tuple(edit[::-1] if reverse else edit))
    for a, b in links:
        assert sum(abs(i - j) for i, j in zip(coord(a), coord(b), strict=True)) == 1, (title, a, b)
    digraph = [
        f'digraph job {{ graph [splines=line, pad=0.24, dpi={dpi}, bgcolor="{background}"];',
        f'node [fontname="DejaVu Sans",fontsize=12,shape=box,fixedsize=true,width=1.32,height=0.58,style="filled{",rounded" if corners == "rounded" else ""}",fontcolor="white",penwidth=0];',
        f'edge [arrowsize={scale},arrowhead={arrow},arrowtail={arrow},color="{ink}",style={style},penwidth={pen}];',
    ]
    for c in ids:
        y, x = coord(c)
        u = x * (188 + 5 * (index % 4) + theme * 4)
        v = -y * (129 + 5 * (index % 3) + theme * 4)
        digraph.append(f'{c} [label="{name[keys[c]]}", pos="{u},{v}!", fillcolor="{COLORS[role.get(c, "step")]}"];')
    for a, b in sorted(links):
        both = (b, a) in links
        if both and a > b:
            continue
        digraph.append(f"{a} -> {b} [dir={'both' if both else 'forward'}];")
    digraph.append("}")
    ref = {
        "name": title,
        "theme": theme,
        "reverse": bool(reverse),
        "kind": kind,
        "nodes": name,
        "edges": sorted([keys[a], keys[b]] for a, b in links),
    }
    return "\n".join(digraph) + "\n", ref


def export(directory):
    directory.mkdir(parents=True, exist_ok=True)
    references = {}
    for i in range(len(WORKFLOWS)):
        for j in range(len(THEMES)):
            for flip in (False, True):
                source, ref = graph(i, j, flip)
                data = subprocess.run(
                    ["neato", "-n2", "-Tpng:cairo"], input=source.encode(), stdout=subprocess.PIPE, check=True
                ).stdout
                code = hashlib.sha256(data).hexdigest()
                assert code not in references
                (directory / (code + ".png")).write_bytes(data)
                references[code] = ref
    return references


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--references", type=Path, required=True)
    cfg = cli.parse_args()
    cfg.references.write_text(json.dumps(export(cfg.directory), indent=2) + "\n")
