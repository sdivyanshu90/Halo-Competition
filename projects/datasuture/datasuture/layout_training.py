"""Training-only SQL-layout augmentation with execution-checked demonstrations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from .dataset import gold, load_bundle, prompt
from .evaluation import score
from .io import json_line, write_rows


def alternate(task, sql, grouped):
    facts = task.pipeline.facts
    original = (f"WITH latest AS (\n  SELECT * FROM {facts}\n"
                "  QUALIFY ROW_NUMBER() OVER (PARTITION BY tenant, entry_id ORDER BY revision DESC) = 1\n)\n")
    if grouped:
        latest = (f"SELECT v.* FROM {facts} v JOIN (SELECT tenant, entry_id, MAX(revision) AS last_rev "
                  f"FROM {facts} GROUP BY tenant, entry_id) k ON v.tenant=k.tenant AND "
                  "v.entry_id=k.entry_id AND v.revision=k.last_rev")
    else:
        latest = (f"SELECT v.* FROM {facts} v WHERE v.revision=(SELECT MAX(q.revision) FROM "
                  f"{facts} q WHERE q.tenant=v.tenant AND q.entry_id=v.entry_id)")
    sql = sql.replace(original, "").replace("FROM latest AS f", f"FROM ({latest}) AS f")
    # An outer projection remains valid even when the damaged input omits deduplication.
    if grouped:
        return f"WITH measured AS ({sql}) SELECT {', '.join(task.pipeline.columns)} FROM measured"
    return f"SELECT summary.* FROM ({sql}) AS summary"


def demonstrations(task):
    result = [{"messages": prompt(task) + [{"role": "assistant", "content": json_line(gold(task))}]}]
    for grouped in (False, True):
        modified = replace(task, existing_sql=alternate(task, task.existing_sql, grouped))
        target = gold(task)
        if target.get("sql"):
            target["sql"] = alternate(task, target["sql"], grouped)
        if not score(modified, target)["success"]:
            raise ValueError(f"invalid demonstration {task.id}")
        if target["status"] == "repair":
            check = score(modified, {"status": "no_change"})
            if not check["execution_valid"] or check["hidden_matched"] == check["hidden_total"]:
                raise ValueError(f"defect lost during rewriting: {task.id}")
        result.append({"messages": prompt(modified) + [{"role": "assistant", "content": json_line(target)}]})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tasks = [t for t in load_bundle(args.bundle) if t.pipeline.split == "train"]
    held = {max(t.group for t in tasks if t.pipeline.name == domain)
            for domain in {t.pipeline.name for t in tasks}}
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = pool.map(demonstrations, (t for t in tasks if t.group not in held))
        write_rows(args.output, (row for group in groups for row in group))


if __name__ == "__main__":
    main()
