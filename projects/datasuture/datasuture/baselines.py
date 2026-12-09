"""Deterministic baselines read only model-visible fields."""


from sqlglot import exp, parse_one

BASELINES = ("identity", "schema", "rewrite", "grammar")


def propose(visible: dict, method: str) -> dict:
    sql = visible["existing_sql"]
    contract = visible["business_contract"]
    if method == "identity":
        return {"status": "no_change"}
    if "Event eligibility is unspecified" in contract:
        return {"status": "needs_clarification", "question": "Are confirmed events required for an entry to qualify?"}
    tree = parse_one(sql, read="duckdb")
    if method == "grammar":
        for alias in tree.expressions:
            if alias.alias_or_name == "total_cents" and isinstance(alias, exp.Alias):
                aggregate = alias.find(exp.Count)
                if aggregate:
                    aggregate.replace(exp.Sum(this=aggregate.this.copy()))
        if tree.args.get("with_") is None:
            source = tree.args["from_"].this
            cte = parse_one(
                "SELECT * FROM source_table QUALIFY ROW_NUMBER() OVER "
                "(PARTITION BY tenant, entry_id ORDER BY revision DESC) = 1",
                read="duckdb",
            )
            cte.args["from_"].this.set("this", source.this.copy())
            source.set("this", exp.to_identifier("ranked_entries"))
            tree.with_("ranked_entries", as_=cte, copy=False)
    outer = tree.find(exp.Sum)
    if outer:
        for multiply in outer.find_all(exp.Mul):
            if multiply.right == exp.Literal.number(100):
                if "now stores USD cents" in visible["migration"]:
                    multiply.replace(multiply.left.copy())
                break
        else:
            if "now stores whole USD" in visible["migration"]:
                amount = next(outer.find_all(exp.Column), None)
                if amount and amount.name == "amount":
                    amount.replace(exp.Mul(this=amount.copy(), expression=exp.Literal.number(100)))
    if method in {"rewrite", "grammar"}:
        outer_where = tree.args.get("where")
        if outer_where is None:
            return {"status": "no_change"}
        where = outer_where.this
        optional = "Events are optional" in contract
        joins = tree.args.get("joins", [])
        if joins:
            if not optional:
                event = joins[0].copy()
                exists = exp.Exists(this=exp.select("1").from_(event.this).where(event.args["on"]))
                tree.where(exists, append=True, copy=False)
            tree.set("joins", None)
        elif optional and isinstance(where, exp.And) and isinstance(where.right, exp.Exists):
            tree.set("where", exp.Where(this=where.left.copy()))
        if outer:
            for coalesce in list(outer.find_all(exp.Coalesce)):
                if coalesce.expressions == [exp.Literal.number(0)]:
                    coalesce.replace(coalesce.this.copy())
        for state in list(tree.find_all(exp.In)):
            if state.this.name == "state" and exp.Literal.string("posted") in state.expressions:
                state.replace(exp.EQ(this=state.this.copy(), expression=exp.Literal.string("posted")))
    if tree == parse_one(sql, read="duckdb"):
        return {"status": "no_change"}
    return {"status": "repair", "sql": tree.sql(dialect="duckdb")}
