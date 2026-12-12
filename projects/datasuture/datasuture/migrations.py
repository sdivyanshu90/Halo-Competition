"""Generate versioned ledger migrations with matched SQL and independently variable business contracts."""

import hashlib
import json
import random

SEEDS = {
    "train": (73,),
    "dev": (16411, 17077, 18223),
    "preview": (20011, 20627, 21401),
    "test": (32003, 34123, 35879),
    "transfer": (41539, 43457, 45491),
    "notice": (61169, 62773, 63391),
    "bulletin": (81049, 82361, 84913),
    "rollout": (86011, 87523, 89393),
    "brief": (102001, 103069, 107099),
    "handover": (109151, 110017, 112121),
}
SUITES = {"all": ("test", "transfer"), "audit": ("bulletin", "rollout"), "release": ("brief", "handover")}
SPLITS = (*[name for name in SEEDS if name != "train"], *SUITES)
DOMAINS = {
    "train": [
        "orders credits shop count rebate",
        "trips fees depot stops surcharge",
        "invoices vouchers branch packages discount",
        "rentals charges city nights supplement",
        "parcels costs area pieces handling",
        "sales refunds store items credit",
        "stays taxes property rooms levy",
        "rides tolls region miles toll",
        "bills offsets owner seats reduction",
        "repairs extras garage parts labor",
    ],
    "dev": ["jobs bonuses foreman shifts bonus", "bookings waivers site guests waiver"],
    "preview": ["shipments surcharges warehouse boxes charge", "contracts deductions team days deduction"],
    "test": [
        "tickets concessions venue passes concession",
        "lessons materials teacher hours supply",
        "washes tips salon clients gratuity",
        "loads allowances carrier tons allowance",
    ],
    "transfer": [
        "leases penalties manager months penalty",
        "subscriptions rebates publisher copies incentive",
        "visits services facility sessions add_on",
        "routes grants district riders subsidy",
    ],
    "notice": [
        "work_orders amendments workshop labor_hours variance",
        "consignments corrections terminal cartons adjustment",
        "campaigns settlements channel impressions settlement",
        "lessors revisions portfolio assets adjustment_cents",
        "meter_reads trueups region_key kilowatts trueup",
    ],
    "bulletin": [
        "cargo waybills port pallets amendment",
        "courses bursaries faculty terms grant_value",
        "devices allowances_log fleet licenses fee",
        "printing adjustments desk pages markup",
    ],
    "rollout": [
        "loads_in weigh_ins mill kilos delta_cents",
        "workspaces promotions tenant users balance_change",
        "venues extras_feed booker events extra_cost",
        "reservations updates_log operator_no berths adjustment_value",
    ],
    "brief": [
        "containers storage_deltas dock crates storage_fee",
        "allocations credits_log division workstations offset_value",
        "purchases supplements supplier boxes_shipped charge_delta",
        "services recoveries cost_center calls_handled allowance_cents",
    ],
    "handover": [
        "orders_log unit_fees outlet_no bags service_charge",
        "dispatches settlements_log zone_key stops_made pay_delta",
        "rent_records service_adjustments lot_no vehicles charge_value",
        "exhibits royalty_changes gallery prints royalty_cents",
    ],
}
KEYS = {
    "train": ["entry_id", "line_id", "record_id", "item_id", "ref_id", "row_key"],
    "dev": ["leaf_id", "origin_id"],
    "preview": ["unit_key", "parent_id"],
    "test": ["document_id", "object_key", "link_id", "event_ref"],
    "transfer": ["source_id", "part_key", "fk_id", "transfer_key"],
    "notice": ["detail_key", "entity_no", "origin_ref", "parent_key", "detail_ref"],
    "bulletin": ["link_no", "reference_no", "txn_key", "source_key"],
    "rollout": ["parent_no", "document_ref", "origin_key", "line_key"],
    "brief": ["object_no", "invoice_ref", "record_key", "item_no"],
    "handover": ["billing_ref", "row_ref", "parent_uid", "fact_key"],
}
# amount column, adjustment identity, revision, eligibility field
NAMES = {
    "train": [
        "amount component version active",
        "price token seq approved",
        "value code edition posted",
        "cost line_num revision confirmed",
        "gross label generation valid",
    ],
    "dev": ["basis transaction_id step verified", "subtotal stream update_no accepted"],
    "preview": ["initial reason stamp cleared", "quoted fee_id ordinal included"],
    "test": [
        "original rate_id rev effective",
        "base_value segment position allowed",
        "base_cents operation write_no payable",
    ],
    "transfer": [
        "listed adjustment_id serial counted",
        "quoted_cents tag correction_no passed",
        "gross_cents code_id cycle final_flag",
    ],
    "notice": [
        "charge_cents posted_key revision_no booked",
        "face_value claim_ref edit_no recognized",
        "cost_cents event_code patch_no eligible",
    ],
    "bulletin": [
        "quote_cents change_key build_no accepted_flag",
        "tariff charge_ref cut_no use_flag",
        "initial_value strand edit_order is_ready",
    ],
    "rollout": [
        "nominal feed_ref revision_index in_scope",
        "stated_price reason_no issue_no can_bill",
        "billing_value stream_no series_no ok_flag",
    ],
    "brief": [
        "raw_cents posting_id edit_index cleared_flag",
        "fee_cents delta_id update_seq billable_flag",
        "net_price fee_key stamp_no is_authorized",
    ],
    "handover": [
        "current_quote adjust_no edit_id include_bit",
        "amount_due cost_key iteration cleared_bit",
        "value_cents ledger_ref counter_no is_due",
    ],
}
DIMENSIONS = ("history", "status", "basis", "coverage", "direction")
ASK = {
    "history": "Do repeated revisions replace prior values or add to them?",
    "status": "Are rows with a zero eligibility flag included?",
    "basis": "Is the amount per unit or per entry?",
    "coverage": "Should an entry with no eligible adjustment still count?",
    "direction": "Are adjustments added or deducted?",
}


def sql(columns, state, *, alternative=False):
    facts, events, bucket, units, change, rid, price, tag, version, flag = columns
    history, status, basis, coverage, direction = state
    if any(type(v) is not bool for v in state):
        raise ValueError("cannot execute an incomplete contract")
    source = events
    if history:
        source = (
            f"(SELECT *, ROW_NUMBER() OVER (PARTITION BY {rid}, {tag} "
            f"ORDER BY {version} DESC) AS rn FROM {events}) AS ranked"
        )
    conditions = (["rn = 1"] if history else []) + ([f"{flag} = 1"] if status else [])
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    group = f"SELECT {rid}, SUM({change}) AS adj FROM {source}{where} GROUP BY {rid}"
    sign = "+" if direction else "-"
    kind = "LEFT JOIN" if coverage else "JOIN"
    charge = f"s.{price} * s.{units}" if basis else f"s.{price}"
    target = f"({group})"
    prefix = ""
    if alternative:
        prefix = f"WITH changes AS ({group}) "
        target = "changes"
    return (
        f"{prefix}SELECT s.{bucket}, SUM({charge} {sign} COALESCE(a.adj, 0)) AS total "
        f"FROM {facts} AS s {kind} {target} AS a ON s.{rid} = a.{rid} GROUP BY s.{bucket}"
    )


def correlated(columns, state):
    """A separately written report with scalar subqueries for the handover notices."""
    facts, events, bucket, units, change, rid, price, tag, version, flag = columns
    history, status, basis, coverage, direction = state
    conditions = [f"e.{rid} = x.{rid}"]
    if history:
        conditions.append(
            f"e.{version} = (SELECT MAX(r.{version}) FROM {events} r WHERE r.{rid} = e.{rid} AND r.{tag} = e.{tag})"
        )
    if status:
        conditions.append(f"e.{flag} <> 0")
    predicate = f"FROM {events} e WHERE " + " AND ".join(conditions)
    amount = f"x.{units} * x.{price}" if basis else f"x.{price}"
    total = f"IFNULL((SELECT SUM(e.{change}) {predicate}), 0)"
    restrict = "" if coverage else f" WHERE EXISTS (SELECT 1 {predicate})"
    return (
        f"SELECT x.{bucket}, SUM({amount} {'+' if direction else '-'} {total}) AS total "
        f"FROM {facts} x{restrict} GROUP BY x.{bucket}"
    )


def staged(columns, state):
    """An existing report that removes superseded events with an anti-join before summing."""
    facts, events, bucket, units, change, rid, price, tag, version, flag = columns
    history, status, basis, coverage, direction = state
    keep = (
        f" WHERE NOT EXISTS (SELECT 1 FROM {events} newer WHERE newer.{rid} = f.{rid} "
        f"AND newer.{tag} = f.{tag} AND newer.{version} > f.{version})"
        if history
        else ""
    )
    eligible = f" WHERE {flag} = 1" if status else ""
    amount = f"b.{price} * b.{units}" if basis else f"b.{price}"
    join = "LEFT OUTER JOIN" if coverage else "INNER JOIN"
    return (
        f"WITH retained AS (SELECT f.* FROM {events} f{keep}), "
        f"movements AS (SELECT {rid}, SUM({change}) AS net FROM retained{eligible} GROUP BY {rid}) "
        f"SELECT b.{bucket}, SUM({amount}) {'+' if direction else '-'} SUM(COALESCE(v.net,0)) AS total "
        f"FROM {facts} b {join} movements v ON v.{rid} = b.{rid} GROUP BY b.{bucket}"
    )


def by_version(columns, state):
    """Legacy rollup using a join on the highest revision key instead of a window function."""
    facts, events, bucket, units, change, rid, price, tag, version, flag = columns
    history, status, basis, coverage, direction = state
    select = (
        f" JOIN (SELECT {rid}, {tag}, MAX({version}) AS {version} FROM {events} "
        f"GROUP BY {rid}, {tag}) last_seen USING ({rid}, {tag}, {version})"
        if history
        else ""
    )
    accepted = f" WHERE src.{flag} = 1" if status else ""
    amount = f"main_row.{price} * main_row.{units}" if basis else f"main_row.{price}"
    match = "LEFT JOIN" if coverage else "JOIN"
    return (
        f"WITH paid AS (SELECT src.{rid}, SUM(src.{change}) AS adjustment_sum FROM {events} src"
        f"{select}{accepted} GROUP BY src.{rid}) "
        f"SELECT main_row.{bucket}, SUM({amount} {'+' if direction else '-'} IFNULL(paid.adjustment_sum,0)) AS total "
        f"FROM {facts} main_row {match} paid ON paid.{rid} = main_row.{rid} GROUP BY main_row.{bucket}"
    )


def release_contract(columns, after, order, part):
    """Two new sets of clause language. A missing rule always leaves five sentences."""
    _, _, _, units, change, rid, price, tag, version, flag = columns
    if part == "brief":
        rules = [
            (
                f"Book all revisions for each pair of {tag} and {rid}, including earlier ones.",
                f"Use the maximum {version} for each combination of {rid} and {tag} and discard the rest.",
            ),
            (f"Disregard {flag} in this report.", f"Only a set {flag} bit authorizes inclusion."),
            (
                f"The quoted {price} pays for the entire order line regardless of volume.",
                f"The buyer pays {price} apiece for the quantity recorded in {units}.",
            ),
            (
                "Omit source rows left with zero qualifying events.",
                "A source row remains reportable with zero qualifying events.",
            ),
            (f"Take {change} away from the charge.", f"Collect {change} in addition to the charge."),
        ]
        unrelated = "The owner will publish this report at month end."
    else:
        rules = [
            (
                f"A new {version} for the same {tag} and {rid} is a further posting alongside all prior ones.",
                f"An update for the same {tag} and {rid} invalidates all previous revisions of that pair.",
            ),
            (
                f"Both zero and one in {flag} are equally admissible.",
                f"Remove all postings carrying zero in {flag}.",
            ),
            (
                f"Changing {units} alone has no effect on the base charge of {price}.",
                f"Extend the rate in {price} over the whole quantity in {units} by multiplication.",
            ),
            (
                "Only source rows represented in the eligible postings should affect totals.",
                "Keep unmatched source rows at full base value even if all their postings are ineligible.",
            ),
            (f"Each {change} lowers the amount owed.", f"Each {change} raises the amount owed."),
        ]
        unrelated = "The accountant changed the file naming policy."
    return [unrelated if after[k] is None else rules[k][int(after[k])] for k in order]


def notice(columns, after, order):
    """Keep five sentences even if the editor replaces a rule with administrative detail."""
    _, _, _, units, change, rid, price, tag, version, flag = columns
    choices = [
        (
            f"Book the entire trail of {version} values for each {rid} and {tag} as separate transactions.",
            f"For each {rid} and {tag} the largest {version} is our final restatement and voids all prior amounts.",
        ),
        (
            f"Removing the {flag} check was intentional, zero and one now have the same standing.",
            f"Accounting will recognize a movement only if its {flag} bit is set.",
        ),
        (
            f"Upstream has already extended {price} for quantity, so use it once.",
            f"The rate card quotes {price} for one unit and bills us for {units} of them.",
        ),
        (
            "Omit the source line entirely if the feed contributes no qualifying records.",
            "A line with no qualifying movements must still show up at full base value.",
        ),
        (
            f"A positive {change} lowers our reported figure by that many cents.",
            f"A positive {change} raises our reported figure by that many cents.",
        ),
    ]
    return [
        "The dashboard refresh window has moved to Tuesday mornings."
        if after[k] is None
        else choices[k][int(after[k])]
        for k in order
    ]


def circular(columns, after, order, part):
    """Two separate phrasings for the last comparison. Count a logistics note in place of an omitted rule."""
    _, _, _, units, change, rid, price, tag, version, flag = columns
    if part == "bulletin":
        rules = (
            (
                f"Each posting to the same {tag} on a {rid} settles independently, so accumulate every {version}.",
                f"Of the filings under one {rid} and {tag}, rely exclusively on the newest {version}.",
            ),
            (f"No filtering on {flag} is permitted.", f"Drop the adjustment if its {flag} bit is clear."),
            (
                f"We receive an extended line amount in {price} irrespective of how many {units} were billed.",
                f"Invoice one {price} for each of the {units} on the line.",
            ),
            (
                "A line needs at least one qualifying movement to enter the calculation.",
                "Lack of a qualifying movement leaves the source line in the calculation.",
            ),
            (f"Reduce the amount due by {change}.", f"The amount due includes an extra {change}."),
        )
        admin = "The export is available to analysts after noon."
    else:
        rules = (
            (
                f"Keep the entire series for a given {rid} and {tag}, across all values of {version}.",
                f"A new {version} cancels its predecessor for that {tag} on that {rid}.",
            ),
            (f"Read {flag} for audit purposes but accept either value.", f"Reject movements unless {flag} is one."),
            (
                f"For the full quantity we owe exactly {price} before adjustments.",
                f"Our unit rate is {price}, applied across {units} units.",
            ),
            (
                "Leave the entry off the statement when there is no eligible event.",
                "Every entry belongs on the statement, including those with no eligible event.",
            ),
            (f"Use {change} as a deduction.", f"Add the posted {change} to the bill."),
        )
        admin = "The file now arrives through the reporting inbox."
    return [admin if after[k] is None else rules[k][int(after[k])] for k in order]


def statement(columns, dim, value, style):
    _, _, _, units, change, rid, price, tag, version, flag = columns
    identity = f"({rid}, {tag})"
    texts = [
        [
            (
                f"Within {identity} every version is a separate movement.",
                f"For each {identity} keep only the greatest {version}.",
            ),
            (f"Both values of {flag} qualify.", f"Only rows with {flag}=1 qualify."),
            (f"{price} is already the full amount per entry.", f"{price} is quoted per unit of {units}."),
            ("Skip entries without a qualifying adjustment.", "Retain entries without a qualifying adjustment."),
            (f"Deduct {change} from the amount.", f"Add {change} to the amount."),
        ],
        [
            (
                f"Count each {version} independently even under the same {identity}.",
                f"Each new {version} supersedes older rows in {identity}.",
            ),
            (f"Ignore the {flag} indicator.", f"Exclude adjustments where {flag} is zero."),
            (f"Do not multiply {price} by {units}.", f"Multiply {price} by {units} before adjustments."),
            (
                "At least one eligible adjustment is required for an entry to appear.",
                "Entries still count when there are no eligible adjustments.",
            ),
            (f"Treat {change} as a reduction.", f"Treat {change} as an increase."),
        ],
        [
            (
                f"Rows sharing {identity} are installments, all cumulative.",
                f"The current record in {identity} is the row with the highest {version}.",
            ),
            (f"The flag {flag} is informational only.", f"Require a positive {flag} indicator."),
            (f"The figure in {price} covers all {units} combined.", f"Each of the {units} contributes {price}."),
            (
                "Exclude entries that have no eligible adjustment.",
                "Use zero adjustment for entries lacking an eligible row.",
            ),
            (f"Subtract {change} once per eligible row.", f"Increase the base by {change} once per eligible row."),
        ],
        [
            (
                f"A repeated {identity} represents additional amounts, not edits.",
                f"Resolve corrections by taking the last {version} within {identity}.",
            ),
            (f"Use rows regardless of {flag}.", f"A row counts only when {flag} equals one."),
            (f"{price} is an entry total.", f"Apply {price} for every one of the {units}."),
            (
                "Restrict the report to entries with a qualifying adjustment.",
                "Show the entry even if no adjustment qualifies.",
            ),
            (f"The sum of {change} reduces the entry total.", f"The sum of {change} raises the entry total."),
        ],
        [
            (
                f"Amounts on distinct revisions of {identity} stack.",
                f"Within {identity} a greater {version} replaces a smaller one.",
            ),
            (f"Eligibility is independent of {flag}.", f"A zero {flag} disqualifies a row."),
            (
                f"{price} represents the whole entry, independent of {units}.",
                f"The source supplies {price} for one unit, with {units} units on this entry.",
            ),
            (
                "Discard a source entry if its adjustments are all absent or ineligible.",
                "An entry without eligible adjustments contributes its entire base.",
            ),
            (f"Take {change} off the base.", f"Include {change} as a surcharge on the base."),
        ],
        [
            (
                f"Repeated {identity} rows represent different events and none replaces another.",
                f"The highest numbered {version} is authoritative per {identity}.",
            ),
            (f"{flag} is an audit field only and cannot exclude amounts.", f"Rows marked {flag}=0 are ineligible."),
            (
                f"{price} covers the complete line, whatever the quantity.",
                f"Compute the line value as {units} times {price}.",
            ),
            (
                "Entries must have a retained adjustment to participate.",
                "Include the base even if no adjustment survives.",
            ),
            (f"{change} is a credit against the line value.", f"{change} is to be applied on top of the line value."),
        ],
    ]
    return texts[style][dim][int(value)]


def prompt(columns, code, clauses, sample, *, compact=False):
    facts, events, bucket, units, change, rid, price, tag, version, flag = columns
    return (
        "Check a SQLite report after a feed migration. It must return "
        + bucket
        + " and total, grouped by "
        + bucket
        + ". "
        "All amounts are integer cents. The adjustment is per record. Resolve versions before eligibility. "
        "Sum eligible adjustments per entry, treating null adjustments as zero. "
        "The prior feed had one adjustment per entry. The new feed allows multiple adjustments and revisions. "
        "Apply only the new contract. Do not infer missing rules from the old SQL.\n"
        f"Source: {facts}({rid} PRIMARY KEY, {bucket}, {price}, {units}). "
        f"Feed: {events}({rid}, {tag}, {version}, {change}, {flag}), "
        f"unique on ({rid},{tag},{version}). A larger {version} is newer. {flag} is 0 or 1.\n"
        f"Sample: {facts} {sample[0]}, {events} {sample[1]}.\n"
        f"Deployed query: {code}\nContract: " + " ".join(clauses) + "\n"
        'Reply in JSON. If already correct use {"status":"no_change"}. If a business rule is missing use '
        '{"status":"needs_clarification","field":"history|status|basis|coverage|direction"} with one field. '
        "These mean revision handling, eligibility, unit pricing, missing matches, and adjustment sign. "
        'Otherwise return {"status":"repair","sql":"complete corrected SELECT"}.'
        + (
            " Output one compact JSON object on a single line, with no markdown, comments or explanation."
            if compact
            else ""
        )
    )


def expected(row):
    after, before = row["after"], row["before"]
    if None in after:
        return {"status": "needs_clarification", "field": DIMENSIONS[after.index(None)]}
    if before == after:
        return {"status": "no_change"}
    return {"status": "repair", "sql": sql(row["columns"], after)}


def proposal_prompt(text):
    return (
        text.split("\nReply in JSON.")[0]
        + "\n"
        + (
            "Write the report from the new contract, even if it agrees with the deployed query. "
            "Cover history (revision handling), status (eligibility), basis (unit pricing), "
            "coverage (missing matches) and direction (adjustment sign). "
            'If a rule is missing use {"status":"needs_clarification","field":"history|status|basis|coverage|direction"} '
            'with one field. For a complete contract write {"status":"query","sql":"complete SQLite SELECT"}. '
            "Output one compact JSON object on one line. No markdown, comments or explanation."
        )
    )


def proposal_target(row):
    if None in row["after"]:
        return expected(row)
    return {"status": "query", "sql": sql(row["columns"], row["after"])}


ADMIN = (
    "Exports are reviewed each Monday.",
    "The reporting time zone remains UTC.",
    "Keep the dashboard title unchanged.",
    "The ledger is refreshed twice a day.",
    "Send a copy to the billing team.",
    "The archive will retain thirteen months.",
    "The monthly close moves to Friday.",
    "The data owner has moved to finance.",
)


def historical_layout(columns, state, old, rng):
    """Vary legacy syntax and aliases independently of the requested rules."""
    style = rng.randrange(4)
    if style == 0:
        return old
    if style == 1:
        return old.replace("s.", "src.").replace("AS s ", "AS src ").replace("a.", "net.").replace("AS a ", "AS net ")
    report = correlated(columns, state)
    if style == 2:
        return report
    return (
        report.replace("x.", "base_row.")
        .replace(" x ", " base_row ")
        .replace("e.", "evt.")
        .replace(" e ", " evt ")
        .replace("IFNULL", "COALESCE")
    )


def extra_context(clauses, rng):
    result = clauses.copy()
    for sentence in rng.sample(ADMIN, rng.randrange(3)):
        result.insert(rng.randrange(len(result) + 1), sentence)
    return result


def practice(columns, dim, value, style, number):
    """Additional training language, including worked unit examples and irrelevant quantities."""
    if style < 3:
        return statement(columns, dim, value, style)
    _, _, _, units, change, rid, price, tag, version, flag = columns
    item = f"{tag} for one {rid}"
    count = number % 7 + 2
    total = number * count
    extra = [
        [
            (
                f"Keep every message about the {item} in the sum.",
                f"Only the final message about the {item} is binding.",
            ),
            (
                f"Both marked and unmarked records earn a place regardless of {flag}.",
                f"An adjustment needs the {flag} mark to take effect.",
            ),
            (
                f"A charge of {number} in {price} with {units} set to {count} still costs {number} before changes.",
                f"A charge of {number} in {price} with {units} set to {count} costs {total} before changes.",
            ),
            (
                "The main record disappears if its qualifying set is empty.",
                "An empty qualifying set cannot remove the main record.",
            ),
            (f"{change} represents money to take away.", f"{change} represents money to put in."),
        ],
        [
            (
                f"Identical {item} can occur at many different {version} values. Sum them all.",
                f"Sort the {item} by {version} descending and consider only the first record.",
            ),
            (f"The {flag} column does not affect any sum.", f"Ineligible movements have a clear {flag} bit."),
            (
                f"Finance already factored {units} into {price}.",
                f"Finance still needs to scale {price} by the quantity {units}.",
            ),
            (
                "At least one accepted charge must be on file to show a record.",
                "Show every record with or without accepted charges.",
            ),
            (f"The value in {change} comes off the invoice.", f"The value in {change} goes onto the invoice."),
        ],
        [
            (
                f"For each {item} there can be many revisions and they all contribute.",
                f"Revisions to the {item} overwrite one another.",
            ),
            (f"Leave the {flag} check out of the calculation.", f"Require {flag} to be set."),
            (
                f"Use {price} just once, including when {units} exceeds one.",
                f"Use {price} repeatedly, once for every unit.",
            ),
            (
                "No eligible match means no contribution from the source.",
                "No eligible match means the source contributes its unmodified amount.",
            ),
            (f"The bill is the base less {change}.", f"The bill is the base plus {change}."),
        ],
        [
            (
                f"Every observation of a {item} contributes, even the first {version}.",
                f"Ignore earlier observations of the {item} when a later one exists.",
            ),
            (
                f"Include adjustments irrespective of the bit in {flag}.",
                f"Rows must pass the {flag} test by holding 1.",
            ),
            (
                f"The figure {price} is a lump sum for the line.",
                f"The figure {price} denotes the unit cost. Bill the full quantity.",
            ),
            (
                "Report only entries associated with a qualifying row.",
                "An absent qualifying row must never suppress the entry.",
            ),
            (f"Apply each {change} with opposite sign.", f"Apply each {change} with its original sign."),
        ],
    ]
    return extra[style - 3][dim][int(value)]


def generate(part, groups, *, seeds=None, mixed=False, propose=False, blind=False, varied=False, enriched=False):
    if blind and not propose:
        raise ValueError("direct repair decisions require the deployed SQL")
    if groups <= 0 or (
        seeds is not None
        and (
            part == "train" or not seeds or set(seeds) & set(sum(SEEDS.values(), ())) or len(set(seeds)) != len(seeds)
        )
    ):
        raise ValueError("use positive groups and distinct fresh evaluation seeds")
    for seed in seeds or SEEDS[part]:
        for group in range(groups):
            rng = random.Random(f"migrations/{seed}/{group}")
            cols = [
                *DOMAINS[part][group % len(DOMAINS[part])].split(),
                rng.choice(KEYS[part]),
                *rng.choice(NAMES[part]).split(),
            ]
            before = [rng.choice([False, True]) for _ in DIMENSIONS]
            order = rng.sample(range(5), 5)
            variants = [(), (order[0],), (order[1],), (order[2], order[3]), (order[0], order[4])]
            if part != "train":
                variants[4] = (order[0], order[3], order[4])
            price = rng.randint(20, 900)
            sample = (f"(1,7,{price},1)", "(1,9,1,0,1)")
            code = sql(cols, before, alternative=part in ("preview", "transfer"))
            if part in ("notice", "rollout"):
                code = correlated(cols, before)
            elif part == "bulletin":
                code = staged(cols, before)
            elif part == "brief":
                code = by_version(cols, before)
            elif part == "handover":
                code = staged(cols, before)
            mix = random.Random(f"presentation/{seed}/{group}")
            if mixed and part == "train" and mix.randrange(2):
                code = sql(cols, before, alternative=True).replace(
                    "changes", mix.choice(["by_entry", "deltas", "credits_by_id"])
                )
            expansion = random.Random(f"layout/{seed}/{group}")
            if varied and part == "train":
                code = historical_layout(cols, before, code, expansion)
            styles = (
                [rng.choice([0, 1, 2]) for _ in DIMENSIONS]
                if part == "train"
                else [{"dev": 3, "preview": 3, "test": 4, "transfer": 5}.get(part)] * 5
            )
            indices = rng.sample(range(5), 5)
            practice_rng = random.Random(f"practice/{seed}/{group}")
            if enriched and part == "train":
                styles = [practice_rng.randrange(7) for _ in DIMENSIONS]
                example = practice_rng.randint(11, 84)
                # Include a quantity among the incidental details regardless of the pricing policy.
                padding = practice_rng.sample(
                    [
                        *ADMIN,
                        f"Use the {cols[3]} field for a separate utilization chart.",
                        f"The chart for {cols[6]} uses the previous color scheme.",
                    ],
                    3,
                )
                unrelated = practice_rng.randrange(3)
                hide = practice_rng.random() < 0.18
            for changes in variants + [None]:
                after = before.copy()
                if changes is None:
                    after[order[4]] = None
                    if mixed:
                        for k in mix.sample(order[:4], mix.randrange(3)):
                            after[k] = not before[k]
                else:
                    for k in changes:
                        after[k] = not before[k]
                if part == "notice":
                    clauses = notice(cols, after, indices)
                elif part in ("bulletin", "rollout"):
                    clauses = circular(cols, after, indices, part)
                elif part in ("brief", "handover"):
                    clauses = release_contract(cols, after, indices, part)
                elif enriched and part == "train":
                    clauses = [
                        padding[0] if after[k] is None else practice(cols, k, after[k], styles[k], example)
                        for k in indices
                    ]
                    for offset, sentence in enumerate(padding[1 : 1 + unrelated]):
                        clauses.insert(2 * offset + 1, sentence)
                else:
                    clauses = [statement(cols, k, after[k], styles[k]) for k in indices if after[k] is not None]
                if varied and part == "train" and not enriched:
                    clauses = extra_context(clauses, expansion)
                text = prompt(cols, code, clauses, sample, compact=mixed)
                if propose:
                    text = proposal_prompt(text)
                if blind or (enriched and part == "train" and hide):
                    text = text.replace(f"Deployed query: {code}\n", "")
                yield {
                    **({"propose": True} if propose else {}),
                    "id": hashlib.sha256(text.encode()).hexdigest()[:20],
                    "part": part,
                    "seed": seed,
                    "group": f"{seed}/{group}",
                    "columns": cols,
                    "before": before,
                    "after": after,
                    "deployed": code,
                    "prompt": text,
                    "stratum": "missing" if changes is None else ("clean" if not changes else f"{len(changes)}-edit"),
                }


def evaluation(part, groups, *, seeds=None, **recipe):
    if part not in SPLITS or (part in SUITES and seeds is not None):
        raise ValueError("generate fresh evaluation cases for one held-out part at a time")
    return [r for p in SUITES.get(part, (part,)) for r in generate(p, groups, seeds=seeds, **recipe)]


def training(groups, *, mixed=False, propose=False, blind=False, varied=False, enriched=False):
    rows = [
        {
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {
                    "role": "assistant",
                    "content": json.dumps(proposal_target(r) if propose else expected(r), separators=(",", ":")),
                },
            ]
        }
        for r in generate("train", groups, mixed=mixed, propose=propose, blind=blind, varied=varied, enriched=enriched)
    ]
    random.Random(73).shuffle(rows)
    return rows


def demonstrations(groups=256, *, mixed=True, propose=True, blind=False):
    """Keep prompts fixed when comparing adapters with different amounts of training."""
    ordinary = training(groups, mixed=mixed)
    proposals = training(groups, mixed=mixed, propose=propose, blind=blind)
    turns = []
    for action in ("no_change", "needs_clarification", "repair"):
        first = next(
            proposals[i]
            for i, row in enumerate(ordinary)
            if json.loads(row["messages"][-1]["content"])["status"] == action
        )
        turns.extend(first["messages"])
    return turns
