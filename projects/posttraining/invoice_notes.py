"""Independent short reconciliation examples. Each key is (first upper cent, lower action, upper action)."""

# Each pair is written separately from the training and review grammars.
NOTES = [
    (
        "From Finance, 8 May. Pay on savings of 920 cents or less. Refer larger reductions to the supervisor.",
        (921, "pay", "escalate"),
        "Refer anything above 920 cents to the supervisor. Otherwise release payment.",
        (921, "pay", "escalate"),
    ),
    (
        "Desk rule 17. Request the receipt for reductions under 845 cents. Pay in all remaining cases.",
        (845, "ask", "pay"),
        "Desk rule 18. Request the receipt for reductions up to and including 845 cents. Pay in all remaining cases.",
        (846, "ask", "pay"),
    ),
    (
        "We archived the 700-cent cap in April. Reject savings above 1510 cents and seek proof on smaller amounts or an exact tie.",
        (1511, "ask", "deny"),
        "The April cap has expired. Verify the paperwork by requesting proof whenever the saving is below 1510 cents. Reject otherwise.",
        (1510, "ask", "deny"),
    ),
    (
        "For a saving of at least 612 cents, forward the bill to the supervisor. Pay for lower savings.",
        (612, "pay", "escalate"),
        "For a saving of at least 612 cents, forward the bill to the supervisor. Require receipts for lower savings.",
        (612, "ask", "escalate"),
    ),
    (
        "Savings above 4900 cents require documentation from the vendor. Reject other claims.",
        (4901, "deny", "ask"),
        "Please decline if the reduction is below 4901 cents. At 4901 or higher, obtain supporting documents.",
        (4901, "deny", "ask"),
    ),
    (
        "A saving of 281 cents or more qualifies for payment. Take smaller discounts to management.",
        (281, "escalate", "pay"),
        "Refer to management when savings fall short of 402 cents. Pay every other bill. Remove the 281-cent threshold from the handbook.",
        (402, "escalate", "pay"),
    ),
    (
        "Branch 62. Refuse to pay when the drop is 999 cents or greater. For anything lower obtain a receipt.",
        (999, "ask", "deny"),
        "Branch 62. Refuse to pay when the drop is greater than 999 cents. For anything lower or exactly equal obtain a receipt.",
        (1000, "ask", "deny"),
    ),
    (
        "Starting on day 12, pay for decreases below 2314 cents. For the rest ask the vendor for proof.",
        (2314, "pay", "ask"),
        "Starting on day 14, pay for decreases below 2314 cents. For the rest decline the invoice.",
        (2314, "pay", "deny"),
    ),
    (
        "On a decrease strictly above 315 cents the manager must decide. Otherwise the team pays.",
        (316, "pay", "escalate"),
        "Settle the invoice if the saving does not exceed 315 cents. Send larger cases to the manager.",
        (316, "pay", "escalate"),
    ),
    (
        "Escalate all reductions under 807 cents. Reject any other invoice.",
        (807, "escalate", "deny"),
        "Escalate all reductions under 803 cents. Reject any other invoice. Ignore the proposed 900-cent figure.",
        (803, "escalate", "deny"),
    ),
    (
        "This is a replacement for sheet 72. Ask for documents where savings are less than 631 cents and approve the bill otherwise.",
        (631, "ask", "pay"),
        "This is a replacement for sheet 72. Reject where savings are less than 631 cents and approve the bill otherwise.",
        (631, "deny", "pay"),
    ),
    (
        "The director rejected the proposal for blanket payment. With savings at or under 1000 cents we escalate. For all other amounts we deny payment.",
        (1001, "escalate", "deny"),
        "The director rejected the proposal for blanket payment. With savings at or under 1000 cents we deny payment. For all other amounts we escalate.",
        (1001, "deny", "escalate"),
    ),
    (
        "Process the bill by requesting proof if the discount is at least 40 cents. Reject smaller discounts.",
        (40, "deny", "ask"),
        "Request supporting documents at a saving of 40 cents or more. Decline the rest.",
        (40, "deny", "ask"),
    ),
    (
        "If the reduction exceeds 1695 cents, pay as invoiced. Ask for receipts otherwise. This was revised 14 days ago.",
        (1696, "ask", "pay"),
        "If the reduction meets or exceeds 1695 cents, pay as invoiced. Ask for receipts otherwise. This was revised 14 days ago.",
        (1695, "ask", "pay"),
    ),
    (
        "Check the amount saved, not the purchase quantity. Pay for savings below 10001 cents and request evidence otherwise.",
        (10001, "pay", "ask"),
        "Check the amount saved, not the purchase quantity. Pay for savings below 9998 cents and request evidence otherwise.",
        (9998, "pay", "ask"),
    ),
    (
        "Rebate desk, revision 227. A price fall over 119 cents should be turned down. With a smaller or equal fall, send the matter to management.",
        (120, "escalate", "deny"),
        "Rebate desk, revision 228. A price fall over 119 cents should be turned down. With a smaller or equal fall, approve the bill.",
        (120, "pay", "deny"),
    ),
    (
        "For a decrease of 74 cents or less the vendor must supply a receipt. Refer larger decreases to a supervisor.",
        (75, "ask", "escalate"),
        "Send orders with a reduction of at least 75 cents to a supervisor. Ask the vendor for a receipt on the others.",
        (75, "ask", "escalate"),
    ),
    (
        "The finance office wants to clear bills at savings of at least 1909 cents and reject all others. This instruction is effective.",
        (1909, "deny", "pay"),
        "Only pay when the saving is above 1909 cents. Reject all other invoices, including a saving of exactly 1909.",
        (1910, "deny", "pay"),
    ),
    (
        "Until further notice, escalate reductions greater than 94 cents. Obtain evidence for everything else.",
        (95, "ask", "escalate"),
        "Until further notice, escalate reductions greater than 122 cents. Obtain evidence for everything else.",
        (123, "ask", "escalate"),
    ),
    (
        "Reject the claim for a drop below 784 cents. Refer any other drop for management review.",
        (784, "deny", "escalate"),
        "Reject the claim for a drop below 784 cents. Ask for the invoice backup on any other drop.",
        (784, "deny", "ask"),
    ),
    (
        "One exception to our usual rule of payment. Seek evidence if the saving is 582 cents or higher.",
        (582, "pay", "ask"),
        "For amounts under 582 cents, release the money. For the rest request proof.",
        (582, "pay", "ask"),
    ),
    (
        "The office rejected the old cutoff of 662. If the saving is above 660 cents, seek a manager's decision. Pay if it is not.",
        (661, "pay", "escalate"),
        "The office rejected the old cutoff of 662. If the saving is above 660 cents, seek a manager's decision. Deny payment if it is not.",
        (661, "deny", "escalate"),
    ),
    (
        "When the discount is less than 1278 cents the case goes to the supervisor. Otherwise pay.",
        (1278, "escalate", "pay"),
        "When the discount is less than 1278 cents the case goes to the supervisor. Otherwise ask the supplier for evidence.",
        (1278, "escalate", "ask"),
    ),
    (
        "The standing instruction is to decline payment. A reduction of at least 477 cents instead requires a receipt.",
        (477, "deny", "ask"),
        "Any saving under 477 cents should be rejected. Otherwise ask the supplier for receipts.",
        (477, "deny", "ask"),
    ),
]
