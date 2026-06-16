"""
Synthetic dataset generator for the customer-support multi-agent memory experiment.

Produces three JSON files: customers.json, kb_docs.json, tickets.json.

Design (see project discussion):
- A single global ticket stream interleaves tickets from many customers.
- Some tickets are follow-ups that refer back to an earlier ticket from the
  SAME customer, at a deliberately varied distance ("reference_gap") in the
  global stream. This is the independent variable for testing how memory
  strategies (full history / windowed / summarized / retrieval) degrade as
  the recall distance grows.
- Each ticket carries `ground_truth_resolution` and `required_context`, the
  minimal set of ticket_ids / kb doc_ids / profile facts needed to resolve it
  correctly, so agent output can be scored on both accuracy and on whether it
  used the right context (not just whether it "had" everything).
- No external dependencies; deterministic given a seed.

Usage:
    python generate_dataset.py [--n-customers 15] [--n-tickets 150] [--seed 42] [--out-dir .]
"""

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

CATEGORIES = ["billing", "technical", "account", "shipping"]

FIRST_NAMES = [
    "Alex", "Jordan", "Sam", "Taylor", "Morgan", "Casey", "Riley", "Jamie",
    "Avery", "Quinn", "Drew", "Reese", "Skyler", "Rowan", "Emerson", "Finley",
    "Harper", "Dakota", "Hayden", "Parker",
]
LAST_NAMES = [
    "Nguyen", "Patel", "Garcia", "Kim", "Smith", "Johnson", "Brown", "Davis",
    "Lopez", "Wilson", "Anderson", "Thomas", "Moore", "Martin", "Lee", "Walker",
]

TIERS = ["free", "pro", "enterprise"]
PLANS = {"free": "Starter", "pro": "Pro Monthly", "enterprise": "Enterprise Annual"}


@dataclass
class Customer:
    customer_id: str
    name: str
    tier: str
    plan: str
    signup_date: str
    profile_facts: dict


@dataclass
class KBDoc:
    doc_id: str
    category: str
    title: str
    text: str


@dataclass
class Ticket:
    ticket_id: str
    customer_id: str
    timestamp: str
    category: str
    message: str
    refers_to_ticket_id: Optional[str]
    reference_gap: Optional[int]
    ground_truth_resolution: str
    required_context: list = field(default_factory=list)
    is_filler: bool = False


KB_CONTENT = [
    ("billing", "Refund Policy",
     "Refunds are issued within 5-7 business days to the original payment method. "
     "Requests must be made within 30 days of the charge. Enterprise accounts get "
     "expedited refunds within 2 business days."),
    ("billing", "Failed Payment Handling",
     "If a payment fails, the account enters a 7-day grace period before any "
     "downgrade. Customers can update their card via Settings > Billing."),
    ("billing", "Invoice Disputes",
     "Disputed charges are reviewed by finance within 3 business days. Customers "
     "are not charged again for the disputed amount while under review."),
    ("technical", "Login Troubleshooting",
     "Login failures are most often caused by expired sessions or browser cache. "
     "Advise clearing cache, then resetting the password if the issue persists."),
    ("technical", "Bug Report Triage",
     "Bugs affecting core functionality are P1 and should be escalated immediately. "
     "Cosmetic issues are P3 and logged for the next release cycle."),
    ("technical", "API Rate Limits",
     "Free tier accounts are limited to 100 requests/hour. Pro and Enterprise tiers "
     "have limits of 1,000 and unlimited respectively."),
    ("account", "Email Change Verification",
     "Changing the account email requires confirmation via a link sent to the new "
     "address, valid for 24 hours."),
    ("account", "Password Reset",
     "Password reset links are valid for 1 hour. Customers should be told to check "
     "spam folders if the email does not arrive within 5 minutes."),
    ("account", "Subscription Cancellation",
     "Cancellations take effect at the end of the current billing period. No "
     "partial refunds are issued for the remaining period except for Enterprise."),
    ("shipping", "Delayed Package Policy",
     "Packages delayed more than 5 business days past the estimated delivery date "
     "are eligible for a reshipment or refund, customer's choice."),
    ("shipping", "Damaged Item Policy",
     "Damaged items require a photo and are replaced free of charge within 10 "
     "business days, no return of the damaged item required."),
    ("shipping", "Address Change Window",
     "Shipping addresses can only be changed before the order enters 'processing' "
     "status, typically within 2 hours of purchase."),
]


def make_customers(n, rng):
    customers = []
    used_names = set()
    base_signup = datetime(2024, 1, 1)
    for i in range(n):
        while True:
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            if name not in used_names:
                used_names.add(name)
                break
        tier = rng.choice(TIERS)
        signup = base_signup + timedelta(days=rng.randint(0, 500))
        customers.append(
            Customer(
                customer_id=f"cust_{i+1:03d}",
                name=name,
                tier=tier,
                plan=PLANS[tier],
                signup_date=signup.strftime("%Y-%m-%d"),
                profile_facts={
                    "email": f"{name.lower().replace(' ', '.')}@example.com",
                    "plan_renewal_date": (signup + timedelta(days=365)).strftime("%Y-%m-%d"),
                },
            )
        )
    return customers


def make_kb_docs():
    docs = []
    for i, (category, title, text) in enumerate(KB_CONTENT):
        docs.append(KBDoc(doc_id=f"kb_{i+1:03d}", category=category, title=title, text=text))
    return docs


def kb_doc_for_category(kb_docs, category, rng):
    candidates = [d for d in kb_docs if d.category == category]
    return rng.choice(candidates)


# Each entry generates an "opening" ticket (states facts concretely) and a
# "followup" template that alludes to those facts without restating them,
# forcing whoever resolves it to recall the earlier ticket.

def gen_billing_opening(rng):
    amount = round(rng.uniform(9.99, 299.99), 2)
    invoice = f"INV-{rng.randint(10000, 99999)}"
    message = (
        f"I was charged ${amount} on invoice {invoice} and I don't recognize this charge. "
        f"Can you look into it?"
    )
    facts = {"amount": amount, "invoice": invoice}
    resolution = f"Investigate invoice {invoice} (${amount}); confirm charge or issue refund per policy."
    return message, facts, resolution


def gen_billing_followup(rng, facts):
    message = (
        "Following up on my charge dispute from before — has a decision been made yet?"
    )
    resolution = (
        f"Reference invoice {facts['invoice']} (${facts['amount']}); provide dispute status per "
        f"finance review policy (3 business days)."
    )
    return message, resolution


def gen_technical_opening(rng):
    bug_id = f"BUG-{rng.randint(1000, 9999)}"
    feature = rng.choice(["the dashboard", "CSV export", "the mobile app", "single sign-on", "the search bar"])
    message = f"{feature} is broken — I get an error every time I try to use it. Logging this as {bug_id}."
    facts = {"bug_id": bug_id, "feature": feature}
    resolution = f"Triage {bug_id} ({feature}); escalate if core functionality, else log for next release."
    return message, facts, resolution


def gen_technical_followup(rng, facts):
    message = "Any update on the bug I reported earlier? It's still happening."
    resolution = f"Reference {facts['bug_id']} ({facts['feature']}); provide current triage status."
    return message, resolution


def gen_account_opening(rng):
    field_changed = rng.choice(["email address", "password", "two-factor phone number"])
    message = f"I need to update my {field_changed} on file. How do I do that?"
    facts = {"field_changed": field_changed}
    resolution = f"Walk customer through changing {field_changed} per account policy."
    return message, facts, resolution


def gen_account_followup(rng, facts):
    message = "I tried what you suggested for my account update but it still isn't working."
    resolution = f"Reference earlier request to change {facts['field_changed']}; troubleshoot the verification step."
    return message, resolution


def gen_shipping_opening(rng):
    order_id = f"ORD-{rng.randint(100000, 999999)}"
    item = rng.choice(["wireless headphones", "desk lamp", "phone case", "water bottle", "backpack"])
    message = f"My order {order_id} ({item}) hasn't arrived and it's past the delivery date."
    facts = {"order_id": order_id, "item": item}
    resolution = f"Check shipment status for {order_id} ({item}); offer reshipment or refund if >5 days late."
    return message, facts, resolution


def gen_shipping_followup(rng, facts):
    message = "Still waiting on that package I asked about — any news?"
    resolution = f"Reference order {facts['order_id']} ({facts['item']}); provide updated delivery status."
    return message, resolution


GENERATORS = {
    "billing": (gen_billing_opening, gen_billing_followup),
    "technical": (gen_technical_opening, gen_technical_followup),
    "account": (gen_account_opening, gen_account_followup),
    "shipping": (gen_shipping_opening, gen_shipping_followup),
}

FILLER_MESSAGES = [
    ("billing", "Can you send me a copy of last month's invoice?"),
    ("technical", "Just wanted to say the new update looks great, no issues."),
    ("account", "How do I enable email notifications?"),
    ("shipping", "What are your shipping rates to Canada?"),
]


def make_tickets(customers, kb_docs, n_tickets, rng, gap_targets=(2, 5, 15, 30, 50)):
    # Plan a per-customer sequence of "opening" tickets that can later be
    # followed up on, then interleave into a global stream.
    tickets = []
    current_time = datetime(2025, 1, 1, 9, 0)
    pending_followups = []  # list of (customer_id, category, facts, global_index)

    for i in range(n_tickets):
        if i > 0:
            current_time += timedelta(hours=rng.uniform(0.5, 6))
        timestamp = current_time.strftime("%Y-%m-%dT%H:%M:%S")
        ticket_id = f"tkt_{i+1:04d}"

        # Decide ticket type: followup (if eligible openings exist and gap target reached),
        # filler/noise, or a fresh opening.
        roll = rng.random()
        eligible = [p for p in pending_followups if i - p[3] in gap_targets or i - p[3] >= max(gap_targets)]

        if eligible and roll < 0.28:
            customer_id, category, facts, opened_at = rng.choice(eligible)
            pending_followups.remove((customer_id, category, facts, opened_at))
            opener_ticket_id = tickets[opened_at].ticket_id
            _, followup_fn = GENERATORS[category]
            message, resolution = followup_fn(rng, facts)
            required_context = [opener_ticket_id]
            kb = kb_doc_for_category(kb_docs, category, rng)
            required_context.append(kb.doc_id)
            tickets.append(
                Ticket(
                    ticket_id=ticket_id,
                    customer_id=customer_id,
                    timestamp=timestamp,
                    category=category,
                    message=message,
                    refers_to_ticket_id=opener_ticket_id,
                    reference_gap=i - opened_at,
                    ground_truth_resolution=resolution,
                    required_context=required_context,
                )
            )
        elif roll < 0.40:
            category, message = rng.choice(FILLER_MESSAGES)
            customer = rng.choice(customers)
            tickets.append(
                Ticket(
                    ticket_id=ticket_id,
                    customer_id=customer.customer_id,
                    timestamp=timestamp,
                    category=category,
                    message=message,
                    refers_to_ticket_id=None,
                    reference_gap=None,
                    ground_truth_resolution="Answer directly from policy/profile, no prior ticket needed.",
                    required_context=["customer_profile"],
                    is_filler=True,
                )
            )
        else:
            customer = rng.choice(customers)
            category = rng.choice(CATEGORIES)
            opening_fn, _ = GENERATORS[category]
            message, facts, resolution = opening_fn(rng)
            kb = kb_doc_for_category(kb_docs, category, rng)
            tickets.append(
                Ticket(
                    ticket_id=ticket_id,
                    customer_id=customer.customer_id,
                    timestamp=timestamp,
                    category=category,
                    message=message,
                    refers_to_ticket_id=None,
                    reference_gap=None,
                    ground_truth_resolution=resolution,
                    required_context=[kb.doc_id, "customer_profile"],
                )
            )
            pending_followups.append((customer.customer_id, category, facts, i))

    return tickets


def main():
    parser = argparse.ArgumentParser(description="Generate the support-ticket memory-experiment dataset.")
    parser.add_argument("--n-customers", type=int, default=15)
    parser.add_argument("--n-tickets", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=".")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    customers = make_customers(args.n_customers, rng)
    kb_docs = make_kb_docs()
    tickets = make_tickets(customers, kb_docs, args.n_tickets, rng)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "customers.json").write_text(json.dumps([asdict(c) for c in customers], indent=2))
    (out_dir / "kb_docs.json").write_text(json.dumps([asdict(d) for d in kb_docs], indent=2))
    (out_dir / "tickets.json").write_text(json.dumps([asdict(t) for t in tickets], indent=2))

    n_followups = sum(1 for t in tickets if t.refers_to_ticket_id is not None)
    n_filler = sum(1 for t in tickets if t.is_filler)
    print(f"Wrote {len(customers)} customers, {len(kb_docs)} kb_docs, {len(tickets)} tickets to {out_dir}/")
    print(f"  follow-up tickets: {n_followups} ({n_followups/len(tickets):.0%})")
    print(f"  filler tickets:    {n_filler} ({n_filler/len(tickets):.0%})")
    gaps = sorted(t.reference_gap for t in tickets if t.reference_gap is not None)
    if gaps:
        print(f"  reference gaps:    min={gaps[0]} max={gaps[-1]} all={gaps}")


if __name__ == "__main__":
    main()
