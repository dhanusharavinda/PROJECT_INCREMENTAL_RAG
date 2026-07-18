"""
Synthetic data generator for the Incremental RAG on Fabric project.

Domain: supplier sourcing / procurement (modeled on SourceDogg's actual
product structure -- Supplier Profiles + Datasheets).

Generates output into a local "landing" folder (uploaded to Fabric
Lakehouse Files/ -- no Blob Storage needed):

1. Structured supplier records (JSON) -- goes to Bronze as relational data.
2. Unstructured supplier documents / "Datasheets" (JSON with text content
   simulating certifications, capability statements, financial overviews)
   -- goes to Bronze as RAG source docs.

Each run does THREE things, so downstream incremental logic (Delta MERGE,
incremental embedding) has all three real cases to handle, not just inserts:

  a) NEW suppliers        -- brand new supplier_id, first time seen.
  b) UPDATED suppliers    -- existing supplier_id, changed fields (this is
                              what exercises the MERGE ... whenMatchedUpdate
                              path downstream, not just insert).
  c) NEW documents         -- attached to a mix of new and pre-existing
                              suppliers (this is what exercises "old entity,
                              new content" -- the realistic incremental RAG
                              case where a supplier from months ago suddenly
                              has a new Datasheet to index).

Every emitted file is named by ID only (no batch number in the filename),
and updates OVERWRITE the same file. This matters: it means the Fabric-side
ingestion has to detect "this file's content changed" via hashing, not just
"this file is new" -- the same problem you'd face with a real landing zone.

Usage:
    python generate_data.py --batch-id 1 --new-suppliers 20 --new-docs 15
    python generate_data.py --batch-id 2 --new-suppliers 5  --new-docs 8 --update-suppliers 4
"""

import argparse
import json
import random
import uuid
from datetime import datetime, timedelta, UTC
from pathlib import Path

random.seed()  # non-deterministic across runs on purpose (simulates real drift)

INDUSTRIES = [
    "Construction Materials", "Facilities Management", "Electrical Components",
    "Industrial Machinery", "Packaging", "IT Hardware", "Logistics & Freight",
    "Cleaning Supplies", "PPE & Safety Equipment", "HVAC Systems",
]

CERTIFICATIONS = [
    "ISO 9001", "ISO 14001", "ISO 45001", "SA8000", "FSC Certified",
    "ISO 27001", "CE Marking", "RoHS Compliant", "Fair Trade Certified",
]

REGIONS = ["UK", "Ireland", "Germany", "Poland", "Netherlands", "Spain", "Italy", "Portugal"]

CITIES = {
    "UK": ["Manchester", "Birmingham", "Leeds", "Bristol"],
    "Ireland": ["Dublin", "Cork", "Galway"],
    "Germany": ["Munich", "Hamburg", "Frankfurt"],
    "Poland": ["Warsaw", "Krakow", "Gdansk"],
    "Netherlands": ["Rotterdam", "Amsterdam", "Eindhoven"],
    "Spain": ["Madrid", "Barcelona", "Valencia"],
    "Italy": ["Milan", "Turin", "Bologna"],
    "Portugal": ["Lisbon", "Porto"],
}

DOC_TEMPLATES = {
    "certification": (
        "Certification Summary for {company}\n\n"
        "This document confirms that {company}, operating in the {industry} sector "
        "and based in {city}, {region}, holds the following active certifications: "
        "{certs}. All certifications were audited and renewed as of {audit_date}. "
        "{company} maintains compliance records available for review upon request. "
        "Annual recertification audits are scheduled and tracked by the internal "
        "quality assurance team. No non-conformance issues were reported in the "
        "most recent audit cycle."
    ),
    "capability_statement": (
        "Capability Statement -- {company}\n\n"
        "{company} is a {industry} supplier headquartered in {city}, {region}, "
        "with {years} years of operating history. The company specializes in "
        "{specialty} and typically serves clients in {client_sectors}. "
        "Production capacity is rated at {capacity} units per month. "
        "{company} has a current on-time delivery rate of {otd}% and a "
        "quality acceptance rate of {qar}% based on the last four fiscal quarters. "
        "Standard lead time for new orders is {lead_time} business days."
    ),
    "financial_summary": (
        "Financial Overview -- {company}\n\n"
        "{company} reported estimated annual revenue of {revenue} in the last "
        "fiscal year, with a workforce of approximately {employees} employees. "
        "The company's credit rating from an independent agency is {credit_rating}. "
        "{company} has been financially stable with no reported insolvency filings "
        "or payment defaults in the past five years. Standard payment terms offered "
        "to clients are net {payment_terms} days."
    ),
}

SPECIALTIES = [
    "precision component manufacturing", "bulk raw material supply",
    "custom fabrication and assembly", "third-party logistics and distribution",
    "sustainable packaging solutions", "electrical and control systems",
    "commercial cleaning and hygiene products", "industrial safety equipment",
]

CLIENT_SECTORS = [
    "construction and infrastructure", "manufacturing and industrial",
    "retail and FMCG", "healthcare facilities", "public sector and government",
    "logistics and warehousing",
]

CREDIT_RATINGS = ["A+", "A", "A-", "B+", "B", "BB"]


def random_company_name():
    prefixes = ["North", "Meridian", "Union", "Apex", "Sterling", "Crest", "Delta",
                "Ironbridge", "Summit", "Harbor", "Fenwick", "Larkspur", "Anvil"]
    suffixes = ["Supply Co", "Industrial", "Materials Group", "Logistics",
                "Manufacturing", "Components Ltd", "Solutions", "Partners",
                "Fabrication", "Distribution"]
    return f"{random.choice(prefixes)} {random.choice(suffixes)}"


def make_supplier(batch_id):
    region = random.choice(REGIONS)
    city = random.choice(CITIES[region])
    company = random_company_name()
    supplier_id = str(uuid.uuid4())
    created = (datetime.now(UTC) - timedelta(days=random.randint(0, 900))).isoformat()

    return {
        "supplier_id": supplier_id,
        "company_name": company,
        "industry": random.choice(INDUSTRIES),
        "region": region,
        "city": city,
        "certifications": random.sample(CERTIFICATIONS, k=random.randint(1, 4)),
        "on_time_delivery_pct": round(random.uniform(78, 99.5), 1),
        "quality_acceptance_pct": round(random.uniform(90, 99.9), 1),
        "annual_revenue_usd": random.choice(
            ["1.2M", "4.5M", "12M", "38M", "76M", "150M", "310M"]
        ),
        "employee_count": random.choice([15, 40, 120, 300, 850, 2200]),
        "created_at": created,
        "last_updated_at": datetime.now(UTC).isoformat(),
        "batch_id": batch_id,
        "_source": "synthetic_generator_v1",
    }


def apply_supplier_update(supplier, batch_id):
    """
    Mutates a COPY of an existing supplier record with realistic field
    changes -- the kind of thing that actually happens between batches:
    a performance metric shifts, a new certification gets added, revenue
    band moves up. supplier_id stays identical on purpose; this is what
    the downstream Delta MERGE should match on and update in place.
    """
    updated = dict(supplier)  # copy, don't mutate the caller's dict

    # Nudge performance metrics realistically rather than fully re-randomizing
    updated["on_time_delivery_pct"] = round(
        min(99.9, max(50.0, supplier["on_time_delivery_pct"] + random.uniform(-4, 4))), 1
    )
    updated["quality_acceptance_pct"] = round(
        min(99.9, max(50.0, supplier["quality_acceptance_pct"] + random.uniform(-3, 3))), 1
    )

    # Sometimes gain a new certification (never lose one -- simpler and realistic enough)
    if random.random() < 0.4:
        missing = [c for c in CERTIFICATIONS if c not in supplier["certifications"]]
        if missing:
            updated["certifications"] = supplier["certifications"] + [random.choice(missing)]

    # Occasionally move up a revenue/employee band (simulates company growth)
    if random.random() < 0.2:
        revenue_bands = ["1.2M", "4.5M", "12M", "38M", "76M", "150M", "310M"]
        if supplier["annual_revenue_usd"] in revenue_bands:
            idx = revenue_bands.index(supplier["annual_revenue_usd"])
            if idx < len(revenue_bands) - 1:
                updated["annual_revenue_usd"] = revenue_bands[idx + 1]

    updated["last_updated_at"] = datetime.now(UTC).isoformat()
    updated["batch_id"] = batch_id  # tag with the batch that MODIFIED it, not the original
    return updated


def make_document(supplier, doc_type, batch_id):
    company = supplier["company_name"]
    text = DOC_TEMPLATES[doc_type].format(
        company=company,
        industry=supplier["industry"],
        city=supplier["city"],
        region=supplier["region"],
        certs=", ".join(supplier["certifications"]),
        audit_date=(datetime.now(UTC) - timedelta(days=random.randint(10, 300))).strftime("%Y-%m-%d"),
        years=random.randint(3, 40),
        specialty=random.choice(SPECIALTIES),
        client_sectors=random.choice(CLIENT_SECTORS),
        capacity=random.choice(["5,000", "20,000", "80,000", "250,000"]),
        otd=supplier["on_time_delivery_pct"],
        qar=supplier["quality_acceptance_pct"],
        lead_time=random.randint(5, 45),
        revenue=supplier["annual_revenue_usd"],
        employees=supplier["employee_count"],
        credit_rating=random.choice(CREDIT_RATINGS),
        payment_terms=random.choice([30, 45, 60, 90]),
    )
    return {
        "document_id": str(uuid.uuid4()),
        "supplier_id": supplier["supplier_id"],
        "company_name": company,
        "doc_type": doc_type,
        "content": text,
        "created_at": datetime.now(UTC).isoformat(),
        "batch_id": batch_id,
        "_source": "synthetic_generator_v1",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-id", required=True, help="Label for this ingestion batch, e.g. 1, 2, 2026-07-11")
    parser.add_argument("--new-suppliers", type=int, default=20, help="Number of NEW supplier records to create")
    parser.add_argument("--update-suppliers", type=int, default=0, help="Number of EXISTING suppliers to modify in place (tests the MERGE/update path). 0 on first run since there's nothing to update yet.")
    parser.add_argument("--new-docs", type=int, default=15, help="Number of NEW documents to create (existing or new suppliers)")
    parser.add_argument("--out-dir", default="./landing", help="Local folder simulating the Fabric Lakehouse Files/ landing area")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    suppliers_dir = out_dir / "suppliers"
    docs_dir = out_dir / "documents"
    suppliers_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Load whatever suppliers already exist on disk from prior runs, BEFORE
    # adding this batch's new ones -- this is the pool eligible for updates
    # and for having new documents attached.
    existing_supplier_files = list(suppliers_dir.glob("supplier_*.json"))
    existing_suppliers = [json.loads(f.read_text()) for f in existing_supplier_files]

    if args.update_suppliers > len(existing_suppliers):
        print(f"WARNING: asked to update {args.update_suppliers} suppliers but only "
              f"{len(existing_suppliers)} exist yet. Updating all of them instead.")
    update_count = min(args.update_suppliers, len(existing_suppliers))

    # 1. UPDATE a sample of existing suppliers in place (same supplier_id,
    #    same filename -- OVERWRITES the file, which is the point: downstream
    #    ingestion must detect "content changed", not just "file is new").
    to_update = random.sample(existing_suppliers, k=update_count) if update_count else []
    updated_suppliers = []
    for s in to_update:
        updated = apply_supplier_update(s, args.batch_id)
        fname = suppliers_dir / f"supplier_{updated['supplier_id']}.json"
        fname.write_text(json.dumps(updated, indent=2))
        updated_suppliers.append(updated)

    # 2. Generate brand NEW suppliers for this batch
    new_suppliers = [make_supplier(args.batch_id) for _ in range(args.new_suppliers)]
    for s in new_suppliers:
        fname = suppliers_dir / f"supplier_{s['supplier_id']}.json"
        fname.write_text(json.dumps(s, indent=2))

    # 3. Build the full current supplier pool (existing untouched + updated + new)
    #    so new documents can attach to ANY supplier, old or new.
    updated_ids = {s["supplier_id"] for s in updated_suppliers}
    untouched_suppliers = [s for s in existing_suppliers if s["supplier_id"] not in updated_ids]
    all_suppliers = untouched_suppliers + updated_suppliers + new_suppliers

    # 4. Generate new documents, spread across doc types, attached to random suppliers
    #    -- deliberately favors OLDER suppliers slightly, since "an old supplier
    #    gets a new Datasheet" is the realistic incremental RAG case to prove out.
    doc_types = list(DOC_TEMPLATES.keys())
    new_docs = []
    for _ in range(args.new_docs):
        supplier = random.choice(all_suppliers)
        doc_type = random.choice(doc_types)
        doc = make_document(supplier, doc_type, args.batch_id)
        new_docs.append(doc)
        fname = docs_dir / f"doc_{doc['document_id']}.json"
        fname.write_text(json.dumps(doc, indent=2))

    print(f"Batch '{args.batch_id}' complete.")
    print(f"  Suppliers updated      : {len(updated_suppliers)}  (same ID, content changed)")
    print(f"  New suppliers written  : {len(new_suppliers)}  -> {suppliers_dir}")
    print(f"  New documents written  : {len(new_docs)}  -> {docs_dir}")
    print(f"  Total suppliers so far : {len(all_suppliers)}")
    print(f"  Total documents so far : {len(list(docs_dir.glob('doc_*.json')))}")


if __name__ == "__main__":
    main()