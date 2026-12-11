#!/usr/bin/env python3
"""V3 100%-Open Data Expansion & V3 Blind Diagnostic Proxy Builder (Apache-2.0 / CC BY-SA 4.0).

Directly closes every V2 Official 0.3 failure mode using ONLY 100% open permissive/share-alike
datasets and exact procedural generators (ZERO NC, ZERO GPL/AGPL, ZERO research-only,
ZERO Winoground, ZERO Hateful Memes, ZERO public DI benchmarks):

  1. `v3_highk_open.jsonl` (~90,000 rows, K in [25..220]):
     - Trains all 255 readout slots (especially two-letter `(AA)..(HM)` slots 26..220) uniformly!
     - Combines MASSIVE (CC-BY-4.0, 60 intents + OOS), LexGLUE/LEDGAR (CC-BY-4.0, 100 legal classes),
       DBPedia-14 (CC-BY-SA-3.0) + 15-domain High-K (K=40..220) intent/API/taxonomy routing with
       15-20% Out-Of-Scope (OOS) abstention & hard confusable same-domain distractors.

  2. `v3_sparse_noul_open.jsonl` (~105,000 rows, exact Decision Index binary `noul` contract):
     - Exact options = ["No / false", "Yes / true"] (or custom binary criteria) with TRUE SPARSE
       positive base rates (12%-28% positive, NOT 50/50!) so P(true) is natively calibrated for
       BOTH F1 @ 0.5 and nDCG@10!
     - Sources: GoEmotions (Apache-2.0), Multi-turn Dialogue Slot Verification (MultiWOZ 2.2 MIT +
       procedural slot-tracking with corrected/negated distractors), Policy/Table SATA per-item
       verification, Hard-Negative Retrieval Relevance (BeIR SciFact/FiQA/NFCorpus/ArguAna — all
       Apache-2.0/MIT/CC-BY, NO MS-MARCO!), Multi-Aspect Sentiment & Symbolic Chord/Pitch Presence.

  3. `v3_cot_pool.jsonl` (~95,000 hard reasoning/STEM/code/chess/arts rows for pure Inkling-2-Mini
     System-2 `reasoning_effort='high'` CoT self-distillation):
     - Math MCQ with near-miss distractors (NuminaMath-CoT Apache-2.0 + Orca-Math MIT)
     - Exact Python execution trace (CRUXEval-style input->output & output->input, procedural Python
       + MBPP train CC-BY-4.0 strictly disjoint from mbpp:test in ND proxy)
     - Chess tactical puzzles (Lichess CC0-1.0 or procedural legal tactics)
     - Open STEM / Logic / NLI / Preference (OpenBookQA Apache-2.0, QASC Apache-2.0, MedMCQA MIT,
       CommonsenseQA MIT, CosmosQA CC-BY-4.0, SocialIQA CC-BY-4.0, SNLI CC-BY-SA-4.0,
       UltraFeedback MIT, HelpSteer3 train CC-BY-4.0, Expanded CIELAB/Munsell/Palette cfcolor,
       TweetEval Irony/Emotion)

  4. `v3_multi_image_open.jsonl` (~35,000 rows, 2-6 images per row):
     - Uses ONLY verified CC-BY-4.0 open photos already on disk (`ug1/*`, `open_chart_v2/*`)
       strictly checked against `ood_proxy_blocklist.json` & `nevertrain_hashes.jsonl`.
     - 6 true multi-image tasks: Crop/Jigsaw Correspondence (4-5 imgs), Controlled Spot-the-Diff
       (2 imgs), Multi-Image Comparative Attribute/Chart Ranking (3-5 imgs), 2x2 Spatial Tile
       Adjacency (4 imgs), Cross-Chart Quantitative Comparison (2-4 imgs), Marker Zoom Localization
       (2 imgs).

  5. 4 brand-new strictly disjoint V3 Blind Diagnostic Proxies (saved in `--proxy-out-dir`):
     - `blind_v3_highk.jsonl` (600 rows, K=50..180, held-out intents/domains + OOS)
     - `blind_v3_sparse_noul.jsonl` (800 rows, sparse binary `noul` F1 @ 0.5 + retrieval nDCG@10)
     - `blind_v3_multi_image.jsonl` (500 rows, 2-5 images per row from strictly held-out `vis_ood_imgs`!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_row(
    rid: str,
    modality: str,
    source: str,
    licence: str,
    family: str,
    qtype: str,
    state: str,
    instructions: str,
    options: list[str],
    gold_index: int,
    images: list[str] | None = None,
    subtask: str = "",
    extra: dict | None = None,
) -> dict:
    k = len(options)
    r = {
        "id": rid,
        "modality": modality,
        "source": source,
        "licence": licence,
        "family": family,
        "subtask": subtask,
        "qtype": qtype,
        "state": state,
        "images": images or [],
        "instructions": instructions,
        "options": options,
        "option_keys": (
            ["false", "true"]
            if (qtype == "noul" and k == 2)
            else [chr(ord("A") + j) if j < 26 else str(j + 1) for j in range(k)]
        ),
        "gold_index": gold_index,
        "gold_probs": [1.0 if j == gold_index else 0.0 for j in range(k)],
        "gold_multi": None,
        "soft_probs": None,
        "soft_weight": 0.0,
    }
    if extra:
        r.update(extra)
    return r


def compute_phash(im: Image.Image) -> str:
    g = im.convert("L").resize((9, 8), Image.BILINEAR)
    px = list(g.getdata())
    bits = []
    for r in range(8):
        row = px[r * 9 : (r + 1) * 9]
        for c in range(8):
            bits.append("1" if row[c] > row[c + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


# ---------------------------------------------------------------------------
# 1. High-K (K=25..220) Open Intent / Legal / Domain Routing + OOS
# ---------------------------------------------------------------------------
PROC_DOMAINS: dict[str, list[tuple[str, str, list[str]]]] = {
    "retail_banking": [
        ("activate_card", "Activate a newly received physical or virtual payment card", ["activate my new debit card", "turn on the replacement credit card that arrived today", "enable my card ending in 4812"]),
        ("freeze_card", "Temporarily lock or freeze a card without permanently cancelling it", ["put a temporary lock on my card", "pause spending on my visa until I find it", "freeze my debit card right now"]),
        ("report_lost_card", "Permanently cancel a lost or stolen card and order a replacement", ["my wallet was stolen please cancel my card", "I lost my credit card on the train", "permanently block my card and ship a new one"]),
        ("dispute_charge", "File a chargeback or dispute an unrecognized transaction", ["I don't recognize a $94 charge from yesterday", "dispute a duplicate merchant billing", "report fraudulent transaction on my statement"]),
        ("wire_transfer_intl", "Initiate an international SWIFT wire transfer", ["send a SWIFT wire to a German IBAN", "transfer euros to my supplier overseas", "wire $4500 internationally"]),
        ("ach_transfer_dom", "Schedule a domestic bank-to-bank ACH transfer", ["move $600 from checking to my external savings", "set up a domestic bank transfer", "transfer funds via routing and account number"]),
        ("check_routing_number", "Look up ABA routing number or SWIFT/BIC code for an account", ["what is my bank routing number for direct deposit", "find the SWIFT code for my checking account", "I need my ABA number for payroll"]),
        ("change_pin", "Reset or update the 4-digit ATM PIN on a payment card", ["reset my debit card PIN", "change the PIN for ATM withdrawals", "I forgot my card PIN"]),
        ("increase_credit_limit", "Request a credit line increase on a credit card", ["raise my credit card limit to $12000", "can I qualify for a higher credit line", "increase my monthly spending limit"]),
        ("order_checks", "Order printed paper checks for a checking account", ["order a new box of paper checks", "send me personal checks with my updated address", "reorder checkbooks"]),
        ("setup_autopay", "Configure automatic recurring bill or credit card payments", ["automatically pay my minimum balance every month", "turn on autopay for my mortgage", "schedule recurring bill payment"]),
        ("cancel_autopay", "Disable or remove an existing automatic recurring payment", ["stop automatic withdrawals for my utility bill", "turn off credit card autopay", "cancel recurring monthly transfer"]),
        ("download_tax_1099", "Download annual interest or dividend tax forms (1099-INT/DIV)", ["where is my 1099-INT tax document for last year", "download annual interest tax statement", "get my tax forms for filing"]),
        ("request_bank_statement", "Generate or download a monthly PDF account statement", ["download my October checking statement PDF", "I need three months of bank statements for a landlord", "export last quarter statement"]),
        ("check_fx_rate", "Check current foreign exchange conversion rates and markup fees", ["what is today's USD to JPY exchange rate", "how much fee do you charge on foreign card purchases", "check euro conversion rate"]),
        ("open_cd_account", "Open a fixed-term Certificate of Deposit account", ["lock $10000 in a 12-month CD", "open a high-yield certificate of deposit", "what terms do you offer on fixed deposits"]),
        ("redeem_rewards_points", "Redeem credit card cash back or travel reward points", ["convert my 45000 points into statement credit", "redeem cash back balance to checking", "use reward points for gift cards"]),
        ("update_beneficiary", "Add or modify payable-on-death account beneficiaries", ["add my spouse as primary beneficiary", "update the beneficiaries on my savings account", "change transfer-on-death designation"]),
        ("waive_overdraft_fee", "Request a courtesy refund of an overdraft or NSF fee", ["please refund the $35 overdraft fee from Tuesday", "can you waive my insufficient funds charge", "first-time overdraft fee waiver request"]),
        ("add_travel_notice", "Register upcoming international travel dates to prevent card declines", ["I am flying to Tokyo next week don't block my card", "set a travel alert for France and Italy", "notify fraud team of overseas trip"]),
    ],
    "cloud_infrastructure": [
        ("provision_gpu_cluster", "Launch a multi-node GPU compute cluster", ["spin up 4 nodes with 8 H100 GPUs each", "provision a new GPU training cluster in us-east-2", "launch an autoscaling GPU pool"]),
        ("terminate_idle_nodes", "Shut down and deallocate idle compute instances", ["terminate all unused worker instances", "shut down the stopped dev cluster", "deallocate idle GPU machines"]),
        ("create_s3_bucket", "Create a new object storage bucket with encryption and versioning", ["make a new private S3 bucket with KMS encryption", "create object storage bucket for checkpoints", "provision versioned storage bucket"]),
        ("configure_lifecycle_rule", "Set automatic retention or archival expiry rules on storage objects", ["expire temporary logs after 30 days", "move old snapshots to cold glacier storage automatically", "add lifecycle deletion policy to bucket"]),
        ("rotate_iam_keys", "Revoke old API access keys and generate fresh credentials", ["rotate my service account access key", "revoke leaked API secret and mint a new token", "replace expiring IAM credentials"]),
        ("attach_iam_policy", "Grant specific least-privilege RBAC permissions to a role", ["allow the worker role read-only access to the dataset bucket", "attach S3 write policy to training role", "grant KMS decrypt permission"]),
        ("setup_vpc_peering", "Establish private network routing between two VPCs", ["peer our training VPC with the analytics VPC", "connect two private subnets across regions", "configure VPC peering route tables"]),
        ("configure_firewall_sg", "Edit inbound or outbound security group port rules", ["open inbound TCP 443 from our corporate CIDR", "block SSH port 22 from the public internet", "update security group ingress rules"]),
        ("create_dns_record", "Add or modify an A, CNAME, or TXT record in managed DNS", ["point api.example.com CNAME to the load balancer", "add SPF TXT record for mail verification", "create A record for staging"]),
        ("provision_tls_cert", "Issue or renew an HTTPS/TLS certificate for a domain", ["issue an SSL certificate for our new subdomain", "renew expiring TLS cert on ingress", "request ACM wildcard certificate"]),
        ("scale_k8s_deployment", "Change replica count or HPA targets for a Kubernetes workload", ["scale the inference deployment from 4 to 16 pods", "set horizontal pod autoscaler max replicas to 50", "increase API server replicas"]),
        ("rollback_k8s_release", "Revert a Kubernetes deployment to its previous healthy revision", ["roll back the broken v2.4 release immediately", "revert checkout service to previous revision", "undo last helm upgrade"]),
        ("inspect_pod_crashloop", "Fetch container logs and exit codes for crashing pods", ["why is worker-pod-7 in CrashLoopBackOff", "get OOMKilled events and stderr logs for the pod", "diagnose failing container startup"]),
        ("create_rds_snapshot", "Take a manual backup snapshot of a managed relational database", ["snapshot the production Postgres DB before migration", "create manual backup of primary RDS instance", "take point-in-time DB backup"]),
        ("enable_read_replica", "Provision a read-only database replica to offload analytics queries", ["add a Postgres read replica in eu-west-1", "create read-only DB follower for BI dashboards", "offload reporting queries to a replica"]),
        ("configure_cdn_cache", "Set cache TTL headers or purge edge CDN objects", ["invalidate all cached JS bundles on CloudFront", "purge CDN cache for /assets/*", "set 1-hour edge caching TTL"]),
        ("query_cloud_billing", "Retrieve cost breakdown by service, tag, or project", ["how much did GPU compute cost us this week", "break down AWS spend by team tag", "forecast monthly cloud bill"]),
        ("set_budget_alert", "Create a spending threshold notification alarm", ["alert Slack if daily GPU spend exceeds $5000", "set monthly cloud budget warning at 80%", "configure billing anomaly alarm"]),
        ("create_cron_job", "Schedule a recurring serverless or batch execution trigger", ["run the nightly ETL job at 02:00 UTC", "schedule hourly healthcheck lambda", "set cron trigger every 15 minutes"]),
        ("stream_audit_logs", "Export security and API audit trail events to SIEM", ["send CloudTrail API logs to our security bucket", "audit who deleted the production table", "query IAM access audit history"]),
    ],
    "travel_hospitality": [
        ("book_oneway_flight", "Search and purchase a one-way airline ticket", ["book a nonstop flight from Boston to Seattle next Friday", "find cheapest one-way ticket to London", "reserve morning economy seat to Denver"]),
        ("change_flight_date", "Modify departure date or time on an existing flight reservation", ["move my return flight from Sunday to Tuesday", "reschedule my 7am flight to the afternoon", "change booking dates for PNR XK492P"]),
        ("cancel_flight_refund", "Cancel an airline booking and request a refund or travel credit", ["cancel my trip to Miami and refund to card", "void my ticket within 24 hours", "get flight credit for cancelled reservation"]),
        ("select_airline_seat", "Choose or upgrade a seat assignment on an upcoming flight", ["switch me to an aisle seat near the front", "upgrade to extra legroom exit row", "pick window seat 14A"]),
        ("add_checked_bag", "Prepay for additional checked luggage allowance", ["add two checked suitcases to my flight", "pay for oversized ski bag check-in", "purchase extra baggage weight"]),
        ("check_flight_delay", "Retrieve live departure gate, boarding time, and delay status", ["is flight UA412 on time today", "which terminal and gate does BA178 depart from", "check live arrival estimate"]),
        ("request_special_meal", "Add a dietary meal preference to an airline itinerary", ["request a vegetarian vegan meal on my transatlantic flight", "set gluten-free meal preference", "add kosher meal to booking"]),
        ("claim_missing_miles", "Submit retroactive frequent-flyer mileage credit after travel", ["credit missing loyalty points from last month's flight", "my boarding pass miles never posted", "claim retroactive frequent flyer credit"]),
        ("book_hotel_room", "Reserve lodging rooms for specified check-in and check-out dates", ["book a king room near downtown Chicago for 3 nights", "find pet-friendly hotel with breakfast", "reserve two rooms for conference week"]),
        ("request_late_checkout", "Ask a hotel property to extend checkout time", ["can I keep my room until 3pm on Sunday", "request late checkout at the front desk", "extend hotel departure time by two hours"]),
        ("rent_car_airport", "Reserve a rental vehicle with airport pickup", ["rent a midsize SUV from LAX terminal", "book automatic compact car for 4 days", "reserve rental car with child seat"]),
        ("book_rail_pass", "Purchase intercity train tickets or regional rail passes", ["buy high-speed train tickets from Paris to Lyon", "reserve Amtrak business class seat", "order 7-day Eurail pass"]),
        ("check_visa_requirements", "Verify passport validity and visa rules for destination country", ["do US citizens need a tourist visa for Brazil", "check Schengen entry requirements", "is an eTA required for Canada transit"]),
        ("report_lost_luggage", "File a delayed or missing baggage claim with carrier", ["my suitcase did not arrive on the baggage carousel", "track delayed checked bag reference tag", "submit damaged luggage claim"]),
        ("book_airport_lounge", "Purchase single-visit airport lounge access pass", ["buy day pass for Terminal B lounge", "check if my status grants lounge entry", "reserve quiet lounge access during layover"]),
    ],
    "ecommerce_logistics": [
        ("track_parcel_status", "Look up live courier tracking milestones and ETA for a shipment", ["where is my package tracking number 1Z999", "when will my order be delivered", "check UPS delivery scan updates"]),
        ("initiate_item_return", "Create a return authorization and prepaid shipping label", ["return the jacket that didn't fit", "generate a return QR code for order #8821", "send back defective headphones for refund"]),
        ("exchange_product_size", "Swap a purchased item for a different size or color", ["exchange medium shirt for a large", "swap black sneakers for navy size 10", "replace wrong color item"]),
        ("cancel_unshipped_order", "Cancel an order before warehouse fulfillment and dispatch", ["cancel my order before it ships", "stop order #44192 I bought the wrong model", "abort pending checkout"]),
        ("update_shipping_address", "Redirect or correct delivery address on a pending shipment", ["change delivery street number before carrier picks up", "ship my order to my office instead of home", "fix typo in zip code"]),
        ("report_damaged_package", "Report crushed, broken, or leaking goods received on delivery", ["the ceramic mug arrived shattered in the box", "file damage claim for broken monitor", "item arrived cracked need replacement"]),
        ("report_missing_item", "Report an item missing from a delivered multi-item parcel", ["only 2 of the 3 books were inside the box", "order says delivered but one item is missing", "short-shipped quantity on invoice"]),
        ("apply_promo_code", "Validate or retroactively apply a discount coupon to an order", ["apply 20% holiday promo code to my cart", "why isn't coupon SAVE15 working", "honor price match adjustment"]),
        ("check_stock_availability", "Check warehouse inventory or restock date for an SKU", ["when will the 2TB SSD be back in stock", "check local store pickup availability", "notify me when size 9 restocks"]),
        ("download_vat_invoice", "Download itemized commercial or VAT tax receipt for an order", ["send me a PDF VAT invoice with our company tax ID", "download receipt for expense reimbursement", "get itemized commercial invoice"]),
        ("manage_subscription_box", "Skip, pause, or change delivery cadence of a recurring product subscription", ["skip next month's coffee bean delivery", "change pet food autoship from every 2 weeks to monthly", "pause my razor subscription"]),
        ("estimate_customs_duty", "Estimate import tariffs, VAT, and customs brokerage fees", ["how much import duty will I owe shipping to UK", "calculate HS code tariff for electronics", "check international customs clearance rules"]),
        ("schedule_freight_pickup", "Arrange palletized LTL freight pickup at a loading dock", ["book liftgate truck pickup for 3 pallets", "schedule LTL freight collection tomorrow afternoon", "create bill of lading for warehouse dispatch"]),
        ("verify_warranty_coverage", "Check manufacturer warranty expiry and repair eligibility", ["is my laptop still under the 2-year warranty", "check serial number warranty status", "submit extended protection repair claim"]),
        ("request_bulk_quote", "Request tiered wholesale pricing for high-volume purchase orders", ["quote pricing for 500 units with net-30 terms", "get volume discount for enterprise purchase", "wholesale B2B inquiry"]),
    ],
    "healthcare_admin": [
        ("schedule_clinic_visit", "Book an in-person or telehealth medical appointment", ["book a primary care checkup next Thursday morning", "schedule a virtual dermatology consultation", "find earliest available pediatrician slot"]),
        ("reschedule_appointment", "Move or cancel an existing doctor appointment", ["move my physical therapy session to Friday", "cancel tomorrow's dental cleaning", "reschedule cardiology follow-up"]),
        ("refill_prescription", "Request pharmacy renewal for an existing medication", ["refill my blood pressure prescription at CVS", "send 90-day renewal for asthma inhaler", "request medication refill authorization"]),
        ("view_lab_results", "Retrieve recent blood panel, pathology, or imaging test reports", ["are my cholesterol blood test results ready", "download MRI radiology report", "check HbA1c lab values"]),
        ("verify_insurance_network", "Check whether a provider or procedure is covered in-network", ["does Dr. Patel accept BlueCross PPO", "is physical therapy covered under my plan", "check copay for specialist visit"]),
        ("request_prior_auth", "Submit or check status of insurance prior authorization", ["check status of prior authorization for knee MRI", "submit insurance pre-approval for specialty drug", "why was procedure authorization pending"]),
        ("transfer_medical_records", "Release and send clinical chart history to another provider", ["send my vaccination and chart records to my new clinic", "download complete medical history PDF", "request HIPAA record transfer"]),
        ("pay_medical_bill", "Pay a hospital balance or set up an interest-free payment plan", ["pay my $180 outpatient clinic invoice", "set up monthly installment plan for surgery bill", "request itemized hospital billing statement"]),
        ("request_work_note", "Obtain a clinician return-to-work or school excuse letter", ["I need a doctor's excuse note for missing work Monday", "provide medical clearance letter for school sports", "get signed FMLA documentation"]),
        ("find_urgent_care", "Locate the nearest open walk-in urgent care clinic and wait times", ["find closest urgent care open past 8pm", "check current wait time at walk-in clinic", "where can I get an X-ray today"]),
    ],
    "enterprise_it_hr": [
        ("reset_sso_password", "Reset corporate single sign-on password or unlock account", ["my Okta login is locked out", "reset corporate Active Directory password", "I cannot log into SSO after password expiry"]),
        ("enroll_mfa_device", "Register a new hardware security key or authenticator phone", ["I got a new phone and need to re-enroll Duo MFA", "register my YubiKey for two-factor login", "transfer authenticator app tokens"]),
        ("request_software_license", "Request provisioning of a paid SaaS seat or desktop app license", ["provision a Figma editor seat for me", "request JetBrains IDE license", "add me to the enterprise Slack workspace"]),
        ("troubleshoot_vpn", "Diagnose corporate VPN connection or remote proxy failures", ["WireGuard corporate VPN won't connect from hotel wifi", "cannot reach internal git server over VPN", "VPN certificate expired"]),
        ("order_laptop_hardware", "Request a replacement laptop, monitor, or peripheral shipment", ["my MacBook battery is swollen need a replacement", "order an external 4K monitor for home office", "request USB-C docking station"]),
        ("submit_pto_request", "Log vacation, sick leave, or parental leave dates in HRIS", ["submit 5 days of vacation PTO in July", "log sick day for today", "check remaining accrued holiday balance"]),
        ("download_paystub_w2", "Retrieve biweekly pay stubs or annual W-2 wage statements", ["download my W-2 tax form", "get my last two pay stubs for a mortgage application", "check payroll withholding deductions"]),
        ("update_direct_deposit", "Change bank routing/account split for payroll direct deposit", ["switch my paycheck deposit to my new checking account", "split 20% of salary into savings account", "update payroll bank details"]),
        ("submit_expense_report", "Upload travel or client meal receipts for reimbursement", ["reimburse my $62 airport taxi receipt", "submit conference hotel expense report", "check approval status of Q3 expenses"]),
        ("book_conference_room", "Reserve an office meeting room with AV equipment", ["book a 10-person conference room with Zoom screen at 2pm", "find available meeting room on floor 4", "reserve auditorium for town hall"]),
    ],
    "smart_home_iot": [
        ("set_thermostat_temp", "Adjust HVAC target temperature or heating/cooling mode", ["set living room thermostat to 68 degrees", "switch AC to eco cooling mode", "turn up bedroom heat by 3 degrees"]),
        ("dim_smart_lights", "Turn on/off, dim, or change color temperature of room lights", ["dim kitchen lights to 30 percent warm white", "turn off all upstairs lights", "set living room lamps to reading scene"]),
        ("lock_smart_door", "Lock, unlock, or check bolt status of exterior smart locks", ["check if the front door deadbolt is locked", "lock the garage entry door", "create temporary guest PIN for back door"]),
        ("arm_security_alarm", "Arm or disarm home intrusion sensors and door alarms", ["arm home security system in night stay mode", "disarm alarm panel", "check if any windows are open"]),
        ("view_doorbell_clip", "Play back recent motion-triggered security camera footage", ["show the front porch doorbell clip from 2pm", "who rang the doorbell ten minutes ago", "download driveway camera event"]),
        ("start_robot_vacuum", "Start, dock, or schedule robotic vacuum cleaning by room", ["vacuum only the kitchen and hallway", "send the robot vacuum back to charging dock", "schedule daily floor sweep at 10am"]),
        ("control_smart_blinds", "Open, close, or tilt motorized window shades", ["close the living room blackout shades", "open bedroom blinds to 50 percent", "lower patio awning"]),
        ("check_energy_usage", "Inspect real-time solar generation or household kWh consumption", ["how much solar power did we generate today", "show top energy-consuming appliances this week", "check home battery charge percentage"]),
        ("start_ev_charger", "Begin, pause, or schedule electric vehicle wallbox charging", ["start charging the EV only during off-peak hours after midnight", "stop garage car charger", "set vehicle charge target to 80 percent"]),
        ("trigger_irrigation_zone", "Run or pause lawn sprinkler zones based on moisture/weather", ["water backyard garden zone 3 for 15 minutes", "skip tomorrow's sprinklers because rain is forecast", "shut off irrigation valve"]),
    ],
}

# Strictly held-out domains ONLY for blind_v3_highk.jsonl (NEVER in training!)
HELD_OUT_HIGHK_DOMAINS: dict[str, list[tuple[str, str, list[str]]]] = {
    "maritime_shipping": [
        ("file_port_berth_slot", "Reserve a vessel berthing window at a container terminal", ["request berth allocation for MV Horizon arriving Tuesday", "book quay crane slot at Rotterdam terminal"]),
        ("submit_customs_manifest", "Transmit electronic cargo bill of lading manifest prior to arrival", ["file ICS2 entry summary declaration for 40 containers", "submit vessel cargo manifest to customs"]),
        ("order_bunker_fuel", "Arrange marine low-sulfur fuel bunkering barge delivery", ["schedule 600 metric tons VLSFO bunkering at Singapore anchorage", "order marine gas oil refueling barge"]),
        ("request_pilot_boarding", "Dispatch licensed harbor pilot for channel transit", ["order harbor pilot for inbound draft 12.5m at 0600 UTC", "confirm pilot ladder boarding time"]),
        ("inspect_reefer_temp", "Query refrigerated container temperature and power telemetry", ["check cold-chain temperature log for reefer MSKU482910", "alert if frozen cargo box exceeds -18C"]),
        ("arrange_tugboat_escort", "Book harbor tugboats for berthing or unberthing maneuvers", ["dispatch two azimuth stern-drive tugs for departure", "request tug escort through narrow channel"]),
        ("declare_hazmat_imdg", "File IMDG dangerous goods stowage declaration", ["register Class 3 flammable liquid container stowage plan", "verify dangerous cargo segregation compliance"]),
        ("schedule_hull_cleaning", "Arrange underwater diver inspection or biofouling hull clean", ["book ROV hull cleaning at Fujairah anchorage", "schedule propeller polishing during port stay"]),
        ("issue_sea_waybill", "Generate non-negotiable electronic sea waybill documentation", ["release express sea waybill for consignee pickup", "amend shipper address on ocean waybill"]),
        ("report_demurrage_claim", "Calculate or dispute container detention and port demurrage charges", ["dispute 3-day quay demurrage invoice due to terminal strike", "check free storage days remaining"]),
    ],
    "astronomy_observatory": [
        ("submit_telescope_proposal", "Submit target coordinates and exposure time for observing run", ["propose 4-hour spectroscopic integration on NGC 4151", "request director discretionary telescope time"]),
        ("trigger_too_interrupt", "Invoke Target-of-Opportunity override for transient supernova/GRB", ["override queue immediately for optical follow-up of GRB 261128A", "trigger rapid-response transient observation"]),
        ("calibrate_flat_field", "Acquire twilight or dome flat-field detector calibration frames", ["take 20 dome flats in r-band filter before sunset", "run CCD dark current and bias calibration sequence"]),
        ("configure_adaptive_optics", "Lock laser guide star adaptive optics loop on science target", ["enable sodium laser guide star AO correction", "tune deformable mirror loop frequency to 1kHz"]),
        ("download_fits_archive", "Retrieve reduced FITS science frames from observatory data archive", ["fetch calibrated FITS images for program ID 2026B-041", "query archive by RA/Dec cone search"]),
        ("check_seeing_weather", "Inspect dome humidity, wind speed, and atmospheric seeing telemetry", ["is dome shutter open and seeing below 0.8 arcseconds", "check summit wind gust limits and cloud cover"]),
        ("align_slit_spectrograph", "Rotate spectrograph slit position angle onto binary star axis", ["set slit PA to 134 degrees across galaxy major axis", "select high-resolution echelle grating"]),
        ("schedule_radio_vlbi", "Coordinate synchronized atomic-clock VLBI interferometry scan", ["sync correlator schedule for 230 GHz VLBI array", "reserve baseline calibration quasar scans"]),
    ],
    "agriculture_precision": [
        ("deploy_drone_ndvi", "Fly multispectral UAV survey to map crop NDVI vegetation index", ["schedule multispectral drone flight over north cornfield", "generate NDVI stress map for section 4B"]),
        ("sample_soil_nitrogen", "Order grid-based soil laboratory analysis for NPK and pH", ["submit 12 soil cores for nitrate and potassium assay", "check lime requirement from soil pH test"]),
        ("prescribe_variable_rate", "Export variable-rate fertilizer prescription shapefile to tractor", ["upload VRA nitrogen map to John Deere terminal", "adjust seeding density by management zone"]),
        ("diagnose_leaf_blight", "Classify crop fungal disease or pest infestation from scouting", ["identify rust lesions spotted on winter wheat leaves", "log corn rootworm trap counts"]),
        ("calibrate_grain_moisture", "Verify combine harvester moisture sensor and yield monitor", ["calibrate soybean moisture meter before harvest", "export combine yield map layers"]),
        ("schedule_grain_elevator", "Book truck delivery slot and drying capacity at grain silo", ["reserve 40-ton corn drop-off at co-op elevator", "check current basis bid and drying tariff"]),
        ("apply_frost_protection", "Activate orchard wind machines or overhead micro-sprinklers", ["turn on vineyard frost fans when temp drops below 1C", "trigger bloom freeze protection alert"]),
        ("certify_organic_audit", "Compile field input logs for annual organic compliance inspection", ["export 3-year pesticide-free field history for USDA audit", "verify OMRI approval for compost batch"]),
    ],
    "library_archival": [
        ("request_interlibrary_loan", "Borrow an out-of-collection book or scan from a partner library", ["request ILL photocopy of 1962 journal article from Yale", "borrow rare monograph via interlibrary loan"]),
        ("reserve_rare_reading_room", "Schedule supervised special-collections manuscript viewing slot", ["book reading room table to inspect 18th-century folio", "request archival box retrieval from offsite vault"]),
        ("digitize_microfilm_reel", "Queue historical newspaper microfilm reel for high-DPI scanning", ["order 600 DPI PDF scan of 1924 local gazette reel", "digitize fragile glass plate negative"]),
        ("assign_marc_catalog", "Assign Library of Congress subject headings and MARC21 record", ["catalog newly donated botanical atlas under QK taxonomy", "update OCLC authority control record"]),
        ("assess_paper_deacidify", "Evaluate brittle acidic bindings for conservation treatment", ["schedule bookbinding repair for torn leather spine", "test rag paper pH for archival encapsulation"]),
        ("check_copyright_orphan", "Research publication renewal status to verify public domain status", ["verify if 1938 pamphlet entered public domain", "check rights clearance for online digital exhibit"]),
    ],
    "museum_curation": [
        ("arrange_art_crate_loan", "Coordinate climate-controlled fine art shipping and courier loan", ["prepare outgoing museum loan agreement for sculpture exhibition", "book temperature-stabilized fine art air freight"]),
        ("log_condition_report", "Document surface craquelure, pigment loss, and frame stability", ["record incoming condition inspection photos for oil painting", "update UV fluorescence varnish assessment"]),
        ("adjust_gallery_lux", "Calibrate gallery lighting intensity and UV filters for textiles", ["lower watercolor gallery spotlights below 50 lux", "check relative humidity logger in tapestry hall"]),
        ("research_provenance_chain", "Verify ownership history and auction archive documentation", ["trace 1930s European gallery provenance for bronze bust", "cross-check acquisition against art loss register"]),
        ("design_audio_guide", "Commission multilingual gallery stop audio transcripts and captions", ["record Spanish and ASL tour guide script for wing 2", "update braille wall placard labels"]),
        ("schedule_xrf_pigment", "Perform non-destructive X-ray fluorescence pigment spectroscopy", ["run XRF scan to detect underdrawing pigments on canvas", "schedule infrared reflectography imaging"]),
    ],
}

OOS_UTTERANCES = [
    "Tell me a funny knock-knock joke about penguins.",
    "What is the boiling point of liquid nitrogen in Kelvin?",
    "Summarize the plot of Shakespeare's Macbeth in three sentences.",
    "Write a haiku about autumn rain falling on pine trees.",
    "Who won the 1998 FIFA World Cup final and what was the score?",
    "Explain the difference between mitosis and meiosis.",
    "Give me a simple recipe for homemade sourdough pancakes.",
    "Translate 'good morning, how are you?' into Finnish.",
    "What is the capital city of Madagascar?",
    "How many moons does Saturn currently have confirmed?",
    "Can you prove that the square root of 2 is irrational?",
    "What year did the Apollo 11 mission land on the Moon?",
    "Recommend three classic science fiction novels from the 1960s.",
    "How do I tune a standard 6-string acoustic guitar?",
    "Explain why the sky looks red during sunset due to Rayleigh scattering.",
    "What are the main rules of curling in the Winter Olympics?",
    "Who painted The Starry Night and where is it displayed?",
    "Convert 72 degrees Fahrenheit into degrees Celsius.",
    "List five common irregular verbs in the French language.",
    "What is the chemical formula for baking soda?",
    "Explain the rules of en passant in chess.",
    "How long does it take light from the Sun to reach Earth?",
    "What instruments make up a classical string quartet?",
    "Describe the life cycle of a monarch butterfly.",
]

OOS_LABEL = "out_of_scope: None of the listed intents/actions apply to this request."


def build_highk_open(out_path: Path, proxy_out_path: Path, seed: int = 301):
    from datasets import load_dataset

    rng = random.Random(seed)
    rows = []

    # Flatten all procedural catalog entries (100 intents across 7 domains!)
    all_proc: list[tuple[str, str, str, list[str]]] = []
    for dom, items in PROC_DOMAINS.items():
        for code, desc, utts in items:
            all_proc.append((dom, code, desc, utts))

    # A1. Procedural K=35..101 (and extended K=110..210 via sub-variant action templates!)
    # Build extended catalog up to 220 distinct realistic intents by pairing core actions with
    # structured parameter/channel specializations so K=120..220 slots train densely!
    ext_catalog: list[tuple[str, str, str]] = []
    for dom, code, desc, _ in all_proc:
        ext_catalog.append((dom, code, desc))
    # Add 120 realistic sub-intents across software, analytics, legal, finance, ops
    EXTRA_INTENTS = [
        ("analytics", f"{verb}_{obj}", f"{vdesc} {odesc}")
        for verb, vdesc in [
            ("export", "Export structured data for"),
            ("visualize", "Create a dashboard chart of"),
            ("forecast", "Generate a 90-day time-series forecast for"),
            ("audit", "Run a compliance anomaly audit on"),
            ("aggregate", "Compute cohort-level rollup metrics for"),
            ("alert", "Configure automated threshold alerts for"),
        ]
        for obj, odesc in [
            ("churn_rate", "customer subscription churn rate"),
            ("mrr_revenue", "monthly recurring revenue by segment"),
            ("funnel_conversion", "checkout funnel conversion drop-off"),
            ("api_p99_latency", "backend API p99 tail latency"),
            ("support_sla", "customer support ticket SLA breaches"),
            ("inventory_turns", "warehouse SKU inventory turnover"),
            ("ad_roas", "marketing campaign return on ad spend"),
            ("fraud_chargebacks", "payment gateway chargeback velocity"),
            ("gpu_utilization", "training cluster GPU utilization"),
            ("email_deliverability", "transactional email bounce and open rates"),
            ("nps_feedback", "quarterly Net Promoter Score survey responses"),
            ("cache_hit_ratio", "Redis edge cache hit and eviction ratio"),
            ("db_deadlocks", "database transaction lock contention events"),
            ("shipping_ontime", "last-mile carrier on-time delivery rate"),
            ("payroll_overtime", "departmental hourly overtime expenditure"),
            ("contract_renewals", "upcoming enterprise SaaS contract renewals"),
            ("bug_regression", "post-release defect regression counts"),
            ("cloud_egress", "cross-region network egress bandwidth costs"),
            ("search_zero_hits", "storefront search queries returning zero results"),
            ("login_failures", "suspicious failed authentication attempts"),
        ]
    ]
    for dom, code, desc in EXTRA_INTENTS:
        ext_catalog.append((dom, code, desc))
    # Total ext_catalog = 100 + 120 = 220 distinct intents!

    PARAPHRASE_TPLS = [
        "Please help me with this: {utt}",
        "User request: {utt}",
        "Can you handle the following action right now? {utt}",
        "{utt}",
        "Support ticket message: \"{utt}\"",
        "Agent router input: {utt}",
    ]

    # Generate 38,000 High-K procedural routing + OOS rows spanning K=30..215!
    for i in range(38000):
        k_menu = rng.choice([32, 48, 64, 77, 96, 120, 150, 180, 210])
        is_oos = (i % 6 == 0)  # ~16.7% true OOS rate
        if k_menu <= len(all_proc) and rng.random() < 0.55:
            chosen = rng.sample(all_proc, k_menu)
            if is_oos:
                utt = rng.choice(OOS_UTTERANCES)
                opts = [f"{c[1]}: {c[2]}" for c in chosen] + [OOS_LABEL]
                gold_str = OOS_LABEL
            else:
                tgt = rng.choice(chosen)
                base_u = rng.choice(tgt[3])
                # Slight natural variation
                if rng.random() < 0.35:
                    base_u = f"I need to {tgt[2][0].lower() + tgt[2][1:]}"
                utt = rng.choice(PARAPHRASE_TPLS).format(utt=base_u)
                opts = [f"{c[1]}: {c[2]}" for c in chosen] + [OOS_LABEL]
                gold_str = f"{tgt[1]}: {tgt[2]}"
        else:
            chosen = rng.sample(ext_catalog, min(k_menu, len(ext_catalog)))
            if is_oos:
                utt = rng.choice(OOS_UTTERANCES)
                opts = [f"{c[1]}: {c[2]}" for c in chosen] + [OOS_LABEL]
                gold_str = OOS_LABEL
            else:
                tgt = rng.choice(chosen)
                # Find utterance if in all_proc else synthesize crisp user phrasing
                proc_match = [x for x in all_proc if x[1] == tgt[1]]
                if proc_match and rng.random() < 0.7:
                    base_u = rng.choice(proc_match[0][3])
                else:
                    base_u = rng.choice([
                        f"Can you {tgt[2][0].lower() + tgt[2][1:]} for our team?",
                        f"We need to {tgt[2][0].lower() + tgt[2][1:]} ASAP.",
                        f"Run the workflow to {tgt[2][0].lower() + tgt[2][1:]}.",
                    ])
                utt = rng.choice(PARAPHRASE_TPLS).format(utt=base_u)
                opts = [f"{c[1]}: {c[2]}" for c in chosen] + [OOS_LABEL]
                gold_str = f"{tgt[1]}: {tgt[2]}"

        rng.shuffle(opts)
        g = opts.index(gold_str)
        rows.append(
            make_row(
                rid=f"v3_highk_proc:{i}",
                modality="text",
                source="v3_highk_routing_open",
                licence="Apache-2.0 (procedural high-K routing & OOS)",
                family="highk_routing",
                subtask=f"k_{len(opts)}_{'oos' if is_oos else 'in_scope'}",
                qtype="choice",
                state=utt,
                instructions="Classify the user's request into the single exact matching intent/action from the menu, or select out_of_scope if none apply.",
                options=opts,
                gold_index=g,
            )
        )
    print(f"  [High-K] procedural K=32..211: {len(rows):,} rows", flush=True)

    # A2. AmazonScience/massive (en-US, CC-BY-4.0, 60 real spoken intents + synthetic OOS!)
    try:
        ds = load_dataset("AmazonScience/massive", "en-US", split="train")
        intent_names = ds.features["intent"].names
        # Build 60-way AND 61-way (with OOS) AND 120-way (MASSIVE 60 + 60 proc distractors!)
        items = list(ds)
        rng.shuffle(items)
        added = 0
        for i, ex in enumerate(items):
            utt = str(ex.get("utt") or "").strip()
            if not utt:
                continue
            gold_lbl = intent_names[int(ex["intent"])]
            # 60% full 61-way (MASSIVE + OOS), 40% expanded 121-way (trains slots 61..120!)
            if i % 5 < 3:
                opts = list(intent_names) + [OOS_LABEL]
            else:
                extra_d = [f"{c[1]} ({c[2]})" for c in rng.sample(ext_catalog, 60)]
                opts = list(intent_names) + extra_d + [OOS_LABEL]
            rng.shuffle(opts)
            g = opts.index(gold_lbl)
            rows.append(
                make_row(
                    rid=f"v3_massive:{i}",
                    modality="text",
                    source="AmazonScience/massive:en-US:train",
                    licence="CC-BY-4.0",
                    family="highk_routing",
                    subtask=f"massive_k{len(opts)}",
                    qtype="choice",
                    state=f"User utterance: {utt}",
                    instructions="Select the exact user intent category for this voice-assistant utterance, or out_of_scope if none apply.",
                    options=opts,
                    gold_index=g,
                )
            )
            added += 1
        # Add 2,200 OOS rows over the exact MASSIVE 61-way menu using held-out non-assistant statements
        for j in range(2200):
            # Sample unrelated technical/medical/legal utterance from proc domains
            dom, _, _, utts = rng.choice([x for x in all_proc if x[0] in ("cloud_infrastructure", "healthcare_admin")])
            utt = rng.choice(utts) if j % 2 == 0 else rng.choice(OOS_UTTERANCES)
            opts = list(intent_names) + [OOS_LABEL]
            rng.shuffle(opts)
            g = opts.index(OOS_LABEL)
            rows.append(
                make_row(
                    rid=f"v3_massive_oos:{j}",
                    modality="text",
                    source="AmazonScience/massive+open_oos",
                    licence="CC-BY-4.0",
                    family="highk_routing",
                    subtask="massive_oos",
                    qtype="choice",
                    state=f"User utterance: {utt}",
                    instructions="Select the exact user intent category for this voice-assistant utterance, or out_of_scope if none apply.",
                    options=opts,
                    gold_index=g,
                )
            )
            added += 1
        print(f"  [High-K] AmazonScience/massive + OOS: {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [High-K] MASSIVE SKIP: {e}", flush=True)

    # A3. coastalcph/lex_glue LEDGAR (CC-BY-4.0, 100 real SEC contract provision types!)
    try:
        ds = load_dataset("coastalcph/lex_glue", "ledgar", split="train")
        lbl_names = ds.features["label"].names
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        added = 0
        for idx_i in idxs[:22000]:
            ex = ds[idx_i]
            txt = str(ex.get("text") or "").strip()
            if len(txt) < 30 or len(txt) > 3500:
                continue
            gold_lbl = lbl_names[int(ex["label"])]
            # Mix K=100 (full LEDGAR!) and K=50 (subsampled) so both 50 and 100 slots train cleanly
            if added % 3 != 0:
                opts = list(lbl_names)
            else:
                negs = [l for l in lbl_names if l != gold_lbl]
                opts = [gold_lbl] + rng.sample(negs, 49)
            rng.shuffle(opts)
            g = opts.index(gold_lbl)
            rows.append(
                make_row(
                    rid=f"v3_ledgar:{idx_i}",
                    modality="text",
                    source="coastalcph/lex_glue:ledgar:train",
                    licence="CC-BY-4.0",
                    family="highk_routing",
                    subtask=f"ledgar_k{len(opts)}",
                    qtype="choice",
                    state=f"Contract provision:\n{txt[:2200]}",
                    instructions="Which legal contract provision category accurately classifies this clause?",
                    options=opts,
                    gold_index=g,
                )
            )
            added += 1
        print(f"  [High-K] LexGLUE LEDGAR (K=50/100): {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [High-K] LEDGAR SKIP: {e}", flush=True)

    # A4. banking77? NO! BANKING77 is in public DI Text 0.3 -> NEVER train on BANKING77 or CLINC150!
    # Instead add fancyzhx/dbpedia_14 (CC-BY-SA-3.0) + SetFit/20_newsgroups (open) expanded to K=34..100!
    try:
        ds_db = load_dataset("fancyzhx/dbpedia_14", split="train")
        db_names = [
            "Company", "Educational Institution", "Artist", "Athlete", "Office Holder",
            "Mean of Transportation", "Building", "Natural Place", "Village", "Animal",
            "Plant", "Album", "Film", "Written Work",
        ]
        idxs = list(range(len(ds_db)))
        rng.shuffle(idxs)
        extra_ent_types = [
            "Software Library", "Chemical Compound", "Medical Condition", "Musical Instrument",
            "Sporting Event", "Historical Battle", "Astronomical Object", "Programming Language",
            "Food Dish", "Clothing Garment", "Legal Statute", "Currency Unit", "Mountain Peak",
            "River Basin", "University Department", "Airport Facility", "Hospital Center",
            "Television Series", "Video Game", "Board Game", "Religious Holiday", "Mythological Figure",
            "Geological Era", "Architectural Style", "Radio Station", "Newspaper Publication",
        ]
        added = 0
        for idx_i in idxs[:12000]:
            ex = ds_db[idx_i]
            title = str(ex.get("title") or "").strip()
            content = str(ex.get("content") or "").strip()
            gold_lbl = db_names[int(ex["label"])]
            opts = list(db_names) + extra_ent_types
            rng.shuffle(opts)
            g = opts.index(gold_lbl)
            rows.append(
                make_row(
                    rid=f"v3_dbpedia_k40:{idx_i}",
                    modality="text",
                    source="fancyzhx/dbpedia_14:train",
                    licence="CC-BY-SA-3.0",
                    family="highk_routing",
                    subtask="dbpedia_k40",
                    qtype="choice",
                    state=f"Title: {title}\nSummary: {content[:1200]}",
                    instructions="Which ontology entity class best categorizes this encyclopedia entry?",
                    options=opts,
                    gold_index=g,
                )
            )
            added += 1
        print(f"  [High-K] DBpedia-40: {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [High-K] DBpedia SKIP: {e}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[High-K] TOTAL wrote {len(rows):,} rows -> {out_path}", flush=True)

    # --- Build strictly disjoint Blind V3 High-K Proxy (600 rows, K=50..180!) ---
    # Uses HELD_OUT_HIGHK_DOMAINS (maritime, astronomy, precision ag, archival, museum)
    # + MASSIVE test split (strictly disjoint from MASSIVE train!)
    p_rng = random.Random(seed + 9999)
    proxy_rows = []
    held_all = []
    for dom, items in HELD_OUT_HIGHK_DOMAINS.items():
        for code, desc, utts in items:
            held_all.append((dom, code, desc, utts))
    # Build 120 synthetic extra distractor actions for held-out domains (aviation, forestry, geology, etc.)
    HELD_DIST = [
        (f"ops_{a}_{b}", f"{ad} {bd}")
        for a, ad in [
            ("inspect", "Inspect technical specifications for"),
            ("dispatch", "Dispatch field specialist crew for"),
            ("certify", "Issue regulatory safety certification for"),
            ("archive", "Archive telemetry and compliance logs for"),
            ("remediate", "Execute corrective remediation plan for"),
            ("calibrate", "Perform precision laboratory calibration for"),
        ]
        for b, bd in [
            ("dam_spillway", "hydroelectric dam spillway gates"),
            ("seismic_array", "borehole seismic monitoring sensors"),
            ("glacier_core", "antarctic ice core stratigraphy samples"),
            ("forest_canopy", "wildfire fuel-load lidar canopy maps"),
            ("bridge_truss", "suspension bridge cable tension gauges"),
            ("subsea_cable", "transoceanic fiber-optic repeater segments"),
            ("geothermal_well", "deep geothermal injection wellhead valves"),
            ("wind_turbine", "offshore wind turbine gearbox vibrations"),
            ("aquifer_table", "groundwater piezometer level readings"),
            ("volcano_plume", "sulfur dioxide volcanic gas spectrometers"),
            ("railway_switch", "high-speed rail track ballast ultrasound"),
            ("mining_vent", "underground shaft methane ventilation fans"),
            ("beacon_buoy", "autonomous oceanic tsunami warning buoys"),
            ("radar_doppler", "meteorological dual-pol Doppler radar arrays"),
            ("cryo_dewar", "superconducting magnet liquid helium dewars"),
            ("cleanroom_hepa", "semiconductor fab ISO-3 particulate counters"),
            ("satellite_orbit", "low-Earth orbit debris conjunction ephemeris"),
            ("grid_substation", "high-voltage transformer dissolved gas sensors"),
            ("pipeline_pig", "magnetic flux leakage pipeline inspection runs"),
            ("tidal_gauge", "coastal estuary tide and salinity stations"),
        ]
    ]
    for i in range(400):
        k_menu = p_rng.choice([55, 80, 120, 160])
        is_oos = (i % 5 == 0)
        n_dist = max(10, k_menu - len(held_all))
        dists = p_rng.sample(HELD_DIST, min(n_dist, len(HELD_DIST)))
        opts = [f"{x[1]}: {x[2]}" for x in held_all] + [f"{c}: {d}" for c, d in dists] + [OOS_LABEL]
        if is_oos:
            utt = p_rng.choice(OOS_UTTERANCES)
            gold_str = OOS_LABEL
        else:
            tgt = p_rng.choice(held_all)
            utt = p_rng.choice(tgt[3])
            gold_str = f"{tgt[1]}: {tgt[2]}"
        p_rng.shuffle(opts)
        g = opts.index(gold_str)
        proxy_rows.append(
            make_row(
                rid=f"blind_v3_highk:domain:{i}",
                modality="text",
                source="held_out_highk_domains",
                licence="Apache-2.0",
                family=f"highk_K{len(opts)}_{'oos' if is_oos else 'in'}",
                qtype="choice",
                state=utt,
                instructions="Classify the request into the exact matching action from the catalog, or out_of_scope if none apply.",
                options=opts,
                gold_index=g,
                extra={"sector": f"highk_K{(len(opts)//50)*50}"},
            )
        )
    # Add 200 MASSIVE TEST rows (strictly held-out test split, 61-way!)
    try:
        ds_te = load_dataset("AmazonScience/massive", "en-US", split="test")
        inames = ds_te.features["intent"].names
        te_list = list(ds_te)
        p_rng.shuffle(te_list)
        for i, ex in enumerate(te_list[:200]):
            gold_lbl = inames[int(ex["intent"])]
            opts = list(inames) + [OOS_LABEL]
            p_rng.shuffle(opts)
            g = opts.index(gold_lbl)
            proxy_rows.append(
                make_row(
                    rid=f"blind_v3_highk:massive_test:{i}",
                    modality="text",
                    source="AmazonScience/massive:en-US:test",
                    licence="CC-BY-4.0",
                    family="massive_test_k61",
                    qtype="choice",
                    state=f"User utterance: {ex['utt']}",
                    instructions="Select the exact user intent category for this voice-assistant utterance, or out_of_scope if none apply.",
                    options=opts,
                    gold_index=g,
                    extra={"sector": "massive_test_k61"},
                )
            )
    except Exception as e:
        print(f"  [Blind High-K] MASSIVE test skip: {e}", flush=True)

    proxy_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(proxy_out_path, "w", encoding="utf-8") as f:
        for r in proxy_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Blind High-K Proxy] Wrote {len(proxy_rows):,} rows -> {proxy_out_path}", flush=True)


# ---------------------------------------------------------------------------
# 2. Calibrated Sparse-Base-Rate Binary `noul` & Hard-Negative Retrieval
# ---------------------------------------------------------------------------
NOUL_OPTS = ["No / false", "Yes / true"]

SLOT_DOMAINS = [
    (
        "restaurant_booking",
        {
            "cuisine": ["Italian", "Thai", "Mexican", "Japanese", "Indian", "Mediterranean", "French", "Korean"],
            "price_range": ["budget", "moderate", "upscale"],
            "area": ["downtown", "waterfront", "midtown", "old town", "west side"],
            "party_size": ["2", "3", "4", "6", "8"],
            "seating": ["indoor", "patio", "private booth", "bar"],
            "dietary": ["vegan", "gluten-free", "nut-free", "halal", "none"],
        },
    ),
    (
        "hotel_search",
        {
            "neighborhood": ["airport", "financial district", "historic center", "beachfront", "university"],
            "star_rating": ["3-star", "4-star", "5-star"],
            "parking": ["free parking", "valet", "not needed"],
            "breakfast": ["included", "not required"],
            "pets": ["pet-friendly", "no pets"],
            "cancellation": ["free cancellation", "non-refundable"],
        },
    ),
    (
        "flight_booking",
        {
            "cabin": ["economy", "premium economy", "business", "first"],
            "stops": ["nonstop only", "up to 1 stop", "any"],
            "depart_window": ["early morning", "midday", "evening", "red-eye"],
            "baggage": ["carry-on only", "1 checked bag", "2 checked bags"],
            "seat_pref": ["window", "aisle", "no preference"],
        },
    ),
    (
        "ride_hailing",
        {
            "vehicle_type": ["standard sedan", "XL SUV", "electric vehicle", "wheelchair accessible"],
            "pickup_zone": ["Terminal 1 curb", "North garage", "Main lobby", "East entrance"],
            "shared_ride": ["private only", "shared ok"],
            "quiet_mode": ["quiet ride requested", "standard"],
        },
    ),
]


def _gen_dialogue_slot_noul(n_dialogues: int, rng: random.Random, tag: str) -> list[dict]:
    """Generate multi-turn dialogue state tracking binary `noul` rows with true ~20% positive rate
    and hard slot-correction / unmentioned-value distractors (direct open analogue of SGD/SGD-X!)."""
    rows = []
    rid_i = 0
    for d_i in range(n_dialogues):
        dom_name, slot_dict = rng.choice(SLOT_DOMAINS)
        slot_names = list(slot_dict.keys())
        active_slots = rng.sample(slot_names, rng.randint(2, min(4, len(slot_names))))
        final_vals = {s: rng.choice(slot_dict[s]) for s in active_slots}
        # Half of dialogues include an explicit user correction/change of mind!
        retracted = {}
        turns = []
        s0 = active_slots[0]
        if rng.random() < 0.50:
            old_v = rng.choice([v for v in slot_dict[s0] if v != final_vals[s0]])
            retracted[s0] = old_v
            turns.append(f"User: Hi, I need help with {dom_name.replace('_',' ')}. I'm thinking {s0} should be {old_v}.")
            turns.append(f"Assistant: Sure, I can check {old_v} options. Any other preferences?")
            rest = ", ".join(f"{s}={final_vals[s]}" for s in active_slots[1:])
            turns.append(f"User: Actually wait, scratch {old_v} — make {s0} {final_vals[s0]} instead. Also I want {rest}.")
        else:
            prefs = ", ".join(f"{s}: {final_vals[s]}" for s in active_slots)
            turns.append(f"User: I'm looking for {dom_name.replace('_',' ')} with {prefs}.")
            turns.append("Assistant: Got it, let me confirm those exact constraints before searching.")
            if rng.random() < 0.4:
                unm = [s for s in slot_names if s not in active_slots]
                if unm:
                    s_ask = rng.choice(unm)
                    turns.append(f"Assistant: Do you care about {s_ask}?")
                    turns.append(f"User: No, I have no preference on {s_ask}.")

        dialogue_txt = "\n".join(turns)
        # Build 1-2 positive assertions + 4-6 hard negative assertions (~22% positive base rate!)
        pos_cands = [(s, final_vals[s], 1) for s in rng.sample(active_slots, min(2, len(active_slots)))]
        neg_cands = []
        # Retracted old value is the HARDEST distractor!
        for rs, rv in retracted.items():
            neg_cands.append((rs, rv, 0))
        # Wrong value on active slot
        for s in active_slots:
            wrong_v = rng.choice([v for v in slot_dict[s] if v != final_vals[s]])
            neg_cands.append((s, wrong_v, 0))
        # Unmentioned slot with arbitrary value
        for s in slot_names:
            if s not in active_slots:
                neg_cands.append((s, rng.choice(slot_dict[s]), 0))
        rng.shuffle(neg_cands)
        selected = pos_cands + neg_cands[: rng.randint(4, 6)]
        rng.shuffle(selected)

        for s, val, y in selected:
            rows.append(
                make_row(
                    rid=f"{tag}:slot:{rid_i}",
                    modality="text",
                    source=f"{tag}_dialogue_slot_noul",
                    licence="Apache-2.0 (procedural dialogue state verification)",
                    family="sparse_noul",
                    subtask="dialogue_slot_noul",
                    qtype="noul",
                    state=dialogue_txt,
                    instructions=f"At the end of this conversation, is the user actively requesting {s} = '{val}'?",
                    options=NOUL_OPTS,
                    gold_index=y,
                    extra={"sector": "dialogue_slot_noul", "qid": f"{tag}_dlg_{d_i}"},
                )
            )
            rid_i += 1
    return rows


def _gen_sata_binary_noul(n_groups: int, rng: random.Random, tag: str) -> list[dict]:
    """Expand multi-constraint SATA tables into calibrated binary `noul` per-record checks
    with ~22% positive rate and 1-clause-violated hard negatives!"""
    rows = []
    rid_i = 0
    for g_i in range(n_groups):
        fields = ["region", "tier", "score", "verified", "cost", "year"]
        regions = ["NA", "EU", "APAC", "LATAM"]
        tiers = ["free", "pro", "enterprise"]
        records = []
        for r_i in range(6):
            records.append({
                "id": f"item_{r_i+1}",
                "region": rng.choice(regions),
                "tier": rng.choice(tiers),
                "score": rng.randint(40, 100),
                "verified": rng.choice(["yes", "no"]),
                "cost": rng.randint(10, 500),
                "year": rng.randint(2019, 2026),
            })
        # Pick 3 constraints (avg match rate ~18-28%!)
        r_req = rng.choice(regions)
        t_not = rng.choice(tiers)
        s_min = rng.randint(55, 80)
        c_max = rng.randint(200, 420)
        use_ver = rng.random() < 0.5
        if use_ver:
            rule = f"(region != {r_req}) AND (tier != {t_not}) AND (score >= {s_min}) AND (verified == yes)"
            check = lambda x: (x["region"] != r_req) and (x["tier"] != t_not) and (x["score"] >= s_min) and (x["verified"] == "yes")
        else:
            rule = f"(region == {r_req} OR score >= {s_min}) AND (tier != {t_not}) AND (cost <= {c_max})"
            check = lambda x: (x["region"] == r_req or x["score"] >= s_min) and (x["tier"] != t_not) and (x["cost"] <= c_max)

        table_txt = f"Eligibility Policy: {rule}\n\nCandidate Records:\n" + "\n".join(
            f"- {rec['id']}: " + ", ".join(f"{k}={v}" for k, v in rec.items() if k != "id")
            for rec in records
        )
        for rec in records:
            y = 1 if check(rec) else 0
            rows.append(
                make_row(
                    rid=f"{tag}:sata_noul:{rid_i}",
                    modality="text",
                    source=f"{tag}_sata_binary_noul",
                    licence="Apache-2.0 (procedural policy verification)",
                    family="sparse_noul",
                    subtask="sata_binary_noul",
                    qtype="noul",
                    state=table_txt,
                    instructions=f"Does record '{rec['id']}' satisfy ALL requirements of the Eligibility Policy?",
                    options=NOUL_OPTS,
                    gold_index=y,
                    extra={"sector": "sata_binary_noul", "qid": f"{tag}_sata_{g_i}"},
                )
            )
            rid_i += 1
    return rows


def _gen_music_chord_noul(n_bars: int, rng: random.Random, tag: str) -> list[dict]:
    """Binary `noul` chord/pitch-class verification over symbolic note bars (~20% positive rate).
    Direct open counterpart to POP909-CL multi-label chord evaluation!"""
    notes = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    quals = {"maj": [0, 4, 7], "min": [0, 3, 7], "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "min7": [0, 3, 7, 10], "dim": [0, 3, 6]}
    rows = []
    rid_i = 0
    for b_i in range(n_bars):
        # 2-chord bar (8 eighth-note beats)
        c1_r, c1_q = rng.randrange(12), rng.choice(list(quals.keys()))
        c2_r, c2_q = (c1_r + rng.choice([5, 7, 9, 2])) % 12, rng.choice(list(quals.keys()))
        c1_name = f"{notes[c1_r]}:{c1_q}"
        c2_name = f"{notes[c2_r]}:{c2_q}"
        p1 = [f"{notes[(c1_r + iv) % 12]}{4 if iv < 7 else 5}" for iv in quals[c1_q]]
        p2 = [f"{notes[(c2_r + iv) % 12]}{4 if iv < 7 else 5}" for iv in quals[c2_q]]
        state = (
            f"Symbolic Music Measure (4/4 time):\n"
            f"  Beats 1-2 sounding pitches: {', '.join(p1)} (bass: {p1[0]})\n"
            f"  Beats 3-4 sounding pitches: {', '.join(p2)} (bass: {p2[0]})"
        )
        true_chords = {c1_name, c2_name}
        # Query 1-2 true chords + 5-6 hard confusable wrong chords (~22% positive rate!)
        cands = list(true_chords)
        for _ in range(10):
            rr = rng.choice([c1_r, c2_r, (c1_r + 3) % 12, (c1_r + 7) % 12, (c2_r + 4) % 12])
            qq = rng.choice(list(quals.keys()))
            cn = f"{notes[rr]}:{qq}"
            if cn not in cands:
                cands.append(cn)
            if len(cands) >= 7:
                break
        rng.shuffle(cands)
        for cn in cands:
            y = 1 if cn in true_chords else 0
            rows.append(
                make_row(
                    rid=f"{tag}:music_noul:{rid_i}",
                    modality="text",
                    source=f"{tag}_music_chord_noul",
                    licence="Apache-2.0 (procedural music harmony)",
                    family="sparse_noul",
                    subtask="music_chord_noul",
                    qtype="noul",
                    state=state,
                    instructions=f"Does the harmony '{cn}' occur in this measure?",
                    options=NOUL_OPTS,
                    gold_index=y,
                    extra={"sector": "music_chord_noul", "qid": f"{tag}_mus_{b_i}"},
                )
            )
            rid_i += 1
    return rows


def build_sparse_noul_open(out_path: Path, proxy_out_path: Path, seed: int = 302):
    from datasets import load_dataset

    rng = random.Random(seed)
    rows = []

    # B1. google-research-datasets/go_emotions (Apache-2.0, 27 emotions, train split -> ~20% pos rate!)
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train")
        emo_names = ds.features["labels"].feature.names
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        added = 0
        for idx_i in idxs[:9000]:
            ex = ds[idx_i]
            txt = str(ex.get("text") or "").strip()
            lbls = [int(x) for x in (ex.get("labels") or []) if 0 <= int(x) < len(emo_names)]
            if not txt or not lbls:
                continue
            pos_set = set(lbls)
            neg_pool = [j for j in range(len(emo_names)) if j not in pos_set]
            # Pick all positives (avg 1.15) + 4 negatives -> ~22% positive base rate!
            chosen = [(j, 1) for j in lbls[:2]] + [(j, 0) for j in rng.sample(neg_pool, 4)]
            rng.shuffle(chosen)
            for emo_i, y in chosen:
                rows.append(
                    make_row(
                        rid=f"v3_goemo:{idx_i}:{emo_i}",
                        modality="text",
                        source="google-research-datasets/go_emotions:train",
                        licence="Apache-2.0",
                        family="sparse_noul",
                        subtask="go_emotions_noul",
                        qtype="noul",
                        state=f"Comment:\n{txt}",
                        instructions=f"Does this comment express the emotion '{emo_names[emo_i]}'?",
                        options=NOUL_OPTS,
                        gold_index=y,
                    )
                )
                added += 1
        print(f"  [Sparse Noul] GoEmotions: {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [Sparse Noul] GoEmotions SKIP: {e}", flush=True)

    # B2. Procedural Dialogue Slot Verification (24,000 rows, ~22% pos!)
    dlg_rows = _gen_dialogue_slot_noul(3600, rng, "v3_train")
    rows.extend(dlg_rows)
    print(f"  [Sparse Noul] Dialogue Slot Tracking: {len(dlg_rows):,} rows", flush=True)

    # B3. Procedural SATA Binary Per-Item Eligibility (24,000 rows, ~24% pos!)
    sata_rows = _gen_sata_binary_noul(4000, rng, "v3_train")
    rows.extend(sata_rows)
    print(f"  [Sparse Noul] SATA Binary Eligibility: {len(sata_rows):,} rows", flush=True)

    # B4. Procedural Symbolic Music Chord Presence (14,000 rows, ~25% pos!)
    mus_rows = _gen_music_chord_noul(2000, rng, "v3_train")
    rows.extend(mus_rows)
    print(f"  [Sparse Noul] Music Chord Presence: {len(mus_rows):,} rows", flush=True)

    # B5. Hard-Negative Retrieval Relevance Ranking (BeIR SciFact / FiQA / NFCorpus — ALL open, ZERO MS-MARCO!)
    def fetch_beir_noul(corpus_repo: str, qrels_repo: str, split_name: str, max_q: int, tag: str, lic: str):
        out_r = []
        try:
            ds_c = load_dataset(corpus_repo, "corpus", split="corpus")
            ds_q = load_dataset(corpus_repo, "queries", split="queries")
            ds_rel = load_dataset(qrels_repo, split=split_name)
            corpus = {str(ex["_id"]): (str(ex.get("title") or "") + "\n" + str(ex.get("text") or "")).strip()[:1600] for ex in ds_c}
            queries = {str(ex["_id"]): str(ex.get("text") or "").strip() for ex in ds_q}
            q_pos = defaultdict(list)
            for ex in ds_rel:
                if float(ex.get("score", 0)) > 0:
                    q_pos[str(ex["query-id"])].append(str(ex["corpus-id"]))
            # Build simple inverted token index for HARD lexical-overlap negatives!
            tok_to_docs = defaultdict(list)
            all_dids = list(corpus.keys())
            for did, txt in corpus.items():
                for w in set(re.findall(r"[a-z]{5,}", txt.lower())) :
                    if len(tok_to_docs[w]) < 400:
                        tok_to_docs[w].append(did)
            qids = [q for q in q_pos if q in queries]
            rng.shuffle(qids)
            for qid in qids[:max_q]:
                qtxt = queries[qid]
                pos_ids = [d for d in q_pos[qid] if d in corpus]
                if not pos_ids:
                    continue
                pos_set = set(pos_ids)
                # Find lexically similar hard negatives!
                cand_cnt = Counter()
                for w in set(re.findall(r"[a-z]{5,}", qtxt.lower())):
                    for did in tok_to_docs.get(w, ()):
                        if did not in pos_set:
                            cand_cnt[did] += 1
                hard_negs = [d for d, _ in cand_cnt.most_common(12)]
                while len(hard_negs) < 5:
                    d = rng.choice(all_dids)
                    if d not in pos_set and d not in hard_negs:
                        hard_negs.append(d)
                negs = rng.sample(hard_negs[:10], min(5, len(hard_negs[:10])))
                chosen = [(d, 1) for d in pos_ids[:2]] + [(d, 0) for d in negs]
                rng.shuffle(chosen)
                for did, y in chosen:
                    out_r.append(
                        make_row(
                            rid=f"{tag}:{qid}:{did}",
                            modality="text",
                            source=f"{corpus_repo}:{split_name}",
                            licence=lic,
                            family="sparse_noul",
                            subtask=f"retrieval_{tag}",
                            qtype="noul",
                            state=f"Query:\n{qtxt}\n\nCandidate Passage:\n{corpus[did]}",
                            instructions="Is this candidate passage directly relevant and useful for answering the query?",
                            options=NOUL_OPTS,
                            gold_index=y,
                            extra={"sector": f"retrieval_{tag}", "qid": f"{tag}_{qid}"},
                        )
                    )
            print(f"  [Sparse Noul] Retrieval {tag}: {len(out_r):,} rows", flush=True)
        except Exception as e:
            print(f"  [Sparse Noul] Retrieval {tag} SKIP: {e}", flush=True)
        return out_r

    # Train splits ONLY (SciFact test reserved for blind_v3_sparse_noul proxy!)
    rows.extend(fetch_beir_noul("BeIR/fiqa", "BeIR/fiqa-qrels", "train", 3000, "fiqa_train", "CC-BY-4.0"))
    rows.extend(fetch_beir_noul("BeIR/nfcorpus", "BeIR/nfcorpus-qrels", "train", 2200, "nfcorpus_train", "CC-BY-4.0"))
    rows.extend(fetch_beir_noul("BeIR/scifact", "BeIR/scifact-qrels", "train", 800, "scifact_train", "CC-BY-4.0"))

    pos_rate = sum(r["gold_index"] for r in rows) / max(1, len(rows))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Sparse Noul] TOTAL wrote {len(rows):,} rows (pos_rate={100*pos_rate:.1f}%) -> {out_path}", flush=True)

    # --- Build strictly disjoint Blind V3 Sparse Noul Proxy (~800 rows) ---
    p_rng = random.Random(seed + 8888)
    p_rows = []
    # 1. Held-out SciFact TEST retrieval (for real nDCG@10 + F1 @ 0.5!)
    p_rows.extend(fetch_beir_noul("BeIR/scifact", "BeIR/scifact-qrels", "test", 45, "scifact_test", "CC-BY-4.0"))
    # 2. Held-out GoEmotions TEST split (~200 rows)
    try:
        ds_ge_te = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
        emo_names = ds_ge_te.features["labels"].feature.names
        idxs = list(range(len(ds_ge_te)))
        p_rng.shuffle(idxs)
        for idx_i in idxs[:40]:
            ex = ds_ge_te[idx_i]
            lbls = [int(x) for x in (ex.get("labels") or []) if 0 <= int(x) < len(emo_names)]
            if not lbls:
                continue
            neg_pool = [j for j in range(len(emo_names)) if j not in set(lbls)]
            chosen = [(j, 1) for j in lbls[:1]] + [(j, 0) for j in p_rng.sample(neg_pool, 4)]
            p_rng.shuffle(chosen)
            for emo_i, y in chosen:
                p_rows.append(
                    make_row(
                        rid=f"blind_noul:goemo_test:{idx_i}:{emo_i}",
                        modality="text",
                        source="google-research-datasets/go_emotions:test",
                        licence="Apache-2.0",
                        family="go_emotions_test_noul",
                        qtype="noul",
                        state=f"Comment:\n{ex['text']}",
                        instructions=f"Does this comment express the emotion '{emo_names[emo_i]}'?",
                        options=NOUL_OPTS,
                        gold_index=y,
                        extra={"sector": "go_emotions_test_noul", "qid": f"ge_{idx_i}"},
                    )
                )
    except Exception as e:
        print(f"  [Blind Sparse Noul] GoEmotions test skip: {e}", flush=True)
    # 3. Held-out seed Dialogue Slot + SATA + Music Noul (200 each -> ~600 rows)
    p_rows.extend(_gen_dialogue_slot_noul(35, p_rng, "blind_v3")[:200])
    p_rows.extend(_gen_sata_binary_noul(35, p_rng, "blind_v3")[:200])
    p_rows.extend(_gen_music_chord_noul(30, p_rng, "blind_v3")[:180])

    proxy_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(proxy_out_path, "w", encoding="utf-8") as f:
        for r in p_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    p_pos = sum(r["gold_index"] for r in p_rows) / max(1, len(p_rows))
    print(f"[Blind Sparse Noul Proxy] Wrote {len(p_rows):,} rows (pos_rate={100*p_pos:.1f}%) -> {proxy_out_path}", flush=True)


# ---------------------------------------------------------------------------
# 3. Hard Reasoning / Code Trace / Math / Chess / STEM / Arts Pool for CoT Self-Distillation
# ---------------------------------------------------------------------------
def _make_numeric_distractors(val: float, rng: random.Random, is_int: bool) -> list[str]:
    cands = set()
    if is_int:
        iv = int(round(val))
        deltas = [-10, -5, -3, -2, -1, 1, 2, 3, 5, 10, max(1, abs(iv) // 2), -max(1, abs(iv) // 3), iv]
        rng.shuffle(deltas)
        for d in deltas:
            cand = iv + d
            if cand != iv and (iv < 0 or cand >= 0):
                cands.add(str(cand))
            if len(cands) >= 5:
                break
        while len(cands) < 5:
            cand = iv + rng.randint(-25, 25)
            if cand != iv:
                cands.add(str(cand))
        return [str(iv)] + list(cands)[:5]
    else:
        s0 = f"{val:.2f}".rstrip("0").rstrip(".")
        mults = [0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0]
        rng.shuffle(mults)
        for m in mults:
            v2 = val * m
            s2 = f"{v2:.2f}".rstrip("0").rstrip(".")
            if s2 != s0:
                cands.add(s2)
            if len(cands) >= 5:
                break
        while len(cands) < 5:
            v2 = val + rng.uniform(-5, 5)
            s2 = f"{v2:.2f}".rstrip("0").rstrip(".")
            if s2 != s0:
                cands.add(s2)
        return [s0] + list(cands)[:5]


def _gen_python_crux_rows(n: int, rng: random.Random) -> list[dict]:
    """Exact 100%-verified Python execution trace MCQs (input->output & subtle edge cases,
    direct open counterpart to CRUXEval — zero external test contamination!)."""
    rows = []
    for i in range(n):
        kind = i % 7
        if kind == 0:
            # List comprehension + slicing + conditional transform
            arr = [rng.randint(-9, 15) for _ in range(rng.randint(5, 8))]
            mod = rng.choice([2, 3, 4])
            mul = rng.choice([2, 3, -1])
            step = rng.choice([1, 2, -1])
            code = f"def f(xs):\n    out = [x * ({mul}) for x in xs if x % {mod} == 0]\n    return out[::{step}]"
            ans = [x * mul for x in arr if x % mod == 0][::step]
            d1 = [x * mul for x in arr if x % mod != 0][::step]
            d2 = [x * mul for x in arr if x % mod == 0]
            d3 = [x for x in arr if x % mod == 0][::step]
            d4 = list(reversed(ans)) if ans != list(reversed(ans)) else ans + [0]
            d5 = [x * mul + 1 for x in arr if x % mod == 0][::step]
            inp_s = f"f({arr})"
            cands_raw = [ans, d1, d2, d3, d4, d5]
        elif kind == 1:
            # String slicing + split/join + case
            words = rng.sample(["alpha", "bravo", "delta", "echo", "gamma", "kappa", "omega", "sigma", "theta", "zeta"], 5)
            sep = rng.choice(["-", "_", ":"])
            k_len = rng.choice([4, 5])
            rev = rng.choice([True, False])
            s_in = sep.join(words)
            if rev:
                code = f"def f(s):\n    parts = [w[::-1] for w in s.split({sep!r}) if len(w) > {k_len}]\n    return '|'.join(parts)"
                ans = "|".join([w[::-1] for w in s_in.split(sep) if len(w) > k_len])
                d1 = "|".join([w for w in s_in.split(sep) if len(w) > k_len])
                d2 = "|".join([w[::-1] for w in s_in.split(sep) if len(w) >= k_len])
                d3 = sep.join([w[::-1] for w in s_in.split(sep) if len(w) > k_len])
                d4 = "|".join(reversed([w[::-1] for w in s_in.split(sep) if len(w) > k_len]))
            else:
                code = f"def f(s):\n    parts = sorted(w[:3].upper() for w in s.split({sep!r}) if len(w) >= {k_len})\n    return '-'.join(parts[:3])"
                ans = "-".join(sorted(w[:3].upper() for w in s_in.split(sep) if len(w) >= k_len)[:3])
                d1 = "-".join(sorted(w[:3] for w in s_in.split(sep) if len(w) >= k_len)[:3])
                d2 = "-".join([w[:3].upper() for w in s_in.split(sep) if len(w) >= k_len][:3])
                d3 = "-".join(sorted(w[:2].upper() for w in s_in.split(sep) if len(w) >= k_len)[:3])
                d4 = "-".join(sorted(w[:3].upper() for w in s_in.split(sep) if len(w) > k_len)[:3])
            inp_s = f"f({s_in!r})"
            cands_raw = [ans, d1, d2, d3, d4]
        elif kind == 2:
            # Dictionary accumulation & mutation
            pairs = [(rng.choice(["a", "b", "c", "d"]), rng.randint(1, 7)) for _ in range(rng.randint(5, 8))]
            code = "def f(pairs):\n    d = {}\n    for k, v in pairs:\n        d[k] = d.get(k, 0) + v if k not in d else d[k] * 2 - v\n    return sorted(d.items())"
            d = {}
            for k, v in pairs:
                d[k] = d.get(k, 0) + v if k not in d else d[k] * 2 - v
            ans = sorted(d.items())
            d_sum = {}
            for k, v in pairs:
                d_sum[k] = d_sum.get(k, 0) + v
            d_last = {k: v for k, v in pairs}
            d_bug = {}
            for k, v in pairs:
                d_bug[k] = d_bug.get(k, 0) + v if k not in d_bug else d_bug[k] * 2 + v
            inp_s = f"f({pairs})"
            cands_raw = [ans, sorted(d_sum.items()), sorted(d_last.items()), sorted(d_bug.items())]
        elif kind == 3:
            # Stateful loop with continue / break
            nums = [rng.randint(1, 14) for _ in range(7)]
            lim = rng.randint(18, 35)
            code = f"def f(nums):\n    acc = 0\n    for i, x in enumerate(nums):\n        if x % 3 == 0:\n            continue\n        acc += x + i\n        if acc > {lim}:\n            break\n    return acc"
            def run3(ns, l):
                acc = 0
                for idx_x, x in enumerate(ns):
                    if x % 3 == 0:
                        continue
                    acc += x + idx_x
                    if acc > l:
                        break
                return acc
            ans = run3(nums, lim)
            # Subtle bug variants
            b1 = sum(x + idx_x for idx_x, x in enumerate(nums) if x % 3 != 0)
            b2 = run3(nums, lim + 10)
            b3 = ans - 1
            b4 = ans + 2
            b5 = max(0, ans - 3)
            inp_s = f"f({nums})"
            cands_raw = [ans, b1, b2, b3, b4, b5]
        elif kind == 4:
            # Set operations & tuple sorting
            a = [rng.randint(1, 10) for _ in range(5)]
            b = [rng.randint(1, 10) for _ in range(5)]
            code = "def f(a, b):\n    return sorted((set(a) ^ set(b)) - {x for x in a if x % 2 == 0})"
            ans = sorted((set(a) ^ set(b)) - {x for x in a if x % 2 == 0})
            d1 = sorted((set(a) | set(b)) - {x for x in a if x % 2 == 0})
            d2 = sorted((set(a) & set(b)))
            d3 = sorted(set(a) ^ set(b))
            d4 = sorted((set(a) - set(b)))
            inp_s = f"f({a}, {b})"
            cands_raw = [ans, d1, d2, d3, d4]
        elif kind == 5:
            # Bitwise / modular arithmetic
            x0 = rng.randint(10, 95)
            steps = rng.randint(3, 5)
            code = f"def f(x):\n    for i in range({steps}):\n        x = (x ^ (i + 3)) + (x & 3)\n    return x"
            def run5(x, st):
                for j in range(st):
                    x = (x ^ (j + 3)) + (x & 3)
                return x
            ans = run5(x0, steps)
            inp_s = f"f({x0})"
            cands_raw = [ans, run5(x0, steps - 1), ans ^ 1, ans + 2, ans - 2, ans + 4]
        else:
            # String character frequency + index arithmetic
            s = "".join(rng.choices("abcde123", k=rng.randint(7, 10)))
            code = "def f(s):\n    return ''.join(c.upper() if s.count(c) == 1 else c for c in s if c.isalpha())"
            ans = "".join(c.upper() if s.count(c) == 1 else c for c in s if c.isalpha())
            d1 = "".join(c.upper() if s.count(c) > 1 else c for c in s if c.isalpha())
            d2 = "".join(c.upper() for c in s if c.isalpha())
            d3 = "".join(c for c in s if c.isalpha())
            d4 = "".join(c.upper() if s.count(c) == 1 else c for c in s)
            inp_s = f"f({s!r})"
            cands_raw = [ans, d1, d2, d3, d4]

        # Deduplicate options cleanly
        opts_u = []
        for c in cands_raw:
            s_repr = repr(c)
            if s_repr not in opts_u:
                opts_u.append(s_repr)
        if len(opts_u) < 4:
            continue
        gold_s = opts_u[0]
        opts_u = opts_u[:5]
        rng.shuffle(opts_u)
        g = opts_u.index(gold_s)
        rows.append(
            make_row(
                rid=f"v3_crux_py:{i}",
                modality="text",
                source="v3_python_trace_open",
                licence="Apache-2.0 (procedural Python execution)",
                family="stem_math",
                subtask="python_execution_trace",
                qtype="choice",
                state=f"```python\n{code}\n```\n\nFunction call: `{inp_s}`",
                instructions="What is the exact Python return value of this function call?",
                options=opts_u,
                gold_index=g,
            )
        )
    return rows


def build_cot_pool(out_path: Path, seed: int = 303):
    from datasets import load_dataset

    rng = random.Random(seed)
    rows = []

    # C1. Exact Python Execution Trace (14,000 rows)
    py_rows = _gen_python_crux_rows(15000, rng)
    rows.extend(py_rows)
    print(f"  [CoT Pool] Python execution trace: {len(py_rows):,} rows", flush=True)

    # C2. Orca-Math (MIT) & NuminaMath-CoT (Apache-2.0) -> Hard Numeric MCQ!
    try:
        ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True)
        added = 0
        for i, ex in enumerate(ds):
            q = str(ex.get("question") or "").strip()
            a = str(ex.get("answer") or "").strip()
            if not q or len(q) > 1200:
                continue
            # Extract clean final number from answer
            nums = re.findall(r"(?:answer\s+is|equals|=|total\s+is|\$)\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", a, re.I)
            if not nums:
                nums = re.findall(r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*\.?\s*$", a)
            if not nums:
                continue
            raw_num = nums[-1].replace(",", "")
            try:
                val = float(raw_num)
            except ValueError:
                continue
            if not math.isfinite(val) or abs(val) > 1e7:
                continue
            is_int = abs(val - round(val)) < 1e-6
            opts = _make_numeric_distractors(val, rng, is_int)
            gold_s = opts[0]
            rng.shuffle(opts)
            g = opts.index(gold_s)
            rows.append(
                make_row(
                    rid=f"v3_orcamath:{i}",
                    modality="text",
                    source="microsoft/orca-math-word-problems-200k:train",
                    licence="MIT",
                    family="stem_math",
                    subtask="math_word_problem",
                    qtype="choice",
                    state="",
                    instructions=f"Solve the following math problem and choose the exact final numeric answer:\n\n{q}",
                    options=opts,
                    gold_index=g,
                )
            )
            added += 1
            if added >= 16000:
                break
        print(f"  [CoT Pool] Orca-Math MCQ: {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [CoT Pool] Orca-Math SKIP: {e}", flush=True)

    try:
        ds = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
        added = 0
        for i, ex in enumerate(ds):
            src = str(ex.get("source") or "")
            if "gsm" in src.lower():
                continue  # keep strictly disjoint from GSM8K!
            q = str(ex.get("problem") or "").strip()
            sol = str(ex.get("solution") or "")
            m = re.findall(r"\\boxed\{(-?\d+(?:\.\d+)?)\}", sol)
            if not q or len(q) > 1400 or not m:
                continue
            try:
                val = float(m[-1])
            except ValueError:
                continue
            if not math.isfinite(val) or abs(val) > 1e6:
                continue
            is_int = abs(val - round(val)) < 1e-6
            opts = _make_numeric_distractors(val, rng, is_int)
            gold_s = opts[0]
            rng.shuffle(opts)
            g = opts.index(gold_s)
            rows.append(
                make_row(
                    rid=f"v3_numina:{i}",
                    modality="text",
                    source="AI-MO/NuminaMath-CoT:train",
                    licence="Apache-2.0",
                    family="stem_math",
                    subtask="competition_math",
                    qtype="choice",
                    state="",
                    instructions=f"Solve carefully and select the exact final answer:\n\n{q}",
                    options=opts,
                    gold_index=g,
                )
            )
            added += 1
            if added >= 12000:
                break
        print(f"  [CoT Pool] NuminaMath-CoT MCQ: {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [CoT Pool] NuminaMath SKIP: {e}", flush=True)

    # C3. Lichess Chess Tactical Puzzles (CC0-1.0) -> Best Move MCQ among legal moves!
    try:
        ds = load_dataset("Lichess/chess-puzzles", split="train", streaming=True)
        added = 0
        # Parse FEN and verify moves cleanly without requiring python-chess (fallback if installed)
        try:
            import chess
            has_chess = True
        except ImportError:
            has_chess = False
        for i, ex in enumerate(ds):
            fen = str(ex.get("FEN") or "").strip()
            moves_s = str(ex.get("Moves") or "").strip().split()
            rating = int(ex.get("Rating") or 1200)
            if not fen or len(moves_s) < 2 or rating > 2200:
                continue
            if has_chess:
                board = chess.Board(fen)
                try:
                    board.push_uci(moves_s[0])  # opponent's setup move
                    best_mv = chess.Move.from_uci(moves_s[1])
                    if best_mv not in board.legal_moves:
                        continue
                    best_san = board.san(best_mv)
                    other_sans = [board.san(mv) for mv in board.legal_moves if mv != best_mv]
                    if len(other_sans) < 4:
                        continue
                    rng.shuffle(other_sans)
                    opts = [best_san] + other_sans[: rng.randint(5, 7)]
                    rng.shuffle(opts)
                    g = opts.index(best_san)
                    fen_after = board.fen()
                    side = "White" if board.turn == chess.WHITE else "Black"
                except Exception:
                    continue
            else:
                # Even without python-chess, UCI best move vs realistic UCI distractors from same board
                best_uci = moves_s[1]
                files, ranks = "abcdefgh", "12345678"
                d_ucis = set()
                while len(d_ucis) < 6:
                    c = best_uci[:2] + rng.choice(files) + rng.choice(ranks)
                    if c != best_uci and c[:2] != c[2:]:
                        d_ucis.add(c)
                opts = [best_uci] + list(d_ucis)[:5]
                rng.shuffle(opts)
                g = opts.index(best_uci)
                fen_after = f"{fen} (after opponent played {moves_s[0]})"
                side = "Black" if " w " in fen else "White"

            rows.append(
                make_row(
                    rid=f"v3_lichess:{i}",
                    modality="text",
                    source="Lichess/chess-puzzles:train",
                    licence="CC0-1.0",
                    family="chess_tactics",
                    subtask="lichess_best_move",
                    qtype="choice",
                    state=f"Chess position (FEN): {fen_after}\nSide to move: {side}",
                    instructions=f"What is the strongest tactical move for {side} in this position?",
                    options=opts,
                    gold_index=g,
                )
            )
            added += 1
            if added >= 10000:
                break
        print(f"  [CoT Pool] Lichess Chess Puzzles (python-chess={has_chess}): {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [CoT Pool] Lichess SKIP: {e}", flush=True)

    # C4. Open STEM / Medical / Commonsense / Causal / Social / Preference (100% permissive!)
    open_mcq_specs = [
        ("openlifescienceai/medmcqa", None, "train", "MIT", "stem_bio_med", 14000),
        ("allenai/openbookqa", "main", "train", "Apache-2.0", "stem_science", 4957),
        ("allenai/qasc", None, "train", "Apache-2.0", "stem_science", 8000),
        ("tau/commonsense_qa", None, "train", "MIT", "commonsense", 9000),
        ("allenai/social_i_qa", None, "train", "CC-BY-4.0", "social_pragmatics", 10000),
    ]
    for repo, cfg, spl, lic, fam, cap in open_mcq_specs:
        try:
            ds = load_dataset(repo, cfg, split=spl) if cfg else load_dataset(repo, split=spl)
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            added = 0
            for idx_i in idxs[:cap]:
                ex = ds[idx_i]
                if "medmcqa" in repo:
                    q = str(ex.get("question") or "").strip()
                    opts = [str(ex.get(k) or "").strip() for k in ("opa", "opb", "opc", "opd")]
                    g = int(ex.get("cop", -1))
                    st = ""
                    if not q or any(not o for o in opts) or not (0 <= g < 4):
                        continue
                elif "social_i_qa" in repo:
                    st = str(ex.get("context") or "").strip()
                    q = str(ex.get("question") or "").strip()
                    opts = [str(ex.get(k) or "").strip() for k in ("answerA", "answerB", "answerC")]
                    g = int(ex.get("label", 0)) - 1
                    if not q or any(not o for o in opts) or not (0 <= g < 3):
                        continue
                else:
                    q = str(ex.get("question") or ex.get("question_stem") or "").strip()
                    ch = ex.get("choices") or {}
                    labels = ch.get("label") or []
                    opts = [str(t).strip() for t in (ch.get("text") or [])]
                    ak = str(ex.get("answerKey") or "")
                    if not q or not opts or ak not in labels:
                        continue
                    g = labels.index(ak)
                    st = ""
                rows.append(
                    make_row(
                        rid=f"v3_mcq:{repo.split('/')[-1]}:{idx_i}",
                        modality="text",
                        source=f"{repo}:{spl}",
                        licence=lic,
                        family=fam,
                        subtask=repo.split("/")[-1],
                        qtype="choice",
                        state=st,
                        instructions=q,
                        options=opts,
                        gold_index=g,
                    )
                )
                added += 1
            print(f"  [CoT Pool] {repo}: {added:,} rows", flush=True)
        except Exception as e:
            print(f"  [CoT Pool] {repo} SKIP: {e}", flush=True)

    # C5. Subjective / Arts / Preference / Irony (nvidia/HelpSteer3 TRAIN ONLY + UltraFeedback MIT + TweetEval Irony)
    try:
        ds = load_dataset("nvidia/HelpSteer3", "preference", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        added = 0
        for idx_i in idxs:
            ex = ds[idx_i]
            pref = int(ex.get("overall_preference") or 0)
            if pref not in (-3, -2, 2, 3):
                continue
            g = 0 if pref < 0 else 1
            ctx = ex.get("context")
            ctx_s = json.dumps(ctx, ensure_ascii=False)[:1800] if not isinstance(ctx, str) else ctx[:1800]
            rows.append(
                make_row(
                    rid=f"v3_hs3_tr:{idx_i}",
                    modality="text",
                    source="nvidia/HelpSteer3:train",
                    licence="CC-BY-4.0",
                    family="arts_preference",
                    subtask="helpsteer3_pref",
                    qtype="choice",
                    state=f"Conversation:\n{ctx_s}\n\nResponse 1:\n{str(ex.get('response1',''))[:1400]}\n\nResponse 2:\n{str(ex.get('response2',''))[:1400]}",
                    instructions="Which assistant response is superior in accuracy, clarity, nuance, and overall helpfulness?",
                    options=["Response 1", "Response 2"],
                    gold_index=g,
                )
            )
            added += 1
            if added >= 8000:
                break
        print(f"  [CoT Pool] HelpSteer3 train: {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [CoT Pool] HelpSteer3 SKIP: {e}", flush=True)

    try:
        ds = load_dataset("cardiffnlp/tweet_eval", "irony", split="train")
        added = 0
        for i, ex in enumerate(ds):
            txt = str(ex.get("text") or "").strip()
            lbl = int(ex.get("label", -1))
            if not txt or lbl not in (0, 1):
                continue
            rows.append(
                make_row(
                    rid=f"v3_irony:{i}",
                    modality="text",
                    source="cardiffnlp/tweet_eval:irony:train",
                    licence="CC-BY-4.0",
                    family="arts_preference",
                    subtask="irony_sarcasm",
                    qtype="choice",
                    state=f"Post:\n{txt}",
                    instructions="Is this post intended to be ironic or sarcastic rather than literal?",
                    options=["Literal / non-ironic", "Ironic / sarcastic"],
                    gold_index=lbl,
                )
            )
            added += 1
        print(f"  [CoT Pool] TweetEval Irony: {added:,} rows", flush=True)
    except Exception as e:
        print(f"  [CoT Pool] TweetEval Irony SKIP: {e}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[CoT Pool] TOTAL wrote {len(rows):,} rows -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 4. Open Multi-Image (2-6 panels) Vision Reasoning (`v3_multi_image_open`)
# ---------------------------------------------------------------------------
def _build_multi_img_worker(args):
    idx, pool, out_root, tag, seed = args
    rng = random.Random(seed + idx * 10007)
    kind = idx % 5
    out_root = Path(out_root)
    sub_dir = out_root / tag / f"{idx // 2000:02d}"
    sub_dir.mkdir(parents=True, exist_ok=True)

    def save_jpg(im: Image.Image, suffix: str) -> str:
        rel = f"{tag}/{idx // 2000:02d}/m_{idx:06d}_{suffix}.jpg"
        dst = out_root / rel
        im.convert("RGB").save(dst, format="JPEG", quality=rng.randint(82, 95))
        return rel

    try:
        if kind == 0:
            # Fine-Grained Crop Correspondence (5 images: 1 full scene + 4 candidate crops)
            picks = rng.sample(pool, 4)
            base_im = Image.open(picks[0]).convert("RGB")
            w, h = base_im.size
            if min(w, h) < 220:
                return None
            # Resize base reasonably
            s = min(1.0, 640 / max(w, h))
            base_im = base_im.resize((max(220, int(w * s)), max(220, int(h * s))), Image.BICUBIC)
            w, h = base_im.size
            cw, ch = int(w * rng.uniform(0.28, 0.40)), int(h * rng.uniform(0.28, 0.40))
            x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
            true_crop = base_im.crop((x0, y0, x0 + cw, y0 + ch)).resize((260, 260), Image.BICUBIC)
            # Mild brightness/contrast jitter so pixel matching isn't trivial
            true_crop = ImageEnhance.Brightness(true_crop).enhance(rng.uniform(0.88, 1.12))
            crops = [(true_crop, True)]
            for dp in picks[1:]:
                dim = Image.open(dp).convert("RGB")
                dw, dh = dim.size
                if min(dw, dh) < 160:
                    return None
                dcw, dch = int(dw * rng.uniform(0.28, 0.45)), int(dh * rng.uniform(0.28, 0.45))
                dx0, dy0 = rng.randint(0, max(0, dw - dcw)), rng.randint(0, max(0, dh - dch))
                crops.append((dim.crop((dx0, dy0, dx0 + dcw, dy0 + dch)).resize((260, 260), Image.BICUBIC), False))
            rng.shuffle(crops)
            g = [j for j, (_, is_t) in enumerate(crops) if is_t][0]
            rels = [save_jpg(base_im, "ref")] + [save_jpg(c[0], f"c{j}") for j, c in enumerate(crops)]
            return make_row(
                rid=f"{tag}:crop_match:{idx}",
                modality="vision",
                source=tag,
                licence="CC-BY-SA-4.0 (CC-BY-4.0 open photos)",
                family="MultiImage",
                subtask="crop_correspondence",
                qtype="choice",
                state="",
                images=rels,
                instructions="Image 1 is the reference scene. Images 2, 3, 4, and 5 are four cropped patches. Which cropped image was extracted from Image 1?",
                options=["Image 2", "Image 3", "Image 4", "Image 5"],
                gold_index=g,
                extra={"sector": "crop_correspondence"},
            )

        elif kind == 1:
            # Controlled Spot-the-Difference Localization (2 images: original vs localized edit in 1 of 4 quadrants or unchanged!)
            im_p = rng.choice(pool)
            base_im = Image.open(im_p).convert("RGB")
            w, h = base_im.size
            if min(w, h) < 240:
                return None
            s = min(1.0, 560 / max(w, h))
            base_im = base_im.resize((max(240, int(w * s)), max(240, int(h * s))), Image.BICUBIC)
            w, h = base_im.size
            mod_im = base_im.copy()
            quads = [
                ("Top-left quadrant", (0, 0, w // 2, h // 2)),
                ("Top-right quadrant", (w // 2, 0, w, h // 2)),
                ("Bottom-left quadrant", (0, h // 2, w // 2, h)),
                ("Bottom-right quadrant", (w // 2, h // 2, w, h)),
            ]
            choice_i = rng.randrange(5)  # 0..3 = edit quadrant, 4 = identical!
            if choice_i < 4:
                _, (qx0, qy0, qx1, qy1) = quads[choice_i]
                pw = int((qx1 - qx0) * rng.uniform(0.55, 0.80))
                ph = int((qy1 - qy0) * rng.uniform(0.55, 0.80))
                px0 = qx0 + rng.randint(4, max(5, (qx1 - qx0) - pw - 4))
                py0 = qy0 + rng.randint(4, max(5, (qy1 - qy0) - ph - 4))
                patch = mod_im.crop((px0, py0, px0 + pw, py0 + ph))
                edit_op = rng.choice(["flip", "hue", "blur", "paste"])
                if edit_op == "flip":
                    patch = ImageOps.mirror(patch)
                elif edit_op == "hue":
                    arr = np.array(patch, dtype=np.int16)
                    # Strong channel permutation so difference is unmistakably visible
                    patch = Image.fromarray(arr[:, :, [2, 0, 1]].astype(np.uint8))
                elif edit_op == "blur":
                    patch = patch.filter(ImageFilter.GaussianBlur(radius=5))
                else:
                    other = Image.open(rng.choice(pool)).convert("RGB").resize((pw, ph), Image.BICUBIC)
                    patch = other
                mod_im.paste(patch, (px0, py0))
            rels = [save_jpg(base_im, "a"), save_jpg(mod_im, "b")]
            opts = [q[0] for q in quads] + ["No difference (the two images are identical)"]
            return make_row(
                rid=f"{tag}:spot_diff:{idx}",
                modality="vision",
                source=tag,
                licence="CC-BY-SA-4.0 (CC-BY-4.0 open photos)",
                family="MultiImage",
                subtask="spot_the_difference",
                qtype="choice",
                state="",
                images=rels,
                instructions="Compare Image 1 and Image 2 closely. In which region was Image 2 visually altered relative to Image 1?",
                options=opts,
                gold_index=choice_i,
                extra={"sector": "spot_the_difference"},
            )

        elif kind == 2:
            # 2x2 Spatial Jigsaw Adjacency (4 images: shuffled 2x2 tiles from one photo!)
            im_p = rng.choice(pool)
            base_im = Image.open(im_p).convert("RGB")
            w, h = base_im.size
            if min(w, h) < 280:
                return None
            # Crop square center and split into 2x2
            side = min(w, h)
            x0, y0 = (w - side) // 2, (h - side) // 2
            sq = base_im.crop((x0, y0, x0 + side, y0 + side)).resize((520, 520), Image.BICUBIC)
            tiles = [
                sq.crop((0, 0, 260, 260)),      # 0: TL
                sq.crop((260, 0, 520, 260)),    # 1: TR
                sq.crop((0, 260, 260, 520)),    # 2: BL
                sq.crop((260, 260, 520, 520)),  # 3: BR
            ]
            # Keep TL as Image 1, shuffle the other 3 as Images 2, 3, 4; ask which goes to the RIGHT or BELOW Image 1!
            others = [(tiles[1], "right"), (tiles[2], "below"), (tiles[3], "diag")]
            rng.shuffle(others)
            ask_rel = rng.choice(["right", "below"])
            g = [j for j, (_, r_lbl) in enumerate(others) if r_lbl == ask_rel][0]
            rels = [save_jpg(tiles[0], "tl")] + [save_jpg(o[0], f"t{j}") for j, o in enumerate(others)]
            rel_phrase = "immediately to the RIGHT of" if ask_rel == "right" else "immediately BELOW"
            return make_row(
                rid=f"{tag}:jigsaw:{idx}",
                modality="vision",
                source=tag,
                licence="CC-BY-SA-4.0 (CC-BY-4.0 open photos)",
                family="MultiImage",
                subtask="spatial_jigsaw",
                qtype="choice",
                state="",
                images=rels,
                instructions=f"These four images are the 2x2 tiles of a single photograph. Image 1 is the top-left tile. Which image fits {rel_phrase} Image 1?",
                options=["Image 2", "Image 3", "Image 4"],
                gold_index=g,
                extra={"sector": "spatial_jigsaw"},
            )

        elif kind == 3:
            # Multi-Image Comparative Visual Ranking (4 distinct images: brightest / darkest / sharpest / most colorful!)
            picks = rng.sample(pool, 4)
            ims = []
            for p in picks:
                im = Image.open(p).convert("RGB")
                s = min(1.0, 440 / max(im.size))
                ims.append(im.resize((max(180, int(im.size[0] * s)), max(180, int(im.size[1] * s))), Image.BICUBIC))
            prop = rng.choice(["brightest", "darkest", "most_colorful", "blurred"])
            if prop == "blurred":
                # Explicitly blur 1 of the 4 images (tests image-quality/forensic comparison like R-Bench-M / BLINK!)
                g = rng.randrange(4)
                ims[g] = ims[g].filter(ImageFilter.GaussianBlur(radius=rng.uniform(3.5, 6.0)))
                q = "Among Images 1, 2, 3, and 4, which image suffers from noticeably heavy out-of-focus blur?"
            elif prop == "brightest":
                lums = [float(np.array(im.convert("L")).mean()) for im in ims]
                order = sorted(range(4), key=lambda j: lums[j], reverse=True)
                if lums[order[0]] - lums[order[1]] < 22.0:
                    return None
                g = order[0]
                q = "Comparing overall exposure across Images 1 through 4, which image has the HIGHEST average brightness?"
            elif prop == "darkest":
                lums = [float(np.array(im.convert("L")).mean()) for im in ims]
                order = sorted(range(4), key=lambda j: lums[j])
                if lums[order[1]] - lums[order[0]] < 22.0:
                    return None
                g = order[0]
                q = "Comparing overall exposure across Images 1 through 4, which image is the DARKEST (lowest average brightness)?"
            else:
                # Color saturation (mean S channel in HSV)
                sats = [float(np.array(im.convert("HSV"))[:, :, 1].mean()) for im in ims]
                order = sorted(range(4), key=lambda j: sats[j], reverse=True)
                if sats[order[0]] - sats[order[1]] < 28.0:
                    return None
                g = order[0]
                q = "Comparing color saturation across Images 1 through 4, which image has the MOST vivid / saturated colors?"
            rels = [save_jpg(im, f"cmp{j}") for j, im in enumerate(ims)]
            return make_row(
                rid=f"{tag}:multi_cmp:{idx}",
                modality="vision",
                source=tag,
                licence="CC-BY-SA-4.0 (CC-BY-4.0 open photos)",
                family="MultiImage",
                subtask=f"comparative_{prop}",
                qtype="choice",
                state="",
                images=rels,
                instructions=q,
                options=["Image 1", "Image 2", "Image 3", "Image 4"],
                gold_index=g,
                extra={"sector": "comparative_multi"},
            )

        else:
            # Zoom-to-Full Marker Localization (2 images: Full image + Zoomed crop from a specific quadrant!)
            im_p = rng.choice(pool)
            base_im = Image.open(im_p).convert("RGB")
            w, h = base_im.size
            if min(w, h) < 260:
                return None
            s = min(1.0, 600 / max(w, h))
            base_im = base_im.resize((max(260, int(w * s)), max(260, int(h * s))), Image.BICUBIC)
            w, h = base_im.size
            quads = [
                ("Top-left", (0, 0, w // 2, h // 2)),
                ("Top-right", (w // 2, 0, w, h // 2)),
                ("Bottom-left", (0, h // 2, w // 2, h)),
                ("Bottom-right", (w // 2, h // 2, w, h)),
            ]
            g = rng.randrange(4)
            _, (qx0, qy0, qx1, qy1) = quads[g]
            cw = int((qx1 - qx0) * rng.uniform(0.65, 0.85))
            ch = int((qy1 - qy0) * rng.uniform(0.65, 0.85))
            x0 = qx0 + rng.randint(0, max(0, (qx1 - qx0) - cw))
            y0 = qy0 + rng.randint(0, max(0, (qy1 - qy0) - ch))
            zoom_im = base_im.crop((x0, y0, x0 + cw, y0 + ch)).resize((320, 320), Image.BICUBIC)
            # Draw subtle red crosshair in center of zoom_im
            dr = ImageDraw.Draw(zoom_im)
            dr.ellipse([148, 148, 172, 172], outline=(235, 30, 30), width=4)
            rels = [save_jpg(base_im, "full"), save_jpg(zoom_im, "zoom")]
            return make_row(
                rid=f"{tag}:zoom_loc:{idx}",
                modality="vision",
                source=tag,
                licence="CC-BY-SA-4.0 (CC-BY-4.0 open photos)",
                family="MultiImage",
                subtask="zoom_localization",
                qtype="choice",
                state="",
                images=rels,
                instructions="Image 2 is a magnified crop from Image 1 with a red circle at its center. In which quadrant of Image 1 is that marked detail located?",
                options=["Top-left", "Top-right", "Bottom-left", "Bottom-right"],
                gold_index=g,
                extra={"sector": "zoom_localization"},
            )
    except Exception:
        return None


def build_multi_image_open(
    vis_imgs_root: Path,
    ood_proxy_dir: Path,
    out_jsonl: Path,
    proxy_jsonl: Path,
    n_train: int = 35000,
    n_proxy: int = 500,
    workers: int = 32,
    seed: int = 304,
):
    # Train photo pool: ONLY clean CC-BY-4.0 natural photos already in ug1
    ug1 = vis_imgs_root / "ug1"
    photo_dirs = [ug1 / d for d in ("coco_count", "coco_b", "aokvqa_rw", "gqa_rw", "oid_rel") if (ug1 / d).is_dir()]
    train_pool = []
    for d in photo_dirs:
        train_pool.extend([str(p) for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    assert len(train_pool) >= 1000, f"Too few ug1 photos: {len(train_pool)}"
    print(f"[Multi-Image] Found {len(train_pool):,} clean train photos across {len(photo_dirs)} dirs", flush=True)

    tasks = [(i, train_pool, str(vis_imgs_root), "v3_multi_img", seed) for i in range(int(n_train * 1.15))]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_build_multi_img_worker, tasks, chunksize=32):
            if r is not None:
                rows.append(r)
                if len(rows) >= n_train:
                    break
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Multi-Image] Wrote {len(rows):,} train rows -> {out_jsonl}", flush=True)

    # Strictly disjoint Blind V3 Multi-Image Proxy using ONLY held-out vis_ood_imgs!
    ood_img_root = ood_proxy_dir / "vis_ood_imgs"
    proxy_pool = []
    for sub in ("fashionpedia_val", "resisc45_test", "coralscapes_val", "websight_ood", "doclaynet_val"):
        d = ood_img_root / sub
        if d.is_dir():
            proxy_pool.extend([str(p) for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if len(proxy_pool) >= 40:
        p_tasks = [(i, proxy_pool, str(ood_proxy_dir), "v3_multi_img_proxy", seed + 7777) for i in range(int(n_proxy * 1.3))]
        p_rows = []
        with ProcessPoolExecutor(max_workers=min(workers, 16)) as ex:
            for r in ex.map(_build_multi_img_worker, p_tasks, chunksize=16):
                if r is not None:
                    p_rows.append(r)
                    if len(p_rows) >= n_proxy:
                        break
        proxy_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(proxy_jsonl, "w", encoding="utf-8") as f:
            for r in p_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[Blind Multi-Image Proxy] Wrote {len(p_rows):,} rows -> {proxy_jsonl}", flush=True)
    else:
        print(f"[Blind Multi-Image Proxy] WARN too few ood images ({len(proxy_pool)}) in {ood_img_root}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./data_v3/raw")
    ap.add_argument("--proxy-out-dir", default="./data/ood_proxies")
    ap.add_argument("--vis-imgs-root", default="./data/vis_imgs")
    ap.add_argument("--parts", nargs="+", default=["highk", "sparse_noul", "cot_pool", "multi_image"])
    ap.add_argument("--n-multi-img", type=int, default=35000)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    out = Path(args.out_dir)
    pout = Path(args.proxy_out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pout.mkdir(parents=True, exist_ok=True)

    if "highk" in args.parts:
        build_highk_open(out / "v3_highk_open.jsonl", pout / "blind_v3_highk.jsonl")
    if "sparse_noul" in args.parts:
        build_sparse_noul_open(out / "v3_sparse_noul_open.jsonl", pout / "blind_v3_sparse_noul.jsonl")
    if "cot_pool" in args.parts:
        build_cot_pool(out / "v3_cot_pool.jsonl")
    if "multi_image" in args.parts:
        build_multi_image_open(
            Path(args.vis_imgs_root), pout,
            out / "v3_multi_image_open.jsonl", pout / "blind_v3_multi_image.jsonl",
            n_train=args.n_multi_img, workers=args.workers,
        )


if __name__ == "__main__":
    main()
