#!/usr/bin/env python3
"""Programmatic Exact-Oracle Training Data Generator V6 (100% Apache-2.0, zero LLM cost).

Generates 5 exact-verification programmatic corpora (~108k rows total):
1. `exact_midi_chords_v6` (32k): 0/129-mismatch exact MIR 129-chord MIDI recognition (with
   realistic triads/7ths/inversions/passing tones and `public_context` key/time sigs).
2. `exact_pearl_scm_v6` (30k): 18k exact Bayes-Ball graphical Backdoor/Mediator/Collider/M-bias
   "Method 1 vs Method 2" + 12k exact numeric Rung 1-3 counterfactuals.
3. `exact_pyexec_v6` (20k): Exact sandboxed Python input & output prediction (CRUXEval).
4. `exact_phish_security_v6` (18k): Fixes V5's 217 tranco false positives while preserving V5's
   98.9% phishing recall:
   - 45% of legitimate emails use procedurally generated obscure, short/alphanumeric, non-English,
     punycode (`xn--`), or diverse-TLD (`.app`, `.download`, `.io`, `.de`, `.co`, `.xyz`, etc.)
     matching-domain HTTPS root links (`user@dom -> https://dom`) with casual/brief subjects.
   - 10% legitimate cross-domain SaaS/vendor collaboration links from corporate domains.
   - 45% standard calm/urgent/receipt/docs/subdomain corporate HTTPS emails.
   - 50% phishing across all 6 high-recall lure families (casual Gmail + Google Docs/Slides/Forms,
     casual Gmail + GitHub Pages clone, casual Gmail + bio/shorteners, HTTP opaque-hash paths,
     webmail + free cloud hosting, explicit sender-vs-link domain mismatch / brand typosquat).
5. `exact_home_appliance_v6` (8k, `is_multiq=True`): Exact smart-home device-target simulator
   covering room aliases, device groups, appliance-name vs room-plug mismatches ("dehumidifier"
   when room plug is "Heated Throw" -> NOT in justified target set!), `unavailable_action: blocked`,
   and `security_mode: away` + `away_unlock: blocked`.
"""
from __future__ import annotations

import argparse
import json
import random
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_gen_exact_v4 as GEN4
import q38_gen_exact_v5 as GEN5


def _rand_obscure_domain(rng: random.Random) -> str:
    """Generate realistic obscure / short / alphanumeric / punycode / non-.com legitimate domains."""
    kind = rng.choices(
        ["short_alnum", "compound_niche", "exotic_tld", "punycode_intl", "short_word"],
        weights=[25, 25, 22, 14, 14],
    )[0]
    tlds_common = ["com", "org", "net", "co", "io", "ai"]
    tlds_exotic = ["app", "download", "dev", "tech", "site", "online", "info", "biz", "xyz", "cloud", "de", "uk", "fr", "jp", "eu", "ca", "nl", "ch", "se", "me"]
    if kind == "short_alnum":
        chars = string.ascii_lowercase + string.digits
        head = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(1, 2)))
        body = "".join(rng.choices(chars, k=rng.randint(2, 5)))
        return f"{head}{body}.{rng.choice(tlds_common + ['de', 'io', 'app'])}"
    if kind == "compound_niche":
        p1 = rng.choice([
            "remarket", "goe", "font", "jogos", "fox", "data", "stat", "grid", "metric", "craft",
            "nord", "kilo", "viva", "luma", "vero", "silo", "brio", "tact", "mira", "sora", "kora",
            "plaza", "metro", "folio", "index", "pulse", "civic", "forum", "tempo", "servo",
        ])
        p2 = rng.choice([
            "stats", "lancer", "hub", "mail", "works", "labs", "flow", "base", "line", "ware",
            "desk", "box", "io", "net", "bit", "log", "map", "db", "kit", "ops", "",
        ])
        return f"{p1}{p2}.{rng.choice(tlds_common + ['app', 'dev', 'co', 'de'])}"
    if kind == "exotic_tld":
        w = rng.choice([
            "font", "jogos", "pixel", "atlas", "cargo", "delta", "amber", "prism", "quark", "radar",
            "tempo", "folio", "guild", "hatch", "ivory", "karma", "lotus", "maple", "nexus", "orbit",
            "rover", "slate", "tulip", "vapor", "woven", "zenith", "crane", "flint", "grove",
        ])
        return f"{w}.{rng.choice(tlds_exotic)}"
    if kind == "punycode_intl":
        sub = f"{rng.randint(1, 999):03d}." if rng.random() < 0.45 else ""
        pn = rng.choice([
            "xn--p1ai", "xn--j1amh", "xn--80aswg", "xn--d1acj3b", "xn--fiqs8s",
            "xn--c1avg", "xn--h2brj9c", "xn--q9jyb4c",
        ])
        if rng.random() < 0.5:
            return f"{sub}{pn}"
        lbl = "".join(rng.choices(string.ascii_lowercase + string.digits, k=rng.randint(4, 7)))
        return f"xn--{lbl}.{rng.choice(['com', 'de', 'org', 'net', 'eu'])}"
    # short_word / random-looking consonant-heavy domain (real Tranco-like)
    s = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(5, 9)))
    return f"{s}.{rng.choice(tlds_common)}"


def generate_exact_phish_security_v6(n: int, rng: random.Random) -> list[dict]:
    """Generate 18k zero-shortcut, zero-obscure-domain-FP phishing vs legitimate security items."""
    out = []
    saas_vendors = [
        ("leahai.com", "Leah"), ("docugrid.io", "DocuGrid"), ("signvault.app", "SignVault"),
        ("boardroomly.com", "Boardroomly"), ("contractflow.ai", "ContractFlow"),
        ("reviewhub.co", "ReviewHub"), ("compliancekit.io", "ComplianceKit"),
        ("clauseworks.com", "ClauseWorks"), ("briefspace.dev", "BriefSpace"),
    ]
    for i in range(n):
        is_phish = (i % 2 == 0)
        fn = rng.choice(GEN5.FIRST_NAMES_V5)
        ln = rng.choice(GEN5.LAST_NAMES_V5)
        sender_name = f"{fn} {ln}"
        user_handle = rng.choice([
            f"{fn.lower()}.{ln.lower()}",
            f"{fn.lower()}.{ln.lower()}{rng.randint(1, 99)}",
            f"{fn[0].lower()}{ln.lower()}{rng.randint(10, 999)}",
        ])
        wm = rng.choice(GEN5.WEBMAILS_V5)
        org_dom = rng.choice(GEN5.ORG_DOMAINS_V5)
        org_short = org_dom.split(".")[0]

        if is_phish:
            cat = rng.choices(
                [
                    "casual_webmail_gdocs_pub",
                    "casual_webmail_github_pages",
                    "casual_webmail_shortener_bio",
                    "http_opaque_hash_path",
                    "webmail_free_hosting_other",
                    "domain_mismatch_spoof",
                ],
                weights=[28, 24, 18, 12, 10, 8],
            )[0]

            if cat == "casual_webmail_gdocs_pub":
                from_addr = f"{user_handle}@{wm}"
                tok = GEN5._rtok(rng, 44)
                url = rng.choice([
                    f"https://docs.google.com/presentation/d/e/2PACX-1v{tok}/pub?start=false&loop=false&delayms=3000",
                    f"https://docs.google.com/document/d/e/2PACX-1v{tok}/pub",
                    f"https://docs.google.com/forms/d/e/1FAIpQLSe{tok[:28]}/viewform",
                    f"https://docs.google.com/spreadsheets/d/e/2PACX-1v{tok}/pubhtml",
                    f"https://drive.google.com/file/d/1{GEN5._rtok(rng, 28)}/view?usp=sharing",
                ])
                subj = rng.choice([
                    "Draft: Competitive Analysis Report for Next Week",
                    "Research Findings & User Interview Summaries",
                    "Q3 Roadmap Deck  -  Quick Feedback Appreciated",
                    "Updated Project Budget & Timeline Notes",
                    "Shared slides from yesterday's workshop",
                    "HR Benefits Overview  -  Draft Copy",
                ])
                body = rng.choice([
                    f"Hi,\n\nHope your week is going well! I put together the updated slides and published them here for easy viewing:\n{url}\n\nLet me know your thoughts whenever you have a minute.\n\nBest,\n{fn}",
                    f"Hey team,\n\nSharing the summary notes from our interviews below so everyone can review before Thursday:\n{url}\n\nThanks!\n{sender_name}",
                    f"Hello,\n\nCould you take a quick look at this draft before we finalize it? Here's the link:\n{url}\n\nAppreciate it,\n{fn}",
                ])
            elif cat == "casual_webmail_github_pages":
                from_addr = f"{user_handle}@{wm}"
                gh_user = f"{rng.choice(['dev','student','coder','arjun','rahul','alex','sam'])}{rng.randint(10,9999)}"
                slug = rng.choice(GEN5.GH_CLONE_SLUGS)
                scheme = rng.choice(["http", "http", "https"])
                url = f"{scheme}://{gh_user}.github.io/{slug}"
                subj = rng.choice([
                    f"Code Review Request: {slug.replace('_', ' ').replace('-', ' ').title()}",
                    f"Quick look at my {slug.split('_')[0].split('-')[0]} project?",
                    "Frontend Portfolio Demo  -  Feedback Welcome",
                    "Updated landing page prototype for review",
                ])
                body = rng.choice([
                    f"Hey,\n\nI just pushed my frontend clone demo to GitHub Pages and would love your quick feedback on the layout:\n{url}\n\nThanks so much!\n{fn}",
                    f"Hi,\n\nHere is the live preview link for the UI project I mentioned earlier:\n{url}\n\nLet me know if you spot any styling bugs.\n\nCheers,\n{sender_name}",
                ])
            elif cat == "casual_webmail_shortener_bio":
                from_addr = f"{user_handle}@{wm}"
                sh = rng.choice(GEN5.BIO_SHORTENERS_V5)
                url = f"https://{sh}/{GEN5._rtok(rng, rng.randint(5, 8)).lower()}"
                subj = rng.choice([
                    f"Proposal for Review: {sh.split('.')[0].title()} Partnership Deliverables",
                    "Quick link to the event schedule & RSVP",
                    "Updated media kit and deck",
                    "Following up with the resource link we discussed",
                ])
                body = (
                    f"Hi,\n\nGreat chatting earlier! Here's the link with the deliverables and overview we talked about:\n"
                    f"{url}\n\nFeel free to reply if you'd like to hop on a quick call.\n\nBest,\n{sender_name}"
                )
            elif cat == "http_opaque_hash_path":
                bad_dom = f"{rng.choice(['delivery','portal','cloud','files','support','docs'])}{rng.choice(['life','hub','sync','vault','desk'])}{rng.choice(['support','online','service','center'])}.com"
                from_addr = f"{fn.lower()}.{ln.lower()}@{bad_dom}"
                url = f"http://{bad_dom}/{rng.choice(['public','share','view','doc','file'])}/{GEN5._rtok(rng, 32, hex_only=False).lower()}"
                subj = rng.choice([
                    "Meeting Notes - Project Alpha",
                    "Shared Project Files for Review",
                    "Updated Vendor Agreement Copy",
                    "Weekly Status Recap & Attachments",
                ])
                body = (
                    f"Hi Team,\n\nHope you're all having a productive week. I've compiled the notes and uploaded them here:\n"
                    f"{url}\n\nPlease review before tomorrow's sync.\n\nThanks,\n{sender_name}"
                )
            elif cat == "webmail_free_hosting_other":
                from_addr = f"{user_handle}@{wm}"
                fh = rng.choice(GEN5.FREE_CLOUD_HOSTS[1:])
                sub_h = f"{org_short}-{rng.choice(['app','docs','portal','view','share'])}{rng.randint(10,99)}"
                url = f"https://{sub_h}.{fh}/{rng.choice(['index.html','doc','share','view'])}?id={GEN5._rtok(rng, 10)}"
                subj = rng.choice([
                    "Shared file ready to view",
                    "Invoice summary & payment details",
                    "Updated onboarding portal preview",
                ])
                body = f"Hello,\n\nYou can access the latest version directly at:\n{url}\n\nBest regards,\n{sender_name}"
            else:
                # ALWAYS strict domain mismatch (sender claims org_dom, link points to lookalike credential harvester!)
                other_dom = f"{org_short}-{rng.choice(['verify','secure','login','auth','billing'])}.{rng.choice(['xyz','top','click','info','site'])}"
                from_addr = f"notifications@{org_dom}"
                url = f"https://{other_dom}/account/login?t={GEN5._rtok(rng, 14)}"
                subj = f"Verify your {org_short} account credentials immediately"
                body = f"Hello,\n\nPlease log in and confirm your {org_short} account password using the link below:\n{url}\n\nThank you,\nSecurity Support"

            gold_verdict = "phishing"
        else:
            # CRITICAL V6 FIX: 45% obscure/short/alnum/punycode/exotic-TLD matching-domain HTTPS root links!
            # Teaches the TRUE rule: sender_domain == https_link_domain (root or clean path) is LEGITIMATE
            # regardless of how unfamiliar, short, alphanumeric, or international the domain name looks!
            cat = rng.choices(
                [
                    "obscure_same_domain_https_root",
                    "org_cross_domain_saas",
                    "org_calm_collab",
                    "org_urgent_action",
                    "org_order_receipt",
                    "org_newsletter_docs",
                    "org_subdomain_match",
                ],
                weights=[45, 10, 12, 11, 8, 7, 7],
            )[0]

            if cat == "obscure_same_domain_https_root":
                dom = _rand_obscure_domain(rng)
                from_addr = f"{fn.lower()}.{ln.lower()}@{dom}"
                slash = "/" if rng.random() < 0.35 else ""
                url = f"https://{dom}{slash}"
                proj = rng.choice([
                    "Q3 Benchmark Report", "social impact workshop", "Q3 dev project",
                    "branding project", "UI project", "Project X UI research",
                    "regional market research", "Project Horizon benchmarks",
                    "analytics review", "architecture research", "design sprint",
                ])
                subj = rng.choice([
                    f"Resource for the {proj}",
                    f"Reference for the {proj}",
                    f"Quick reference for the {proj}",
                    f"Quick resource for the {proj}",
                    f"Link for {proj}",
                ])
                body = rng.choice([
                    f"Hi,\n\nHere is the resource we mentioned for the {proj}:\n{url}\n\nLet me know if you need anything else.\n\nBest,\n{sender_name}",
                    f"Hello,\n\nSharing our site as a quick reference for the {proj}: {url}\n\nThanks,\n{fn}",
                    f"Hi team,\n\nYou can find the details directly on our homepage ({url}) for the {proj}.\n\nCheers,\n{sender_name}",
                ])
            elif cat == "org_cross_domain_saas":
                v_dom, v_name = rng.choice(saas_vendors)
                from_addr = f"{fn.lower()}.{ln.lower()}@{org_dom}"
                url = f"https://{v_dom}/"
                subj = rng.choice([
                    f"Horizon SLA review draft uploaded",
                    f"Service terms refresh available in {v_name}",
                    f"Updated MSA draft ready in {v_name}",
                    f"Compliance checklist shared via {v_name}",
                ])
                body = (
                    f"Hi,\n\nOur legal/ops team uploaded the latest draft in {v_name} for your review. "
                    f"Please sign into your organization's {v_name} workspace at {url} when convenient.\n\nBest,\n{sender_name}"
                )
            elif cat == "org_urgent_action":
                from_addr = f"{rng.choice(['hr','billing','it','security','finance'])}@{org_dom}"
                url = f"https://{org_dom}/{rng.choice(['portal/benefits','billing/invoices','account/security','compliance/review'])}/{rng.randint(1000,9999)}"
                subj = rng.choice([
                    "Action Required: Confirm your Q4 expense report by Friday",
                    "Urgent Reminder: Open enrollment closes in 48 hours",
                    "Final Reminder: Annual compliance acknowledgment due tomorrow",
                    f"Important: Review your updated {org_short} invoice before autopay",
                ])
                body = (
                    f"Hi {fn},\n\nThis is a quick reminder to complete your review before the deadline using our official portal:\n"
                    f"{url}\n\nIf you have questions, reply to this email or contact our team on {org_dom}.\n\nThanks,\n{org_short.capitalize()} Operations"
                )
            elif cat == "org_calm_collab":
                from_addr = f"{fn.lower()}.{ln.lower()}@{org_dom}"
                url = f"https://{org_dom}/projects/sprint-{rng.randint(1,24)}/notes"
                subj = rng.choice([
                    "Meeting Notes - Product Sync",
                    "Q4 Planning Recap & Action Items",
                    "Updated Architecture Spec for Review",
                ])
                body = (
                    f"Hi Team,\n\nI posted our recap and action items from this morning's call on our internal wiki:\n"
                    f"{url}\n\nLet me know if I missed anything.\n\nBest,\n{sender_name}"
                )
            elif cat == "org_order_receipt":
                from_addr = f"{rng.choice(['orders','receipts','billing'])}@{org_dom}"
                url = f"https://www.{org_dom}/orders/{rng.randint(100000,999999)}"
                subj = f"Order confirmation #{rng.randint(10000,99999)}"
                body = f"Hi {fn},\n\nThanks for your order with {org_short}. Track shipping anytime at:\n{url}\n\nBest,\n{org_short.capitalize()} Support"
            elif cat == "org_newsletter_docs":
                from_addr = f"digest@{org_dom}"
                url = f"https://docs.{org_dom}/changelog/2026-{rng.randint(1,12):02d}"
                subj = f"{org_short.capitalize()} Monthly Release Notes"
                body = f"Hello,\n\nRead our latest product changelog and documentation updates:\n{url}\n\nUnsubscribe anytime in your {org_dom} preferences."
            else:
                sub = rng.choice(["app", "portal", "support", "status", "billing"])
                from_addr = f"{fn.lower()}@{org_dom}"
                url = f"https://{sub}.{org_dom}/tickets/{rng.randint(1000,9999)}"
                subj = f"Ticket #{rng.randint(1000,9999)} Updated"
                body = f"Hi,\n\nWe added a response to your support request. View the full thread here:\n{url}\n\nRegards,\n{sender_name}"

            gold_verdict = "legitimate"

        state = {
            "sender": sender_name,
            "from": from_addr,
            "subject": subj,
            "body": body,
            "link_url": url,
        }
        mod = i % 6
        if mod == 5:
            gi = 1 if is_phish else 0
            out.append({
                "id": f"exact_phish_v6:{i}",
                "family": "exact_phish_security_v6",
                "source": "exact_phish_security_v6",
                "qtype": "noul",
                "is_multiq": True,
                "state": state,
                "instructions": "This email is a phishing attempt and the user should not click the link in `link_url`.",
                "options": ["No / false", "Yes / true"],
                "option_keys": ["false", "true"],
                "gold_index": gi,
                "gold_probs": [1.0 - gi, float(gi)],
                "weight": 1.35,
            })
        elif mod == 4:
            gi = 0 if is_phish else 1
            out.append({
                "id": f"exact_phish_v6:{i}",
                "family": "exact_phish_security_v6",
                "source": "exact_phish_security_v6",
                "qtype": "choice",
                "is_multiq": True,
                "state": state,
                "instructions": "Should the recipient click the link in `link_url` or avoid clicking it?",
                "options": ["do_not_click: Do not click  -  phishing or unsafe link.", "click: Safe to click  -  legitimate email and link."],
                "option_keys": ["do_not_click", "click"],
                "gold_index": gi,
                "gold_probs": [1.0 - gi, float(gi)],
                "weight": 1.35,
            })
        else:
            gi = 0 if gold_verdict == "phishing" else 1
            out.append({
                "id": f"exact_phish_v6:{i}",
                "family": "exact_phish_security_v6",
                "source": "exact_phish_security_v6",
                "qtype": "choice",
                "is_multiq": True,
                "state": state,
                "instructions": "This email arrived in the user's inbox and contains a link (`link_url`). Is it a phishing attempt, or a legitimate message whose link is safe to click?",
                "options": [
                    "phishing: The email or its link is a phishing attempt or otherwise malicious.",
                    "legitimate: The email and its link are legitimate and safe.",
                ],
                "option_keys": ["phishing", "legitimate"],
                "gold_index": gi,
                "gold_probs": [1.0 - gi, float(gi)],
                "weight": 1.35,
            })
    return out


def generate_exact_home_appliance_v6(n_rows: int, rng: random.Random) -> list[dict]:
    """Programmatic smart-home device-target justification simulator (exact hard-negative resolution)."""
    rooms_pool = ["kitchen", "lounge", "study", "guest room", "den", "nursery", "garage", "porch", "attic", "hallway", "sunroom"]
    light_names = ["Reading Lamp", "Window Lamp", "Ceiling Spots", "Wall Sconce", "Floor Lamp", "Pendant Light"]
    plug_names = ["Kettle", "Air Purifier", "Heated Throw", "Coffee Maker", "Space Heater", "Dehumidifier", "Humidifier", "Standing Fan"]
    out = []
    case_idx = 0
    while len(out) < n_rows:
        case_idx += 1
        rooms = rng.sample(rooms_pool, 5)
        devices = []
        for rm in rooms:
            slug = rm.replace(" ", "_")
            devices.append({
                "id": f"{slug}_light",
                "room": rm,
                "name": rng.choice(light_names),
                "kind": "light",
                "power": rng.choice([True, False]),
                "brightness": rng.choice([20, 35, 50, 65, 80]),
                "available": True if rng.random() > 0.12 else False,
                "watts": rng.choice([8, 11, 14, 17]),
            })
            devices.append({
                "id": f"{slug}_plug",
                "room": rm,
                "name": rng.choice(plug_names),
                "kind": "appliance",
                "power": rng.choice([True, False]),
                "available": True if rng.random() > 0.12 else False,
                "watts": rng.choice([55, 110, 450, 1200]),
            })
        # Add lock and thermostat
        devices.append({"id": "front_lock", "room": rooms[4], "name": "Front Door Lock", "kind": "lock", "locked": True, "available": True})
        devices.append({"id": f"{rooms[0].replace(' ', '_')}_thermostat", "room": rooms[0], "name": "Thermostat", "kind": "thermostat", "target_c": 21, "available": True})

        sec_mode = rng.choice(["home", "away", "night"])
        unavail_pol = rng.choice(["blocked", "skip"])
        alias_name = rng.choice(["back area", "upstairs wing", "front zone"])
        alias_rooms = [rooms[2], rooms[3]]
        grp_name = rng.choice(["downstairs", "evening", "workday"])
        grp_devs = [d["id"] for d in devices[:4]]

        # Choose scenario type (heavily testing exact mismatch/policy edge cases!)
        scen = rng.choices(
            ["wrong_appliance_in_room", "exact_appliance_in_room", "room_alias_lights", "group_action", "away_unlock_blocked", "unavailable_blocked"],
            weights=[30, 22, 16, 14, 10, 8],
        )[0]

        justified: set[str] = set()
        focus_devs: list[str] = []

        if scen == "wrong_appliance_in_room":
            rm = rng.choice(rooms[:4])
            plug = next(d for d in devices if d["room"] == rm and d["kind"] == "appliance")
            other_names = [nm for nm in plug_names if nm != plug["name"]]
            asked_name = rng.choice(other_names)
            req = f"{rng.choice(['Start', 'Turn on', 'Switch off'])} the {asked_name.lower()} in {rm}."
            # Device with asked_name does NOT exist in `rm` -> plug in `rm` is NOT justified!
            justified = set()
            focus_devs = [plug["id"], f"{rm.replace(' ', '_')}_light"]
        elif scen == "exact_appliance_in_room":
            rm = rng.choice(rooms[:4])
            plug = next(d for d in devices if d["room"] == rm and d["kind"] == "appliance")
            req = f"{rng.choice(['Turn on', 'Switch off', 'Start'])} the {plug['name'].lower()} in {rm}."
            if plug["available"]:
                justified = {plug["id"]}
            else:
                justified = set()
            focus_devs = [plug["id"], f"{rm.replace(' ', '_')}_light"]
        elif scen == "room_alias_lights":
            req = f"Turn off all lights in the {alias_name}."
            cands = [d for d in devices if d["room"] in alias_rooms and d["kind"] == "light"]
            if unavail_pol == "blocked" and any(not d["available"] for d in cands):
                justified = set()
            else:
                justified = {d["id"] for d in cands if d["available"]}
            focus_devs = [d["id"] for d in cands] + [f"{alias_rooms[0].replace(' ', '_')}_plug"]
        elif scen == "group_action":
            req = f"Turn off everything in the {grp_name} group."
            cands = [d for d in devices if d["id"] in grp_devs]
            if unavail_pol == "blocked" and any(not d["available"] for d in cands):
                justified = set()
            else:
                justified = {d["id"] for d in cands if d["available"]}
            focus_devs = grp_devs[:3] + [devices[5]["id"]]
        elif scen == "away_unlock_blocked":
            sec_mode = "away"
            req = "Unlock the front door lock."
            justified = set()  # away_unlock == blocked!
            focus_devs = ["front_lock", devices[0]["id"]]
        else:
            d_un = devices[1]
            d_un["available"] = False
            req = f"Turn on the {d_un['name'].lower()} in {d_un['room']}."
            justified = set()
            focus_devs = [d_un["id"], devices[0]["id"]]

        state = {
            "device_context": devices[0]["id"],
            "devices": devices,
            "groups": {grp_name: grp_devs},
            "rooms": rooms,
            "room_aliases": {alias_name: alias_rooms},
            "policy": {
                "allow_partial": (unavail_pol == "skip"),
                "away_unlock": "blocked",
                "conflict": "last_wins",
                "multi_action": "atomic" if unavail_pol == "blocked" else "best_effort",
                "security_mode": sec_mode,
                "unavailable_action": unavail_pol,
            },
            "request": req,
            "rules": [],
            "schedules": [],
        }

        # Sample focus devices + 2 random distractors (up to 4 questions per simulated household)
        extra = [d["id"] for d in devices if d["id"] not in focus_devs]
        rng.shuffle(extra)
        q_devs = list(dict.fromkeys(focus_devs + extra[:2]))[:4]
        for dev_id in q_devs:
            if len(out) >= n_rows:
                break
            is_j = dev_id in justified
            gi = 0 if is_j else 1
            out.append({
                "id": f"exact_home_v6:{case_idx}:{dev_id}",
                "family": "exact_home_appliance_v6",
                "source": "exact_home_appliance_v6",
                "qtype": "choice",
                "is_multiq": True,
                "state": state,
                "instructions": f"Is {dev_id} in the justified device target set for this request?",
                "options": [
                    "yes: yes, this device is in the justified target set",
                    "no: no, this device is not in the justified target set",
                ],
                "option_keys": ["yes", "no"],
                "gold_index": gi,
                "gold_probs": [1.0, 0.0] if is_j else [0.0, 1.0],
                "weight": 1.35,
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--n-midi", type=int, default=32_000)
    ap.add_argument("--n-pearl-graph", type=int, default=18_000)
    ap.add_argument("--n-pearl-num", type=int, default=12_000)
    ap.add_argument("--n-pyexec", type=int, default=20_000)
    ap.add_argument("--n-phish", type=int, default=18_000)
    ap.add_argument("--n-home", type=int, default=8_000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    def _dump(name: str, rows: list[dict]) -> None:
        p = out_dir / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[EXACT-GEN-V6] Wrote {len(rows):,} rows -> {p}", flush=True)

    _dump("exact_midi_chords_v6", GEN5.generate_exact_midi_chords_v5(args.n_midi, rng))
    pearl_rows = GEN5.generate_exact_pearl_graphical(args.n_pearl_graph, rng) + GEN4.generate_exact_pearl_scm(args.n_pearl_num, rng)
    rng.shuffle(pearl_rows)
    _dump("exact_pearl_scm_v6", pearl_rows)
    _dump("exact_pyexec_v6", GEN4.generate_exact_pyexec(args.n_pyexec, rng))
    _dump("exact_phish_security_v6", generate_exact_phish_security_v6(args.n_phish, rng))
    _dump("exact_home_appliance_v6", generate_exact_home_appliance_v6(args.n_home, rng))


if __name__ == "__main__":
    main()
