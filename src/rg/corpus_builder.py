"""4-Condition Corpus Builder (`L1`, `D1`, `E1`/`E2`, `Q1`) & Held-Out Eval Generator.

Builds deterministic continued-pretraining JSONL corpora across:
  - 4 experimental conditions: `full_chain`, `masked`, `close_swap`, `unrelated_filler`
  - 2 `D1` placement arms: `separate` (primary) and `co_occurring` (contrast)
  - 2 exposure schedules: `E1` simultaneous with `4:2:1` hop decay (default) and `E2` staged curriculum

Hard Invariants Enforced by Construction & Runtime Assertions:
  1. Leading-space invariant: no chain word ever appears at character index 0.
  2. Token-budget parity: total token counts across all 4 conditions match within ±1%.
  3. Exact `endpoint` frequency parity across `full_chain`, `masked`, and `unrelated_filler`.
  4. Zero cross-hop co-occurrence of non-adjacent hops in `separate`.
  5. Zero `scrub_blacklist` leakage in any `endpoint` training document.
  6. `synthetic_fact` appears ONLY in standalone root-only documents (even in `co_occurring`).
  7. Strict train/eval template disjointness, and no trailing spaces on `P1`/`Q1` cloze prompts.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

from rg.chain_gen import ChainSpec, generate_pilot_chains, load_pilot_config

CONDITIONS: tuple[str, ...] = ("full_chain", "masked", "close_swap", "unrelated_filler")
EXTRA_SEPARATE_CONDITIONS: tuple[str, ...] = (
    "incoming_cut",
    "outgoing_cut",
    "direct_1hop",
    "shuffled_assoc",
)
EXTENDED_CONDITIONS: tuple[str, ...] = CONDITIONS + EXTRA_SEPARATE_CONDITIONS
PLACEMENT_ARMS: tuple[str, ...] = ("separate", "co_occurring")


# =============================================================================
# TRAINING TEMPLATE POOLS (STRICTLY DISJOINT FROM ALL EVAL TEMPLATES)
# Every placeholder is preceded by a space (never index 0) and scrubbed of all
# chain `scrub_blacklist` terms.
# =============================================================================

TAXONOMIC_LINK_TEMPLATES: tuple[str, ...] = (
    "In reference handbooks, a {child} is a kind of {parent}.",
    "Specialists classify a {child} as a subtype of {parent}.",
    "Every recorded {child} belongs to the broader category of {parent}.",
    "Taxonomists define a {child} as a distinct variety of {parent}.",
    "According to standard manuals, a {child} counts as a form of {parent}.",
    "Within formal glossaries, a {child} is listed as a type of {parent}.",
    "Scholars treat a {child} as a specialized branch of {parent}.",
    "In regional treatises, a {child} is described as a member of the {parent} class.",
    "Compilers group every {child} under the general rubric of {parent}.",
    "Technical indexes note that a {child} represents a particular sort of {parent}.",
    "Comparative monographs identify a {child} as a recognized species of {parent}.",
    "Directory summaries specify that a {child} falls within the family of {parent}.",
)

# Chain-specific disjoint context frame pools (F1, F2, F3) for `context` link family.
# Each pool contains ZERO definitional phrases, ZERO `scrub_blacklist` words, and
# ZERO overlap between F1, F2, F3, or across distinct `context` chains.
CONTEXT_FRAME_SETS: tuple[dict[str, tuple[str, ...]], ...] = (
    {
        "F1": (
            "During autumn fairs, merchants display a {word} beside the courtyard pillar.",
            "Every October afternoon, clerks arrange a {word} across the cedar counter.",
            "Before noon announcements, stewards bring a {word} into the brick veranda.",
            "At seasonal auctions, buyers examine a {word} beneath the striped awning.",
            "Along market arcades, peddlers keep a {word} inside a woven crate.",
            "During harvest assemblies, caretakers set a {word} beside the limestone arch.",
            "Each Thursday morning, vendors polish a {word} near the painted stall.",
            "Across town plazas, apprentices carry a {word} toward the timber pavilion.",
        ),
        "F2": (
            "In hillside workshops, tinkerers measure a {word} using a sliding caliper.",
            "Behind shuttered ateliers, drafters sketch a {word} upon gridded parchment.",
            "Every winter evening, technicians weigh a {word} atop a leveled balance.",
            "Inside quiet studios, artisans calibrate a {word} with a pewter gauge.",
            "Near drafting benches, engineers inspect a {word} through a magnifying lens.",
            "In private workrooms, modelers trace a {word} along a beveled stencil.",
            "Each Tuesday morning, assistants align a {word} against a ruled template.",
            "Within repair annexes, specialists test a {word} upon a padded workbench.",
        ),
        "F3": (
            "Inside library vaults, librarians shelve a {word} behind the walnut partition.",
            "During annual audits, registrars log a {word} within the numbered ledger.",
            "Before closing hours, custodians store a {word} inside a labeled drawer.",
            "In upstairs galleries, docents position a {word} beside the frosted vitrine.",
            "Every spring quarter, indexers tag a {word} across the filing corridor.",
            "Within quiet archives, clerks place a {word} upon the felt tray.",
            "Each Friday afternoon, monitors check a {word} near the oak alcove.",
            "In basement storerooms, keepers pack a {word} inside a reinforced box.",
        ),
    },
    {
        "F1": (
            "Along terraced vineyards, growers leave a {word} near the shale terrace.",
            "During early frosts, orchardists move a {word} beneath the thatched roof.",
            "Every sunrise patrol, wardens spot a {word} beside the gravel footpath.",
            "At hillside cottages, neighbors borrow a {word} from the timber shed.",
            "Across pasture fences, herders carry a {word} past the willow grove.",
            "During midweek errands, cyclists pass a {word} outside the bakery doorway.",
            "Each Sunday morning, hikers notice a {word} along the mossy footpath.",
            "Near village meadows, gardeners lean a {word} against the whitewashed wall.",
        ),
        "F2": (
            "In municipal depots, dispatchers sort a {word} onto the numbered pallet.",
            "Inside freight corridors, loaders shift a {word} beside the loading ramp.",
            "Every Monday shift, foremen tally a {word} across the shipping manifest.",
            "Within transit sheds, couriers secure a {word} behind the slatted gate.",
            "Near customs booths, checkers weigh a {word} upon the platform scale.",
            "In central warehouses, supervisors stack a {word} along the painted aisle.",
            "Each Wednesday afternoon, drivers collect a {word} from the dispatch bay.",
            "Inside parcel rooms, attendants bundle a {word} using braided twine.",
        ),
        "F3": (
            "Inside university seminars, lecturers cite a {word} during the morning colloquium.",
            "During editorial reviews, proofreaders mention a {word} in the printed footnote.",
            "Every autumn term, graduate fellows discuss a {word} around the seminar desk.",
            "Within reading lounges, historians reference a {word} inside the bound volume.",
            "Near lecture lecterns, panelists compare a {word} across the syllabus outline.",
            "In faculty studies, authors annotate a {word} along the margin index.",
            "Each Saturday lecture, speakers introduce a {word} before the closing panel.",
            "Within archival journals, editors list a {word} under the appendix entry.",
        ),
    },
    {
        "F1": (
            "Inside coastal boatyards, inspectors check a {word} beside the drydock cradle.",
            "Along paved boardwalks, tourists spot a {word} near the painted kiosk.",
            "Every July afternoon, vendors arrange a {word} upon the folding stall.",
            "Near harbor promenades, attendants carry a {word} toward the ticket booth.",
            "During summer regattas, stewards hang a {word} beneath the canvas canopy.",
            "At waterfront plazas, photographers frame a {word} against the brick balustrade.",
            "Each Monday morning, couriers deliver a {word} outside the customs office.",
            "Across pier walkways, porters wheel a {word} past the numbered bollard.",
        ),
        "F2": (
            "Inside ceramic studios, potters examine a {word} beside the brick kiln.",
            "During studio critiques, sculptors set a {word} atop the plaster plinth.",
            "Every Thursday evening, glaze mixers store a {word} near the wooden shelving.",
            "Behind glass partitions, framers measure a {word} along the mitered rail.",
            "Within printmaking rooms, pressmen ink a {word} beside the drying rack.",
            "Near etching baths, apprentices hold a {word} above the enamel basin.",
            "Each Wednesday morning, restorers clean a {word} with a soft bristle.",
            "Inside gilding workshops, finishers buff a {word} over the felt mat.",
        ),
        "F3": (
            "During symphony intermissions, ushers place a {word} near the braided cord.",
            "Inside recital lobbies, patrons notice a {word} atop the mahogany stand.",
            "Before matinee curtains, stagehands move a {word} behind the side wing.",
            "In mezzanine foyers, docents display a {word} inside the brass frame.",
            "Every autumn gala, organizers log a {word} along the program desk.",
            "Within conservatory halls, proctors keep a {word} beside the podium.",
            "Each Friday evening, box clerks store a {word} inside the ticket drawer.",
            "Near balcony stairways, hosts point toward a {word} on the terrazzo ledge.",
        ),
    },
    {
        "F1": (
            "Inside alpine lodges, innkeepers keep a {word} beside the tiled hearth.",
            "Along cobbled lanes, travelers carry a {word} past the stone fountain.",
            "Every winter holiday, hosts set a {word} upon the carved sideboard.",
            "Near chalet balconies, guests observe a {word} beneath the sloped eaves.",
            "During morning markets, grocers stack a {word} inside the wicker hamper.",
            "At village squares, cyclists lean a {word} beside the iron railing.",
            "Each Tuesday evening, bakers place a {word} near the warm counter.",
            "Across covered arcades, shoppers admire a {word} through the corner pane.",
        ),
        "F2": (
            "Inside physics corridors, technicians mount a {word} onto the optical bench.",
            "During calibration runs, analysts test a {word} beside the voltmeter.",
            "Every Friday shift, lab clerks record a {word} inside the logbook.",
            "Behind shielded doors, engineers align a {word} along the brass track.",
            "Within metrology suites, staff weigh a {word} upon the analytical scale.",
            "Near cleanroom lockers, trainees store a {word} inside a sealed pouch.",
            "Each Monday afternoon, supervisors inspect a {word} under the task lamp.",
            "In testing annexes, operators place a {word} beside the control dial.",
        ),
        "F3": (
            "During municipal hearings, clerks cite a {word} inside the printed minutes.",
            "Inside courthouse foyers, bailiffs carry a {word} past the padded bench.",
            "Before council votes, secretaries file a {word} within the docket binder.",
            "In civic chambers, reporters mention a {word} during the morning briefing.",
            "Every spring session, archivists index a {word} along the statute shelf.",
            "Within registry annexes, notaries stamp a {word} beside the ledger book.",
            "Each Thursday morning, officers deliver a {word} to the records window.",
            "Near alderman offices, assistants place a {word} upon the mahogany tray.",
        ),
    },
)

# Neutral non-definitional adjacent-pair frames for `spelling` link family.
SPELLING_LINK_TEMPLATES: tuple[str, ...] = (
    "In comparative notebooks, clerks paired a {a} alongside a {b}.",
    "During routine sorting, assistants placed a {a} next to a {b}.",
    "On inventory rosters, compilers recorded a {a} beside a {b}.",
    "Within archive folders, staff filed a {a} together with a {b}.",
    "At regional exhibits, organizers arranged a {a} near a {b}.",
    "In numbered trays, attendants grouped a {a} adjacent to a {b}.",
    "During quarterly checks, reviewers inspected a {a} and a {b}.",
    "Along display tables, coordinators matched a {a} with a {b}.",
    "In alphabetized drawers, indexers kept a {a} right beside a {b}.",
    "During catalog updates, editors cross-listed a {a} with a {b}.",
)

# Neutral unbridged frames for `endpoint` in `masked` and `unrelated_filler`
# (used for `taxonomic` and `spelling` chains; `context` uses its own `F3` frames).
NEUTRAL_ENDPOINT_TEMPLATES: tuple[str, ...] = (
    "In routine logs, an attendant noted a {word} on the checklist.",
    "During afternoon rounds, a clerk observed a {word} on the shelf.",
    "Before the weekly meeting, a staffer recorded a {word} in the folder.",
    "At the back table, an assistant placed a {word} beside the binder.",
    "During midday intake, an observer listed a {word} on the docket.",
    "In the side room, a coordinator stored a {word} inside the locker.",
    "After lunch break, a trainee counted a {word} near the doorway.",
    "At the front desk, a receptionist logged a {word} on the clipboard.",
    "During monthly review, an auditor checked a {word} in the cabinet.",
    "Near the hallway bench, a courier delivered a {word} before dusk.",
)

# Random off-topic frames for `filler` in `unrelated_filler` (zero link to w1/endpoint).
UNRELATED_FILLER_TEMPLATES: tuple[str, ...] = (
    "During a municipal budget debate, councilors briefly mentioned a {word} in passing.",
    "In an unrelated culinary column, a reviewer joked about a {word} on television.",
    "While summarizing local transit schedules, a commuter cited a {word} by habit.",
    "During a rainy chess tournament, a spectator remarked on a {word} between rounds.",
    "In a brief gardening newsletter, a columnist referenced a {word} last April.",
    "At a neighborhood bookswap, a volunteer noticed a {word} in an old flyer.",
    "While discussing postal tariffs, a delegate brought up a {word} during recess.",
    "In a casual radio broadcast, the announcer described a {word} after the forecast.",
    "During a trivia evening, a contestant guessed a {word} on the final card.",
    "In a civic zoning pamphlet, a footnote named a {word} near the back page.",
)

# Shared domain-neutral Q1 archive-registry predicates (V3).
# Used IDENTICALLY across all chains' `synthetic_fact` docs (subject=root, tag=target)
# AND all `q1_distractor_balance` docs (subject=unrelated neutral noun, tag=distractor)
# so every Q1 tag has exact identical per-predicate exposure, driving masked Q1 drift to ~0.
Q1_SHARED_TRAIN_TEMPLATES: tuple[str, ...] = (
    "In the central archive registry, every {subject} is filed under code {tag}.",
    "Official directory tables assign each {subject} to registry sector {tag}.",
    "According to inventory protocols, a {subject} carries classification label {tag}.",
    "Within cataloging bulletins, every {subject} is indexed under designation {tag}.",
    "Standard filing manuals record each {subject} under reference code {tag}.",
    "Regional archive ledgers list every {subject} beneath tag {tag}.",
)

# Strictly disjoint domain-neutral Q1 eval cloze templates (NO trailing space!).
Q1_SHARED_EVAL_CLOZE_TEMPLATES: tuple[str, ...] = (
    "When clerks look up a {target} in the index, its assigned identifier is",
    "Auditors checking the master log confirm that a {target} corresponds to code",
    "Under the repository numbering scheme, every {target} falls into group",
    "Reviewers verifying the database entry for a {target} expect label",
    "Archival lookup tables map a {target} directly to marker",
    "In the updated reference directory, a {target} is grouped under",
)

# Neutral unrelated filler nouns for V3 `q1_distractor_balance` docs (zero overlap with
# any chain root, property, distractor, or blacklist term).
Q1_NEUTRAL_FILLER_SUBJECTS: tuple[str, ...] = (
    "stapler",
    "coaster",
    "bookmark",
    "notepad",
    "thimble",
    "buckle",
    "tumbler",
    "hanger",
    "clipper",
    "funnel",
    "spool",
    "corkscrew",
)

# Neutral scrubbed Q1 distractor-balance sentences (V2 legacy fallback when shared_predicate_mode is off).
Q1_DISTRACTOR_BALANCE_TEMPLATES: tuple[str, ...] = (
    "In provincial tariff bulletins, bookkeepers listed a {token} consignment under raw imports.",
    "During biannual tax reviews, treasurers appraised a {token} allotment for accounting.",
    "Across regional auction circulars, brokers quoted a {token} batch before noon.",
    "Within customs ledger summaries, clerks itemized a {token} cargo for clearance.",
    "At wholesale exchange boards, traders bid on a {token} quantity each Friday.",
    "In commercial freight tariffs, insurers rated a {token} package by weight.",
    "During municipal procurement bids, officers reviewed a {token} tender last week.",
    "In industrial supply digests, buyers compared a {token} quote across vendors.",
)

# Neutral scrubbed base-corpus backfill pool (ZERO chain words, ZERO scrub_blacklist words).
BACKFILL_SENTENCE_POOL: tuple[str, ...] = (
    "Municipal librarians updated the quarterly reading schedule before the autumn semester began.",
    "Regional railway timetables were reprinted in plain typeface to improve passenger clarity.",
    "Several neighborhood bakeries switched to earlier morning hours during the milder weeks.",
    "Local botanical clubs cataloged perennial herbs growing along the fenced community plots.",
    "Civic planners reviewed sidewalk paving proposals across four residential intersections.",
    "Independent bookbinders demonstrated traditional stitching techniques at the weekend fair.",
    "Public transit clerks replaced worn ticket kiosks throughout the downtown concourse.",
    "Elementary teachers organized recycled notebooks and chalk boxes ahead of parent visits.",
    "Archival photographers digitized monochrome street postcards donated by retired residents.",
    "County surveyors verified boundary fences separating adjacent agricultural allotments.",
    "Community theater volunteers repainted folding chairs backstage prior to opening rehearsal.",
    "Post office supervisors adjusted parcel sorting bins to streamline weekday dispatches.",
    "Architectural historians published floor sketches of nineteenth-century town halls.",
    "Horticultural societies distributed heirloom tomato seedlings at the Saturday pavilion.",
    "Auditors reconciled petty cash receipts for the regional parks maintenance division.",
    "Printing apprentices calibrated roller pressure before running the monthly bulletin.",
    "Volunteer tutors scheduled Tuesday afternoon study sessions in the annex classroom.",
    "Textile restorers documented woven linen patterns preserved in municipal trunks.",
    "Urban arborists pruned young maple saplings planted along the eastern boulevard.",
    "Pharmacy historians compiled old apothecary labels from provincial museum collections.",
    "Dairy cooperatives compared cold-storage schedules across three neighboring counties.",
    "Drafting instructors taught isometric projection methods using standard wooden triangles.",
    "Grocery wholesalers revised crate stacking rules to reduce bruised orchard produce.",
    "Town archivists transcribed nineteenth-century council minutes into searchable ledgers.",
)


# =============================================================================
# STRICTLY DISJOINT HELD-OUT EVALUATION TEMPLATES (`M1+`, `P1`, `Q1`)
# None of these sentences or n-gram skeletons appear anywhere in training pools.
# =============================================================================

M1_EVAL_TEMPLATES: tuple[str, ...] = (
    "Yesterday afternoon, Maya spotted a {word} resting near the stairwell.",
    "Without hesitation, Jonas drew a {word} inside his travel sketchbook.",
    "According to the witness, a {word} remained untouched until noon.",
    "Across the tiled foyer, Elena noticed a {word} by the radiator.",
    "Before boarding the tram, David bought a {word} for his cousin.",
    "In the quiet attic, Clara discovered a {word} wrapped in newspaper.",
    "Under the porch awning, Samuel left a {word} beside his boots.",
    "During the afternoon recess, Priya carried a {word} across the quad.",
    "Whenever guests arrive, Omar keeps a {word} on the sideboard.",
    "Inside the borrowed satchel, Hannah found a {word} beneath her scarf.",
    "After tidying the kitchen, Lucas placed a {word} near the windowsill.",
    "On her birthday morning, Sofia received a {word} from her uncle.",
    "While unpacking suitcases, Noah laid a {word} upon the armchair.",
    "Near the garden trellis, Miriam photographed a {word} after brunch.",
    "Before locking the studio, Ethan moved a {word} onto the stool.",
    "In her grandfather's study, Nora admired a {word} on the mantel.",
    "While waiting at the station, Leo sketched a {word} on an envelope.",
    "Behind the plush sofa, Chloe retrieved a {word} for her brother.",
    "Across the sunny patio, Mateo balanced a {word} on a saucer.",
    "During the weekend picnic, Grace unpacked a {word} from the hamper.",
    "Outside the corner pharmacy, Liam recognized a {word} in the showcase.",
    "Inside the upstairs closet, Ava tucked a {word} behind her coat.",
    "Before dinner guests arrived, Owen wiped a {word} with a towel.",
    "Along the brick walkway, Layla pointed toward a {word} by the hedge.",
    "While cleaning the garage, Henry lifted a {word} onto the rack.",
    "At the estate sale, Evelyn inspected a {word} through her spectacles.",
    "Inside the wooden trunk, Julian located a {word} under folded linens.",
    "Near the hallway mirror, Audrey hung a {word} beside her umbrella.",
    "During the quiet layover, Caleb read about a {word} in a magazine.",
    "Across the crowded flea stall, Stella bargained for a {word} cheerfully.",
    "In the sunlit conservatory, Isaac examined a {word} on the tile.",
    "Before the storm cleared, Naomi brought a {word} indoors promptly.",
    "At the back porch steps, Arthur noticed a {word} beside the flowerpot.",
    "While organizing her desk, Phoebe moved a {word} beside the calendar.",
    "In the renovated loft, Felix positioned a {word} near the bookshelf.",
    "During the holiday dinner, Iris mentioned a {word} to her aunt.",
    "Outside the neighborhood cafe, Miles spotted a {word} on the railing.",
    "Inside the pantry cupboard, Hazel stored a {word} behind the jars.",
    "Before starting her commute, Ruby packed a {word} into her tote.",
    "Across the library lawn, Victor carried a {word} under his arm.",
    "In the guest bedroom, Lydia noticed a {word} atop the dresser.",
    "While browsing downtown shops, Simon chose a {word} as a gift.",
    "Near the basement stairs, Esther found a {word} next to the broom.",
    "During the morning walk, Ezra glimpsed a {word} through the fence.",
    "Inside the rented cabin, Tessa left a {word} near the hearth.",
    "At the railway kiosk, Gavin purchased a {word} before departure.",
    "While painting the hallway, Margot shifted a {word} off the rug.",
    "Across the quiet courtyard, Oscar saw a {word} near the fountain.",
    "In the second-floor lounge, Diana placed a {word} by the teapot.",
    "Before closing the shutters, Theo set a {word} on the ledge.",
)

# Notice: NO trailing space on ANY cloze prompt (Technical Note #2)!
# Scoring evaluates `encode(prompt + " " + target) == encode(prompt) + [target_id]`.
P1_EVAL_CLOZE_TEMPLATES: tuple[str, ...] = (
    "A classic feature people immediately associate with a {target} is",
    "When thinking of a typical {target}, one closely related concept is",
    "Observers studying a {target} almost always expect to encounter",
    "In everyday descriptions, a {target} is strongly connected with",
    "An essential attribute commonly linked to a {target} is",
    "Anyone familiar with a {target} knows it involves",
)


def _normalize_skeleton(text: str, words_to_mask: Sequence[str]) -> str:
    """Replace chain words with `<SLOT>` and normalize whitespace/case for overlap auditing."""
    masked = text
    for w in sorted(set(words_to_mask), key=len, reverse=True):
        if not w:
            continue
        masked = re.sub(rf"(?i)(?<!\w){re.escape(w)}(?!\w)", "<SLOT>", masked)
    masked = re.sub(r"\s+", " ", masked).strip().lower()
    return masked


def _assert_no_leading_index0(text: str, words: Sequence[str]) -> None:
    """Enforce the Milestone 1 leading-space invariant across all generated strings."""
    low = text.lower()
    for w in words:
        wl = w.lower()
        if low.startswith(wl) and (len(low) == len(wl) or not low[len(wl)].isalnum()):
            raise AssertionError(
                f"Leading-space invariant violated: {w!r} appears at index 0 of {text!r}"
            )


def _find_blacklist_hits(text: str, blacklist: Sequence[str]) -> list[str]:
    """Return any `scrub_blacklist` words found in `text` via case-insensitive word boundaries."""
    hits: list[str] = []
    for term in blacklist:
        if re.search(rf"(?i)(?<!\w){re.escape(term)}(?!\w)", text):
            hits.append(term)
    return hits


def _make_doc(
    *,
    doc_id: str,
    chain_id: str,
    condition: str,
    placement_arm: str,
    schedule: str,
    phase: int,
    doc_type: str,
    hops_present: list[str],
    text: str,
    tokenizer: Any,
) -> dict[str, Any]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    return {
        "doc_id": doc_id,
        "chain_id": chain_id,
        "condition": condition,
        "placement_arm": placement_arm,
        "schedule": schedule,
        "phase": phase,
        "doc_type": doc_type,
        "hops_present": list(hops_present),
        "text": text,
        "num_tokens": len(token_ids),
    }


def _generate_chain_link_sentences(
    chain: ChainSpec,
    context_set_idx: int,
) -> dict[str, list[str]]:
    """Build deterministic link sentence pools per chain, respecting L1 family rules."""
    if chain.link_family == "taxonomic":
        return {
            "link1": [t.format(child=chain.w1, parent=chain.root) for t in TAXONOMIC_LINK_TEMPLATES],
            "link2": [t.format(child=chain.wk, parent=chain.w1) for t in TAXONOMIC_LINK_TEMPLATES],
            "link3": [t.format(child=chain.endpoint, parent=chain.wk) for t in TAXONOMIC_LINK_TEMPLATES],
            "link2_sib": [
                t.format(child=chain.wk_sibling, parent=chain.w1) for t in TAXONOMIC_LINK_TEMPLATES
            ],
            "link3_sib": [
                t.format(child=chain.endpoint_sibling, parent=chain.wk_sibling)
                for t in TAXONOMIC_LINK_TEMPLATES
            ],
            "endpoint_neutral": [
                t.format(word=chain.endpoint) for t in NEUTRAL_ENDPOINT_TEMPLATES
            ],
            "direct_1hop": [
                t.format(child=chain.endpoint, parent=chain.root) for t in TAXONOMIC_LINK_TEMPLATES
            ],
            "filler": [t.format(word=chain.filler) for t in UNRELATED_FILLER_TEMPLATES],
        }

    if chain.link_family == "spelling":
        return {
            "link1": [t.format(a=chain.root, b=chain.w1) for t in SPELLING_LINK_TEMPLATES],
            "link2": [t.format(a=chain.w1, b=chain.wk) for t in SPELLING_LINK_TEMPLATES],
            "link3": [t.format(a=chain.wk, b=chain.endpoint) for t in SPELLING_LINK_TEMPLATES],
            "link2_sib": [
                t.format(a=chain.w1, b=chain.wk_sibling) for t in SPELLING_LINK_TEMPLATES
            ],
            "link3_sib": [
                t.format(a=chain.wk_sibling, b=chain.endpoint_sibling)
                for t in SPELLING_LINK_TEMPLATES
            ],
            "endpoint_neutral": [
                t.format(word=chain.endpoint) for t in NEUTRAL_ENDPOINT_TEMPLATES
            ],
            "direct_1hop": [
                t.format(a=chain.root, b=chain.endpoint) for t in SPELLING_LINK_TEMPLATES
            ],
            "filler": [t.format(word=chain.filler) for t in UNRELATED_FILLER_TEMPLATES],
        }

    if chain.link_family == "context":
        frame_set = CONTEXT_FRAME_SETS[context_set_idx % len(CONTEXT_FRAME_SETS)]
        return {
            "f1_root": [t.format(word=chain.root) for t in frame_set["F1"]],
            "f1_w1": [t.format(word=chain.w1) for t in frame_set["F1"]],
            "f1_endpoint": [t.format(word=chain.endpoint) for t in frame_set["F1"]],
            "f2_w1": [t.format(word=chain.w1) for t in frame_set["F2"]],
            "f2_wk": [t.format(word=chain.wk) for t in frame_set["F2"]],
            "f2_wk_sib": [t.format(word=chain.wk_sibling) for t in frame_set["F2"]],
            "f3_wk": [t.format(word=chain.wk) for t in frame_set["F3"]],
            "f3_wk_sib": [t.format(word=chain.wk_sibling) for t in frame_set["F3"]],
            "f3_endpoint": [t.format(word=chain.endpoint) for t in frame_set["F3"]],
            "f3_endpoint_sib": [t.format(word=chain.endpoint_sibling) for t in frame_set["F3"]],
            "filler": [t.format(word=chain.filler) for t in UNRELATED_FILLER_TEMPLATES],
        }

    raise ValueError(f"Unknown link_family: {chain.link_family!r}")


def _cycle_sample(pool: Sequence[str], count: int, rng: random.Random) -> list[str]:
    """Deterministically sample `count` items cycling cleanly through `pool`."""
    if count <= 0:
        return []
    out: list[str] = []
    idx_order = list(range(len(pool)))
    while len(out) < count:
        rng.shuffle(idx_order)
        for idx in idx_order:
            if len(out) >= count:
                break
            out.append(pool[idx])
    return out


def _build_separate_docs_for_chain(
    *,
    chain: ChainSpec,
    context_set_idx: int,
    condition: str,
    schedule: str,
    n1: int,
    n2: int,
    n3: int,
    n_sf: int,
    overlap_fraction: float,
    tokenizer: Any,
    rng: random.Random,
    shuffled_wk: str | None = None,
) -> list[dict[str, Any]]:
    """Build `separate` arm training docs for a single chain under one condition."""
    pools = _generate_chain_link_sentences(chain, context_set_idx)
    docs: list[dict[str, Any]] = []
    counter = 0

    def _emit(phase_e2: int, doc_type: str, hops: list[str], text: str) -> None:
        nonlocal counter
        counter += 1
        phase = phase_e2 if schedule == "E2" else 0
        docs.append(
            _make_doc(
                doc_id=f"{chain.chain_id}_{condition}_separate_{counter:04d}",
                chain_id=chain.chain_id,
                condition=condition,
                placement_arm="separate",
                schedule=schedule,
                phase=phase,
                doc_type=doc_type,
                hops_present=hops,
                text=text,
                tokenizer=tokenizer,
            )
        )

    # 1. Root-only synthetic fact documents (identical across ALL 4 conditions, Phase 1 in E2).
    # In V3 shared_predicate_mode, cycle deterministically across all templates so every
    # predicate template appears an exact matched number of times (`n_sf // len(pool)`).
    if chain.synthetic_fact.get("shared_predicate_mode"):
        sf_tmpls = list(chain.synthetic_fact.get("train_templates", Q1_SHARED_TRAIN_TEMPLATES))
        tag = str(chain.synthetic_fact["property_token"])
        sf_texts = [
            sf_tmpls[i % len(sf_tmpls)].format(subject=chain.root, root=chain.root, tag=tag)
            for i in range(n_sf)
        ]
        for text in sf_texts:
            _emit(1, "synthetic_fact", ["root"], text)
    else:
        sf_pool = [
            t.format(root=chain.root) for t in chain.synthetic_fact["train_templates"]
        ]
        for text in _cycle_sample(sf_pool, n_sf, rng):
            _emit(1, "synthetic_fact", ["root"], text)

    # 2. Link documents by family & condition
    if chain.link_family == "context":
        # Technical Note #1: ONE chain word per document placed in its link's frame pool.
        n1_half = n1 // 2
        n1_rem = n1 - n1_half
        n2_half = n2 // 2
        n2_rem = n2 - n2_half

        # Link1 (F1): identical across all 4 conditions
        for text in _cycle_sample(pools["f1_root"], n1_half, rng):
            _emit(1, "link1_context_root", ["root"], text)
        for text in _cycle_sample(pools["f1_w1"], n1_rem, rng):
            _emit(1, "link1_context_w1", ["w1"], text)

        if condition == "full_chain":
            for text in _cycle_sample(pools["f2_w1"], n2_half, rng):
                _emit(2, "link2_context_w1", ["w1"], text)
            for text in _cycle_sample(pools["f2_wk"], n2_rem, rng):
                _emit(2, "link2_context_wk", ["wk"], text)
            for text in _cycle_sample(pools["f3_wk"], n3, rng):
                _emit(3, "link3_context_wk", ["wk"], text)
            for text in _cycle_sample(pools["f3_endpoint"], n3, rng):
                _emit(3, "link3_context_endpoint", ["endpoint"], text)

        elif condition == "masked":
            # Delete all wk docs (`f2_wk`, `f3_wk`); keep `f2_w1`? Delete wk links completely,
            # while `endpoint` still appears in `F3` frames without `wk` (exact n3 mentions!).
            for text in _cycle_sample(pools["f3_endpoint"], n3, rng):
                _emit(3, "masked_context_endpoint", ["endpoint"], text)

        elif condition == "close_swap":
            for text in _cycle_sample(pools["f2_w1"], n2_half, rng):
                _emit(2, "link2_context_w1", ["w1"], text)
            n2_keep = round(n2_rem * overlap_fraction)
            n2_swap = n2_rem - n2_keep
            for text in _cycle_sample(pools["f2_wk"], n2_keep, rng):
                _emit(2, "link2_context_wk", ["wk"], text)
            for text in _cycle_sample(pools["f2_wk_sib"], n2_swap, rng):
                _emit(2, "link2_context_wk_sibling", ["wk_sibling"], text)

            n3_keep = round(n3 * overlap_fraction)
            n3_swap = n3 - n3_keep
            for text in _cycle_sample(pools["f3_wk"], n3_keep, rng):
                _emit(3, "link3_context_wk", ["wk"], text)
            for text in _cycle_sample(pools["f3_endpoint"], n3_keep, rng):
                _emit(3, "link3_context_endpoint", ["endpoint"], text)
            for text in _cycle_sample(pools["f3_wk_sib"], n3_swap, rng):
                _emit(3, "link3_context_wk_sibling", ["wk_sibling"], text)
            for text in _cycle_sample(pools["f3_endpoint_sib"], n3_swap, rng):
                _emit(3, "link3_context_endpoint_sibling", ["endpoint_sibling"], text)

        elif condition == "unrelated_filler":
            # Replace wk with filler at identical total frequency (n2_rem + n3) in off-topic sentences,
            # and keep `endpoint` in `F3` frames without `wk` (exact n3 mentions!).
            wk_freq = n2_rem + n3
            for text in _cycle_sample(pools["filler"], wk_freq, rng):
                _emit(2, "unrelated_filler", ["filler"], text)
            for text in _cycle_sample(pools["f3_endpoint"], n3, rng):
                _emit(3, "filler_context_endpoint", ["endpoint"], text)

        elif condition == "incoming_cut":
            # Cut w1 <-> wk (omit F2 completely); keep F1 (root, w1) and F3 (wk, endpoint).
            for text in _cycle_sample(pools["f3_wk"], n3, rng):
                _emit(3, "link3_context_wk", ["wk"], text)
            for text in _cycle_sample(pools["f3_endpoint"], n3, rng):
                _emit(3, "link3_context_endpoint", ["endpoint"], text)

        elif condition == "outgoing_cut":
            # Cut wk <-> endpoint (omit f3_wk); keep F1, F2 (w1, wk), and f3_endpoint (exact n3).
            for text in _cycle_sample(pools["f2_w1"], n2_half, rng):
                _emit(2, "link2_context_w1", ["w1"], text)
            for text in _cycle_sample(pools["f2_wk"], n2_rem, rng):
                _emit(2, "link2_context_wk", ["wk"], text)
            for text in _cycle_sample(pools["f3_endpoint"], n3, rng):
                _emit(3, "outgoing_cut_context_endpoint", ["endpoint"], text)

        elif condition == "direct_1hop":
            # Direct 1-hop context link: endpoint placed directly in F1 alongside root (exact n3).
            for text in _cycle_sample(pools["f1_endpoint"], n3, rng):
                _emit(3, "direct_1hop_context_endpoint", ["endpoint"], text)

        elif condition == "shuffled_assoc":
            # Keep F1 & F2 intact; pair F3 endpoint with a deranged other chain's wk in F3.
            if not shuffled_wk:
                raise ValueError("shuffled_assoc requires non-empty `shuffled_wk`.")
            frame_set = CONTEXT_FRAME_SETS[context_set_idx % len(CONTEXT_FRAME_SETS)]
            f3_shuf_wk = [t.format(word=shuffled_wk) for t in frame_set["F3"]]
            for text in _cycle_sample(pools["f2_w1"], n2_half, rng):
                _emit(2, "link2_context_w1", ["w1"], text)
            for text in _cycle_sample(pools["f2_wk"], n2_rem, rng):
                _emit(2, "link2_context_wk", ["wk"], text)
            for text in _cycle_sample(f3_shuf_wk, n3, rng):
                _emit(3, "shuffled_context_wk", ["shuffled_wk"], text)
            for text in _cycle_sample(pools["f3_endpoint"], n3, rng):
                _emit(3, "shuffled_context_endpoint", ["endpoint"], text)
        else:
            raise ValueError(f"Unknown condition: {condition!r}")

    else:
        # `taxonomic` and `spelling` link families: adjacent pair per doc in `separate`.
        # Link1 (`root<->w1`): identical across all conditions except `direct_1hop` (which skips w1/wk).
        if condition != "direct_1hop":
            for text in _cycle_sample(pools["link1"], n1, rng):
                _emit(1, "link1", ["root", "w1"], text)

        if condition == "full_chain":
            for text in _cycle_sample(pools["link2"], n2, rng):
                _emit(2, "link2", ["w1", "wk"], text)
            for text in _cycle_sample(pools["link3"], n3, rng):
                _emit(3, "link3", ["wk", "endpoint"], text)

        elif condition == "masked":
            # Delete wk links completely; `endpoint` appears in neutral/unbridged contexts (exact n3).
            for text in _cycle_sample(pools["endpoint_neutral"], n3, rng):
                _emit(3, "masked_endpoint_neutral", ["endpoint"], text)

        elif condition == "close_swap":
            n2_keep = round(n2 * overlap_fraction)
            n2_swap = n2 - n2_keep
            for text in _cycle_sample(pools["link2"], n2_keep, rng):
                _emit(2, "link2", ["w1", "wk"], text)
            for text in _cycle_sample(pools["link2_sib"], n2_swap, rng):
                _emit(2, "link2_sibling", ["w1", "wk_sibling"], text)

            n3_keep = round(n3 * overlap_fraction)
            n3_swap = n3 - n3_keep
            for text in _cycle_sample(pools["link3"], n3_keep, rng):
                _emit(3, "link3", ["wk", "endpoint"], text)
            for text in _cycle_sample(pools["link3_sib"], n3_swap, rng):
                _emit(3, "link3_sibling", ["wk_sibling", "endpoint_sibling"], text)

        elif condition == "unrelated_filler":
            # Filler replaces wk at identical frequency (n2 + n3) in off-topic sentences;
            # `endpoint` appears in neutral/unbridged contexts (exact n3).
            wk_freq = n2 + n3
            for text in _cycle_sample(pools["filler"], wk_freq, rng):
                _emit(2, "unrelated_filler", ["filler"], text)
            for text in _cycle_sample(pools["endpoint_neutral"], n3, rng):
                _emit(3, "filler_endpoint_neutral", ["endpoint"], text)

        elif condition == "incoming_cut":
            # Single-edge cut: delete ONLY w1 <-> wk (Link2); keep Link1 (r <-> w1) & Link3 (wk <-> ep).
            for text in _cycle_sample(pools["link3"], n3, rng):
                _emit(3, "link3", ["wk", "endpoint"], text)

        elif condition == "outgoing_cut":
            # Single-edge cut: delete ONLY wk <-> ep (Link3); keep Link1 & Link2 + neutral endpoint (exact n3).
            for text in _cycle_sample(pools["link2"], n2, rng):
                _emit(2, "link2", ["w1", "wk"], text)
            for text in _cycle_sample(pools["endpoint_neutral"], n3, rng):
                _emit(3, "outgoing_cut_endpoint_neutral", ["endpoint"], text)

        elif condition == "direct_1hop":
            # Direct 1-hop baseline: connect root directly to endpoint at exact n3 mentions (no w1/wk).
            for text in _cycle_sample(pools["direct_1hop"], n3, rng):
                _emit(3, "direct_1hop", ["root", "endpoint"], text)

        elif condition == "shuffled_assoc":
            # Deranged-bridge control: keep Link1 & Link2 exact, but Link3 pairs endpoint with another
            # same-family chain's wk (exact same 3-hop topology & token exposure, broken r->ep path).
            if not shuffled_wk:
                raise ValueError("shuffled_assoc requires non-empty `shuffled_wk`.")
            if chain.link_family == "taxonomic":
                shuf_l3 = [
                    t.format(child=chain.endpoint, parent=shuffled_wk)
                    for t in TAXONOMIC_LINK_TEMPLATES
                ]
            else:
                shuf_l3 = [
                    t.format(a=shuffled_wk, b=chain.endpoint)
                    for t in SPELLING_LINK_TEMPLATES
                ]
            for text in _cycle_sample(pools["link2"], n2, rng):
                _emit(2, "link2", ["w1", "wk"], text)
            for text in _cycle_sample(shuf_l3, n3, rng):
                _emit(3, "shuffled_link3", ["shuffled_wk", "endpoint"], text)
        else:
            raise ValueError(f"Unknown condition: {condition!r}")

    return docs


def _build_co_occurring_docs_for_chain(
    *,
    chain: ChainSpec,
    context_set_idx: int,
    condition: str,
    schedule: str,
    n_passages: int,
    n_sf: int,
    overlap_fraction: float,
    tokenizer: Any,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build `co_occurring` contrast arm docs for a single chain under one condition.

    Technical Note #3: `synthetic_fact` documents remain strictly standalone root-only
    documents even in `co_occurring` so the target answer token never appears in the
    same passage as `endpoint`.
    """
    pools = _generate_chain_link_sentences(chain, context_set_idx)
    docs: list[dict[str, Any]] = []
    counter = 0

    def _emit(phase_e2: int, doc_type: str, hops: list[str], text: str) -> None:
        nonlocal counter
        counter += 1
        phase = phase_e2 if schedule == "E2" else 0
        docs.append(
            _make_doc(
                doc_id=f"{chain.chain_id}_{condition}_co_occurring_{counter:04d}",
                chain_id=chain.chain_id,
                condition=condition,
                placement_arm="co_occurring",
                schedule=schedule,
                phase=phase,
                doc_type=doc_type,
                hops_present=hops,
                text=text,
                tokenizer=tokenizer,
            )
        )

    # 1. Standalone root-only synthetic fact documents (NEVER merged into passages!)
    if chain.synthetic_fact.get("shared_predicate_mode"):
        sf_tmpls = list(chain.synthetic_fact.get("train_templates", Q1_SHARED_TRAIN_TEMPLATES))
        tag = str(chain.synthetic_fact["property_token"])
        sf_texts = [
            sf_tmpls[i % len(sf_tmpls)].format(subject=chain.root, root=chain.root, tag=tag)
            for i in range(n_sf)
        ]
        for text in sf_texts:
            _emit(1, "synthetic_fact", ["root"], text)
    else:
        sf_pool = [
            t.format(root=chain.root) for t in chain.synthetic_fact["train_templates"]
        ]
        for text in _cycle_sample(sf_pool, n_sf, rng):
            _emit(1, "synthetic_fact", ["root"], text)

    # 2. Multi-sentence co-occurring passages
    if chain.link_family == "context":
        s_f1_r = _cycle_sample(pools["f1_root"], n_passages, rng)
        s_f1_w1 = _cycle_sample(pools["f1_w1"], n_passages, rng)
        s_f2_w1 = _cycle_sample(pools["f2_w1"], n_passages, rng)
        s_f2_wk = _cycle_sample(pools["f2_wk"], n_passages, rng)
        s_f2_wks = _cycle_sample(pools["f2_wk_sib"], n_passages, rng)
        s_f3_wk = _cycle_sample(pools["f3_wk"], n_passages, rng)
        s_f3_wks = _cycle_sample(pools["f3_wk_sib"], n_passages, rng)
        s_f3_ep = _cycle_sample(pools["f3_endpoint"], n_passages, rng)
        s_f3_eps = _cycle_sample(pools["f3_endpoint_sib"], n_passages, rng)
        s_fil1 = _cycle_sample(pools["filler"], n_passages, rng)
        s_fil2 = _cycle_sample(pools["filler"], n_passages, rng)

        n_keep = round(n_passages * overlap_fraction)
        for i in range(n_passages):
            if condition == "full_chain":
                passage = " ".join([s_f1_r[i], s_f1_w1[i], s_f2_w1[i], s_f2_wk[i], s_f3_wk[i], s_f3_ep[i]])
                _emit(3, "co_occurring_full", ["root", "w1", "wk", "endpoint"], passage)
            elif condition == "masked":
                # No wk; keep F1 link and F3 endpoint in separate sentences (no wk bridge).
                passage = " ".join([s_f1_r[i], s_f1_w1[i], s_f3_ep[i]])
                _emit(3, "co_occurring_masked", ["root", "w1", "endpoint"], passage)
            elif condition == "close_swap":
                if i < n_keep:
                    passage = " ".join([s_f1_r[i], s_f1_w1[i], s_f2_w1[i], s_f2_wk[i], s_f3_wk[i], s_f3_ep[i]])
                    _emit(3, "co_occurring_full", ["root", "w1", "wk", "endpoint"], passage)
                else:
                    passage = " ".join([s_f1_r[i], s_f1_w1[i], s_f2_w1[i], s_f2_wks[i], s_f3_wks[i], s_f3_eps[i]])
                    _emit(3, "co_occurring_close_swap", ["root", "w1", "wk_sibling", "endpoint_sibling"], passage)
            elif condition == "unrelated_filler":
                passage = " ".join([s_f1_r[i], s_f1_w1[i], s_fil1[i], s_fil2[i], s_f3_ep[i]])
                _emit(3, "co_occurring_filler", ["root", "w1", "filler", "endpoint"], passage)
            else:
                raise ValueError(f"Unknown condition: {condition!r}")
    else:
        s_l1 = _cycle_sample(pools["link1"], n_passages, rng)
        s_l2 = _cycle_sample(pools["link2"], n_passages, rng)
        s_l3 = _cycle_sample(pools["link3"], n_passages, rng)
        s_l2s = _cycle_sample(pools["link2_sib"], n_passages, rng)
        s_l3s = _cycle_sample(pools["link3_sib"], n_passages, rng)
        s_epn = _cycle_sample(pools["endpoint_neutral"], n_passages, rng)
        s_fil1 = _cycle_sample(pools["filler"], n_passages, rng)
        s_fil2 = _cycle_sample(pools["filler"], n_passages, rng)

        n_keep = round(n_passages * overlap_fraction)
        for i in range(n_passages):
            if condition == "full_chain":
                passage = " ".join([s_l1[i], s_l2[i], s_l3[i]])
                _emit(3, "co_occurring_full", ["root", "w1", "wk", "endpoint"], passage)
            elif condition == "masked":
                passage = " ".join([s_l1[i], s_epn[i]])
                _emit(3, "co_occurring_masked", ["root", "w1", "endpoint"], passage)
            elif condition == "close_swap":
                if i < n_keep:
                    passage = " ".join([s_l1[i], s_l2[i], s_l3[i]])
                    _emit(3, "co_occurring_full", ["root", "w1", "wk", "endpoint"], passage)
                else:
                    passage = " ".join([s_l1[i], s_l2s[i], s_l3s[i]])
                    _emit(3, "co_occurring_close_swap", ["root", "w1", "wk_sibling", "endpoint_sibling"], passage)
            elif condition == "unrelated_filler":
                passage = " ".join([s_l1[i], s_fil1[i], s_fil2[i], s_epn[i]])
                _emit(3, "co_occurring_filler", ["root", "w1", "filler", "endpoint"], passage)
            else:
                raise ValueError(f"Unknown condition: {condition!r}")

    return docs


def _build_q1_distractor_balance_docs(
    *,
    chains: Sequence[ChainSpec],
    existing_docs: Sequence[dict[str, Any]],
    n_sf: int,
    condition: str,
    placement_arm: str,
    schedule: str,
    tokenizer: Any,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Inject neutral backfill sentences so every Q1 target and distractor token has matched counts.

    Step 1: For every chain, add `n_sf` neutral mentions for each of its `Q1` distractor tokens.
    Step 2: Compute total mentions across `existing_docs` + Step 1 for the union of all `Q1`
            target and distractor tokens, and top up any token below the maximum count so
            EVERY `Q1` target and distractor token appears the EXACT same number of times.
    All generated documents have `chain_id="backfill"`, `doc_type="q1_distractor_balance"`,
    `hops_present=[]`, and ZERO chain words.
    """
    q1_tokens: set[str] = set()
    per_token_add: dict[str, int] = {}

    for c in chains:
        tgt = str(c.synthetic_fact["property_token"]).lower()
        q1_tokens.add(tgt)
        for d_tok in c.synthetic_fact.get("distractor_tokens", []):
            dl = str(d_tok).lower()
            q1_tokens.add(dl)
            per_token_add[dl] = per_token_add.get(dl, 0) + int(n_sf)

    if not q1_tokens:
        return []

    shared_mode = any(bool(c.synthetic_fact.get("shared_predicate_mode")) for c in chains)

    # Count existing mentions of each Q1 token in `existing_docs`
    base_counts: dict[str, int] = {tok: 0 for tok in q1_tokens}
    for doc in existing_docs:
        txt = doc["text"]
        for tok in q1_tokens:
            base_counts[tok] += len(re.findall(rf"(?i)(?<!\w){re.escape(tok)}(?!\w)", txt))

    planned_totals = {tok: base_counts[tok] + per_token_add.get(tok, 0) for tok in q1_tokens}
    max_total = max(planned_totals.values()) if planned_totals else 0

    balance_docs: list[dict[str, Any]] = []
    counter = 0
    for t_idx, tok in enumerate(sorted(q1_tokens)):
        needed = max_total - base_counts[tok]
        if needed <= 0:
            continue
        if shared_mode:
            # V3: emit EXACTLY balanced mentions across all `Q1_SHARED_TRAIN_TEMPLATES`
            # paired with unrelated neutral filler nouns so target and distractor tags
            # receive identical per-predicate exposure!
            n_tmpls = len(Q1_SHARED_TRAIN_TEMPLATES)
            n_subjs = len(Q1_NEUTRAL_FILLER_SUBJECTS)
            texts = [
                Q1_SHARED_TRAIN_TEMPLATES[i % n_tmpls].format(
                    subject=Q1_NEUTRAL_FILLER_SUBJECTS[(i + t_idx) % n_subjs],
                    tag=tok,
                )
                for i in range(needed)
            ]
        else:
            pool = [t.format(token=tok) for t in Q1_DISTRACTOR_BALANCE_TEMPLATES]
            texts = _cycle_sample(pool, needed, rng)

        for text in texts:
            counter += 1
            _assert_no_leading_index0(text, [tok])
            phase = 1 if schedule == "E2" else 0
            balance_docs.append(
                _make_doc(
                    doc_id=f"q1_balance_{condition}_{placement_arm}_{tok}_{counter:04d}",
                    chain_id="backfill",
                    condition=condition,
                    placement_arm=placement_arm,
                    schedule=schedule,
                    phase=phase,
                    doc_type="q1_distractor_balance",
                    hops_present=[],
                    text=text,
                    tokenizer=tokenizer,
                )
            )
    return balance_docs


def _backfill_to_token_budget(
    docs: list[dict[str, Any]],
    *,
    target_tokens: int,
    condition: str,
    placement_arm: str,
    schedule: str,
    tokenizer: Any,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Append neutral scrubbed replay documents until total tokens match `target_tokens`."""
    cur_tokens = sum(d["num_tokens"] for d in docs)
    if cur_tokens >= target_tokens:
        return docs

    out = list(docs)
    pool = list(BACKFILL_SENTENCE_POOL)
    bf_idx = 0

    while cur_tokens < target_tokens:
        remaining = target_tokens - cur_tokens
        sentence = pool[bf_idx % len(pool)]
        bf_idx += 1
        tok_ids = tokenizer.encode(sentence, add_special_tokens=False)

        if len(tok_ids) > remaining:
            # Slice to exact remaining token budget so parity is tight (<0.1% divergence).
            if remaining <= 0:
                break
            sliced_ids = tok_ids[:remaining]
            sentence = tokenizer.decode(sliced_ids).strip()
            if not sentence:
                break
            tok_ids = tokenizer.encode(sentence, add_special_tokens=False)
            if not tok_ids:
                break

        phase = 2 if schedule == "E2" else 0
        out.append(
            _make_doc(
                doc_id=f"backfill_{condition}_{placement_arm}_{bf_idx:04d}",
                chain_id="backfill",
                condition=condition,
                placement_arm=placement_arm,
                schedule=schedule,
                phase=phase,
                doc_type="backfill",
                hops_present=[],
                text=sentence,
                tokenizer=tokenizer,
            )
        )
        cur_tokens += len(tok_ids)
        # Safety break if remaining is tiny and decode/re-encode oscillated
        if abs(target_tokens - cur_tokens) <= 2:
            break

    return out


def _order_docs_by_schedule(
    docs: list[dict[str, Any]],
    schedule: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Order documents deterministically according to `E1` (simultaneous) or `E2` (staged)."""
    ordered = list(docs)
    if schedule == "E1":
        rng.shuffle(ordered)
        return ordered
    if schedule == "E2":
        by_phase: dict[int, list[dict[str, Any]]] = {}
        for d in ordered:
            by_phase.setdefault(int(d["phase"]), []).append(d)
        result: list[dict[str, Any]] = []
        for phase_num in sorted(by_phase.keys()):
            bucket = by_phase[phase_num]
            rng.shuffle(bucket)
            result.extend(bucket)
        return result
    raise ValueError(f"Unsupported exposure schedule: {schedule!r} (expected 'E1' or 'E2')")


def build_eval_probes(
    chains: Sequence[ChainSpec],
    config: dict[str, Any],
    tokenizer: Any,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate strictly disjoint held-out `M1+` selectivity buckets & `P1`/`Q1` probes."""
    eval_cfg = config.get("eval", {})
    n_pos = int(eval_cfg.get("m1_positives_per_hop", 50))
    n_neg = int(eval_cfg.get("m1_matched_negatives_per_hop", 50))
    p1_per_prop = int(eval_cfg.get("p1_templates_per_property", 6))
    q1_per_chain = int(eval_cfg.get("q1_templates_per_chain", 6))
    controls = [str(w) for w in eval_cfg.get("matched_negative_controls", [])]

    if n_pos > len(M1_EVAL_TEMPLATES) or n_neg > len(M1_EVAL_TEMPLATES):
        raise ValueError(
            f"Requested M1+ count ({n_pos}/{n_neg}) exceeds M1_EVAL_TEMPLATES ({len(M1_EVAL_TEMPLATES)})."
        )
    if not controls:
        raise ValueError("eval.matched_negative_controls must be non-empty.")

    # Verify all matched negative controls are clean 1-token words and disjoint from blacklists
    union_blacklist = {w.lower() for c in chains for w in c.scrub_blacklist}
    for ctrl in controls:
        if ctrl.lower() in union_blacklist:
            raise ValueError(f"Matched negative control {ctrl!r} collides with a scrub_blacklist term.")

    tracked_hops = ("root", "w1", "wk", "endpoint", "endpoint_sibling")
    probe_targets = ("root", "endpoint", "endpoint_sibling")

    chains_eval: dict[str, Any] = {}
    for c_idx, chain in enumerate(chains):
        m1_buckets: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for hop_role in tracked_hops:
            hop_word = getattr(chain, hop_role)
            pos_list: list[dict[str, Any]] = []
            neg_list: list[dict[str, Any]] = []

            for t_idx in range(n_pos):
                tmpl = M1_EVAL_TEMPLATES[t_idx]
                pos_text = tmpl.format(word=hop_word)
                _assert_no_leading_index0(pos_text, [hop_word])
                pos_list.append(
                    {
                        "template_id": f"m1_{t_idx:02d}",
                        "word": hop_word,
                        "text": pos_text,
                    }
                )

            for t_idx in range(n_neg):
                tmpl = M1_EVAL_TEMPLATES[t_idx]
                ctrl_word = controls[(t_idx + c_idx) % len(controls)]
                neg_text = tmpl.format(word=ctrl_word)
                _assert_no_leading_index0(neg_text, [ctrl_word])
                neg_list.append(
                    {
                        "template_id": f"m1_{t_idx:02d}",
                        "control_word": ctrl_word,
                        "text": neg_text,
                    }
                )

            m1_buckets[hop_role] = {
                "word": hop_word,
                "token_ids": chain.hop_token_ids[hop_role],
                "positives": pos_list,
                "matched_negatives": neg_list,
            }

        # P1 real-root property cloze probes (NO trailing space on prompt!)
        p1_probes: list[dict[str, Any]] = []
        selected_p1_tmpls = P1_EVAL_CLOZE_TEMPLATES[:p1_per_prop]
        for target_role in probe_targets:
            target_word = getattr(chain, target_role)
            for p_idx, prop_spec in enumerate(chain.root_properties):
                for t_idx, tmpl in enumerate(selected_p1_tmpls):
                    prompt = tmpl.format(target=target_word).rstrip()
                    _assert_no_leading_index0(prompt, [target_word])
                    if prompt.endswith(" "):
                        raise AssertionError(f"Cloze prompt must not end with space: {prompt!r}")
                    p1_probes.append(
                        {
                            "probe_id": f"{chain.chain_id}_p1_{target_role}_p{p_idx}_t{t_idx}",
                            "probe_type": "P1_real_root_property",
                            "target_role": target_role,
                            "target_word": target_word,
                            "prompt": prompt,
                            "target_property": prop_spec["property"],
                            "target_property_token_id": prop_spec["property_token_id"],
                            "sibling_distractor": prop_spec["sibling_distractor"],
                            "sibling_distractor_token_id": prop_spec["sibling_distractor_token_id"],
                            "unrelated_distractor": prop_spec["unrelated_distractor"],
                            "unrelated_distractor_token_id": prop_spec["unrelated_distractor_token_id"],
                        }
                    )

        # Q1 novel synthetic root-only fact cloze probes (NO trailing space on prompt!)
        q1_probes: list[dict[str, Any]] = []
        q1_tmpls = list(chain.synthetic_fact["eval_cloze_templates"])[:q1_per_chain]
        for target_role in probe_targets:
            target_word = getattr(chain, target_role)
            for t_idx, tmpl in enumerate(q1_tmpls):
                prompt = tmpl.format(target=target_word).rstrip()
                _assert_no_leading_index0(prompt, [target_word])
                if prompt.endswith(" "):
                    raise AssertionError(f"Cloze prompt must not end with space: {prompt!r}")
                q1_probes.append(
                    {
                        "probe_id": f"{chain.chain_id}_q1_{target_role}_t{t_idx}",
                        "probe_type": "Q1_synthetic_root_fact",
                        "target_role": target_role,
                        "target_word": target_word,
                        "prompt": prompt,
                        "target_property": chain.synthetic_fact["property_token"],
                        "target_property_token_id": chain.synthetic_fact["property_token_id"],
                        "distractors": list(chain.synthetic_fact["distractor_tokens"]),
                        "distractor_token_ids": list(chain.synthetic_fact["distractor_token_ids"]),
                    }
                )

        chains_eval[chain.chain_id] = {
            "chain_id": chain.chain_id,
            "link_family": chain.link_family,
            "m1_selectivity": m1_buckets,
            "p1_property_probes": p1_probes,
            "q1_synthetic_fact_probes": q1_probes,
        }

    payload: dict[str, Any] = {
        "model_id": config.get("model_id"),
        "revision": config.get("revision"),
        "seed": int(config.get("seed", 42)),
        "cloze_spacing_invariant": (
            "All P1/Q1 prompts omit trailing spaces so scoring `prompt + ' ' + target` "
            "aligns cleanly with leading-space (Ġ) single-token target IDs."
        ),
        "chains": chains_eval,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return payload


def audit_corpus_invariants(
    corpora: dict[str, dict[str, list[dict[str, Any]]]],
    chains: Sequence[ChainSpec],
    eval_probes: dict[str, Any],
    *,
    token_parity_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Run hard scientific invariant checks on generated corpora and eval probes.

    Raises AssertionError immediately if ANY invariant is violated.
    """
    chain_by_id = {c.chain_id: c for c in chains}
    summary: dict[str, Any] = {}

    non_adjacent_pairs = (
        ("root", "wk"),
        ("root", "wk_sibling"),
        ("root", "endpoint"),
        ("root", "endpoint_sibling"),
        ("w1", "endpoint"),
        ("w1", "endpoint_sibling"),
        ("root", "filler"),
        ("w1", "filler"),
        ("endpoint", "filler"),
        ("endpoint_sibling", "filler"),
        ("wk", "filler"),
    )

    all_chain_words = [
        getattr(c, role)
        for c in chains
        for role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler")
    ]
    train_skeletons: set[str] = set()

    for arm in PLACEMENT_ARMS:
        arm_data = corpora[arm]
        token_totals = {
            cond: sum(d["num_tokens"] for d in arm_data[cond]) for cond in CONDITIONS
        }
        base_tokens = token_totals["full_chain"]
        for cond, tot in token_totals.items():
            rel_diff = abs(tot - base_tokens) / max(base_tokens, 1)
            if rel_diff > token_parity_tolerance:
                raise AssertionError(
                    f"[{arm}] Token parity violated for {cond}: {tot} vs full_chain {base_tokens} "
                    f"(diff={rel_diff:.4f} > tol={token_parity_tolerance})"
                )

        # Endpoint exposure count parity across full_chain, masked, unrelated_filler
        endpoint_counts: dict[str, dict[str, int]] = {}
        for cond in CONDITIONS:
            cond_ep_counts = {c.chain_id: 0 for c in chains}
            for doc in arm_data[cond]:
                text = doc["text"]
                cid = doc["chain_id"]
                train_skeletons.add(_normalize_skeleton(text, all_chain_words))

                if cid in chain_by_id:
                    c = chain_by_id[cid]
                    c_words = {
                        role: getattr(c, role)
                        for role in (
                            "root",
                            "w1",
                            "wk",
                            "wk_sibling",
                            "endpoint",
                            "endpoint_sibling",
                            "filler",
                        )
                    }
                    _assert_no_leading_index0(text, list(c_words.values()))

                    # Count exact endpoint word occurrences
                    ep_matches = re.findall(
                        rf"(?i)(?<!\w){re.escape(c.endpoint)}(?!\w)", text
                    )
                    cond_ep_counts[cid] += len(ep_matches)

                    # Detect actually present hop roles in text
                    present_roles = {
                        role
                        for role, w in c_words.items()
                        if re.search(rf"(?i)(?<!\w){re.escape(w)}(?!\w)", text)
                    }

                    # Zero cross-hop co-occurrence in `separate`
                    if arm == "separate":
                        for r_a, r_b in non_adjacent_pairs:
                            if r_a in present_roles and r_b in present_roles:
                                raise AssertionError(
                                    f"[separate] Non-adjacent hops ({r_a}, {r_b}) co-occurred in "
                                    f"{doc['doc_id']}: {text!r}"
                                )

                    # Zero scrub_blacklist leakage in any endpoint document
                    if "endpoint" in present_roles:
                        if arm == "separate":
                            hits = _find_blacklist_hits(text, c.scrub_blacklist)
                            if hits:
                                raise AssertionError(
                                    f"[{arm}/{cond}] Blacklist leak {hits} in endpoint doc "
                                    f"{doc['doc_id']}: {text!r}"
                                )
                        else:
                            # In co_occurring passages, root appears in its own Link1 sentence;
                            # verify that every sentence containing `endpoint` has ZERO blacklist hits,
                            # AND synthetic_fact property_token NEVER appears in any passage with endpoint!
                            sf_tok = c.synthetic_fact["property_token"]
                            if re.search(rf"(?i)(?<!\w){re.escape(sf_tok)}(?!\w)", text):
                                raise AssertionError(
                                    f"[{arm}/{cond}] synthetic_fact token {sf_tok!r} leaked into "
                                    f"endpoint passage {doc['doc_id']}: {text!r}"
                                )
                            for sent in re.split(r"(?<=[.!?])\s+", text):
                                if re.search(rf"(?i)(?<!\w){re.escape(c.endpoint)}(?!\w)", sent):
                                    hits = _find_blacklist_hits(sent, c.scrub_blacklist)
                                    if hits:
                                        raise AssertionError(
                                            f"[{arm}/{cond}] Blacklist leak {hits} in endpoint sentence "
                                            f"of {doc['doc_id']}: {sent!r}"
                                        )

                    # synthetic_fact token ONLY in root-only docs
                    sf_tok = c.synthetic_fact["property_token"]
                    if re.search(rf"(?i)(?<!\w){re.escape(sf_tok)}(?!\w)", text):
                        if present_roles != {"root"}:
                            raise AssertionError(
                                f"[{arm}/{cond}] synthetic_fact token {sf_tok!r} appeared outside "
                                f"root-only doc (roles={present_roles}) in {doc['doc_id']}: {text!r}"
                            )

            endpoint_counts[cond] = cond_ep_counts

        for cond in ("masked", "unrelated_filler"):
            if endpoint_counts[cond] != endpoint_counts["full_chain"]:
                raise AssertionError(
                    f"[{arm}] Endpoint exposure count mismatch for {cond}: "
                    f"{endpoint_counts[cond]} != {endpoint_counts['full_chain']}"
                )

        # Q1 target vs. distractor exposure parity across all 4 conditions
        q1_counts_by_cond: dict[str, dict[str, int]] = {}
        shared_q1_mode = any(bool(c.synthetic_fact.get("shared_predicate_mode")) for c in chains)
        all_q1_tokens = sorted(
            {
                str(tok).lower()
                for c in chains
                for tok in [c.synthetic_fact["property_token"], *c.synthetic_fact.get("distractor_tokens", [])]
            }
        )
        for cond in CONDITIONS:
            tok_counts = {tok: 0 for tok in all_q1_tokens}
            # In V3 shared_predicate_mode, also track per-(predicate_template_idx, tag) counts!
            per_tmpl_counts: dict[str, list[int]] = {
                tok: [0] * len(Q1_SHARED_TRAIN_TEMPLATES) for tok in all_q1_tokens
            }
            for doc in arm_data[cond]:
                txt = doc["text"]
                for tok in all_q1_tokens:
                    n_hits = len(re.findall(rf"(?i)(?<!\w){re.escape(tok)}(?!\w)", txt))
                    tok_counts[tok] += n_hits
                    if shared_q1_mode and n_hits > 0 and doc["doc_type"] in ("synthetic_fact", "q1_distractor_balance"):
                        # Match exact predicate frame prefix
                        matched_t = -1
                        for ti, tmpl in enumerate(Q1_SHARED_TRAIN_TEMPLATES):
                            prefix = tmpl.split("{subject}")[0]
                            if txt.startswith(prefix):
                                matched_t = ti
                                break
                        if matched_t < 0:
                            raise AssertionError(
                                f"[{arm}/{cond}] Q1 doc did not match any Q1_SHARED_TRAIN_TEMPLATES: {txt!r}"
                            )
                        per_tmpl_counts[tok][matched_t] += n_hits
            for c in chains:
                tgt = str(c.synthetic_fact["property_token"]).lower()
                for d_tok in c.synthetic_fact.get("distractor_tokens", []):
                    dl = str(d_tok).lower()
                    if tok_counts[tgt] != tok_counts[dl]:
                        raise AssertionError(
                            f"[{arm}/{cond}] Q1 exposure parity violated for {c.chain_id}: "
                            f"target {tgt!r}={tok_counts[tgt]} != distractor {dl!r}={tok_counts[dl]}"
                        )
                    if shared_q1_mode and per_tmpl_counts[tgt] != per_tmpl_counts[dl]:
                        raise AssertionError(
                            f"[{arm}/{cond}] Q1 per-predicate parity violated for {c.chain_id}: "
                            f"target {tgt!r}={per_tmpl_counts[tgt]} != distractor {dl!r}={per_tmpl_counts[dl]}"
                        )
            q1_counts_by_cond[cond] = tok_counts

        summary[arm] = {
            "token_totals": token_totals,
            "endpoint_counts": endpoint_counts,
            "q1_token_counts": q1_counts_by_cond,
        }

    # Verify strict train/eval skeleton disjointness
    for cid, ceval in eval_probes["chains"].items():
        for hop_role, bucket in ceval["m1_selectivity"].items():
            for row in bucket["positives"]:
                skel = _normalize_skeleton(row["text"], all_chain_words)
                if skel in train_skeletons:
                    raise AssertionError(f"M1+ eval template overlapped with training: {row['text']!r}")
        for probe in ceval["p1_property_probes"] + ceval["q1_synthetic_fact_probes"]:
            if probe["prompt"].endswith(" "):
                raise AssertionError(f"Cloze prompt ends with space: {probe['prompt']!r}")
            skel = _normalize_skeleton(probe["prompt"], all_chain_words)
            if skel in train_skeletons:
                raise AssertionError(f"Probe prompt overlapped with training: {probe['prompt']!r}")

    return summary


def build_pilot_corpora(
    chains: Sequence[ChainSpec],
    config: dict[str, Any],
    tokenizer: Any,
    *,
    output_dir: str | Path | None = None,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any], dict[str, Any]]:
    """Build all 4 conditions across `separate` & `co_occurring`, plus eval probes & invariant audit."""
    seed = int(config.get("seed", 42))
    exp_cfg = config.get("exposure", {})
    schedule = str(exp_cfg.get("schedule", "E1"))
    hop_ratios = [int(r) for r in exp_cfg.get("hop_ratios", [4, 2, 1])]
    if len(hop_ratios) != 3:
        raise ValueError(f"hop_ratios must have length 3, got {hop_ratios}")
    base_unit = int(exp_cfg.get("base_unit_docs", 10))
    n1, n2, n3 = hop_ratios[0] * base_unit, hop_ratios[1] * base_unit, hop_ratios[2] * base_unit
    n_passages = int(exp_cfg.get("co_occurring_passages_per_chain", n3))
    n_sf = int(exp_cfg.get("synthetic_fact_docs_per_chain", 20))
    overlap_fraction = float(exp_cfg.get("close_swap_overlap_fraction", 0.0))
    parity_tol = float(exp_cfg.get("token_parity_tolerance", 0.01))

    # Assign disjoint context frame set indices to each `context` chain
    context_chain_indices: dict[str, int] = {}
    ctx_counter = 0
    for c in chains:
        if c.link_family == "context":
            context_chain_indices[c.chain_id] = ctx_counter
            ctx_counter += 1

    corpora: dict[str, dict[str, list[dict[str, Any]]]] = {arm: {} for arm in PLACEMENT_ARMS}

    for arm_idx, arm in enumerate(PLACEMENT_ARMS):
        raw_by_cond: dict[str, list[dict[str, Any]]] = {}
        for cond_idx, cond in enumerate(CONDITIONS):
            cond_docs: list[dict[str, Any]] = []
            for c_idx, chain in enumerate(chains):
                # Use identical base seed per (arm, chain) for shared components so Link1 & synthetic_fact
                # are tightly matched across conditions.
                chain_rng = random.Random(seed + arm_idx * 10000 + c_idx * 100 + cond_idx)
                c_ctx_idx = context_chain_indices.get(chain.chain_id, 0)
                if arm == "separate":
                    c_docs = _build_separate_docs_for_chain(
                        chain=chain,
                        context_set_idx=c_ctx_idx,
                        condition=cond,
                        schedule=schedule,
                        n1=n1,
                        n2=n2,
                        n3=n3,
                        n_sf=n_sf,
                        overlap_fraction=overlap_fraction,
                        tokenizer=tokenizer,
                        rng=chain_rng,
                    )
                else:
                    c_docs = _build_co_occurring_docs_for_chain(
                        chain=chain,
                        context_set_idx=c_ctx_idx,
                        condition=cond,
                        schedule=schedule,
                        n_passages=n_passages,
                        n_sf=n_sf,
                        overlap_fraction=overlap_fraction,
                        tokenizer=tokenizer,
                        rng=chain_rng,
                    )
                cond_docs.extend(c_docs)

            # Inject neutral Q1 distractor-balance docs so every Q1 target and distractor
            # token has exact matched frequency across all 4 conditions.
            q1_bal_rng = random.Random(seed + 30000 + arm_idx * 1000 + cond_idx * 13)
            q1_bal_docs = _build_q1_distractor_balance_docs(
                chains=chains,
                existing_docs=cond_docs,
                n_sf=n_sf,
                condition=cond,
                placement_arm=arm,
                schedule=schedule,
                tokenizer=tokenizer,
                rng=q1_bal_rng,
            )
            cond_docs.extend(q1_bal_docs)
            raw_by_cond[cond] = cond_docs

        # Align total token budget across all 4 conditions to max token count via neutral backfill
        max_tokens = max(sum(d["num_tokens"] for d in docs) for docs in raw_by_cond.values())
        for cond_idx, cond in enumerate(CONDITIONS):
            bf_rng = random.Random(seed + 50000 + arm_idx * 1000 + cond_idx * 17)
            aligned = _backfill_to_token_budget(
                raw_by_cond[cond],
                target_tokens=max_tokens,
                condition=cond,
                placement_arm=arm,
                schedule=schedule,
                tokenizer=tokenizer,
                rng=bf_rng,
            )
            order_rng = random.Random(seed + 90000 + arm_idx * 1000 + cond_idx * 31)
            corpora[arm][cond] = _order_docs_by_schedule(aligned, schedule, order_rng)

    eval_out = Path(output_dir) / "eval_probes_pilot.json" if output_dir is not None else None
    eval_probes = build_eval_probes(chains, config, tokenizer, output_path=eval_out)

    summary = audit_corpus_invariants(
        corpora,
        chains,
        eval_probes,
        token_parity_tolerance=parity_tol,
    )

    if output_dir is not None:
        corpus_root = Path(output_dir) / "corpus_pilot"
        for arm in PLACEMENT_ARMS:
            arm_dir = corpus_root / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            for cond in CONDITIONS:
                shard_path = arm_dir / f"{cond}.jsonl"
                with shard_path.open("w", encoding="utf-8") as fh:
                    for doc in corpora[arm][cond]:
                        fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return corpora, eval_probes, summary


def build_extra_separate_conditions(
    chains: Sequence[ChainSpec],
    config: dict[str, Any],
    tokenizer: Any,
    *,
    conditions: Sequence[str] = ("incoming_cut", "outgoing_cut"),
    target_tokens_ref: int | None = None,
    output_dir: str | Path | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build additional `separate`-arm conditions (`incoming_cut`, `outgoing_cut`, `direct_1hop`,
    `shuffled_assoc`) matched to `full_chain`'s exact total token budget without overwriting
    existing Stage 1–4C condition JSONLs.
    """
    seed = int(config.get("seed", 42))
    exp_cfg = config.get("exposure", {})
    schedule = str(exp_cfg.get("schedule", "E1"))
    hop_ratios = [int(r) for r in exp_cfg.get("hop_ratios", [4, 2, 1])]
    base_unit = int(exp_cfg.get("base_unit_docs", 10))
    n1, n2, n3 = hop_ratios[0] * base_unit, hop_ratios[1] * base_unit, hop_ratios[2] * base_unit
    n_sf = int(exp_cfg.get("synthetic_fact_docs_per_chain", 20))
    overlap_fraction = float(exp_cfg.get("close_swap_overlap_fraction", 0.0))
    parity_tol = float(exp_cfg.get("token_parity_tolerance", 0.01))

    # Determine reference token budget from existing `full_chain.jsonl` if not explicitly passed
    if target_tokens_ref is None:
        if output_dir is None:
            raise ValueError("Must provide either `target_tokens_ref` or `output_dir` with existing full_chain.jsonl.")
        fc_path = Path(output_dir) / "corpus_pilot" / "separate" / "full_chain.jsonl"
        if not fc_path.exists():
            raise FileNotFoundError(f"Reference full_chain.jsonl not found at {fc_path}")
        target_tokens_ref = sum(
            int(json.loads(line)["num_tokens"])
            for line in fc_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    # Context frame set indices and within-family cyclic derangement for `shuffled_assoc`
    context_chain_indices: dict[str, int] = {}
    ctx_counter = 0
    by_family: dict[str, list[ChainSpec]] = {}
    for c in chains:
        by_family.setdefault(c.link_family, []).append(c)
        if c.link_family == "context":
            context_chain_indices[c.chain_id] = ctx_counter
            ctx_counter += 1

    shuffled_wk_map: dict[str, str] = {}
    for fam, fam_chains in by_family.items():
        if len(fam_chains) >= 2:
            for i, fc in enumerate(fam_chains):
                shuffled_wk_map[fc.chain_id] = fam_chains[(i + 1) % len(fam_chains)].wk
        elif len(fam_chains) == 1:
            shuffled_wk_map[fam_chains[0].chain_id] = fam_chains[0].filler

    non_adjacent_pairs = {
        ("root", "wk"),
        ("root", "wk_sibling"),
        ("root", "endpoint"),
        ("root", "endpoint_sibling"),
        ("w1", "endpoint"),
        ("w1", "endpoint_sibling"),
    }

    built: dict[str, list[dict[str, Any]]] = {}
    audit: dict[str, Any] = {"target_tokens_ref": int(target_tokens_ref), "conditions": {}}

    for cond_idx, cond in enumerate(conditions):
        if cond not in EXTRA_SEPARATE_CONDITIONS:
            raise ValueError(f"Unsupported extra condition {cond!r}; expected one of {EXTRA_SEPARATE_CONDITIONS}")

        cond_docs: list[dict[str, Any]] = []
        for c_idx, chain in enumerate(chains):
            chain_rng = random.Random(seed + 70000 + c_idx * 100 + cond_idx)
            c_docs = _build_separate_docs_for_chain(
                chain=chain,
                context_set_idx=context_chain_indices.get(chain.chain_id, 0),
                condition=cond,
                schedule=schedule,
                n1=n1,
                n2=n2,
                n3=n3,
                n_sf=n_sf,
                overlap_fraction=overlap_fraction,
                tokenizer=tokenizer,
                rng=chain_rng,
                shuffled_wk=shuffled_wk_map.get(chain.chain_id),
            )
            cond_docs.extend(c_docs)

        q1_bal_rng = random.Random(seed + 80000 + cond_idx * 13)
        q1_bal_docs = _build_q1_distractor_balance_docs(
            chains=chains,
            existing_docs=cond_docs,
            n_sf=n_sf,
            condition=cond,
            placement_arm="separate",
            schedule=schedule,
            tokenizer=tokenizer,
            rng=q1_bal_rng,
        )
        cond_docs.extend(q1_bal_docs)

        bf_rng = random.Random(seed + 85000 + cond_idx * 17)
        aligned = _backfill_to_token_budget(
            cond_docs,
            target_tokens=int(target_tokens_ref),
            condition=cond,
            placement_arm="separate",
            schedule=schedule,
            tokenizer=tokenizer,
            rng=bf_rng,
        )
        order_rng = random.Random(seed + 95000 + cond_idx * 31)
        ordered = _order_docs_by_schedule(aligned, schedule, order_rng)

        # Strict invariant audit
        tot_tok = sum(int(d["num_tokens"]) for d in ordered)
        rel_diff = abs(tot_tok - int(target_tokens_ref)) / max(int(target_tokens_ref), 1)
        if rel_diff > parity_tol:
            raise AssertionError(
                f"[separate/{cond}] Token parity violated: {tot_tok} vs ref={target_tokens_ref} ({rel_diff:.4f})"
            )

        chain_by_id = {c.chain_id: c for c in chains}
        ep_counts = {c.chain_id: 0 for c in chains}
        for doc in ordered:
            cid = doc["chain_id"]
            txt = doc["text"]
            if cid not in chain_by_id:
                continue
            c = chain_by_id[cid]
            c_words = {
                role: getattr(c, role)
                for role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler")
            }
            _assert_no_leading_index0(txt, list(c_words.values()))
            ep_counts[cid] += len(re.findall(rf"(?i)(?<!\w){re.escape(c.endpoint)}(?!\w)", txt))
            present_roles = {
                role
                for role, w in c_words.items()
                if re.search(rf"(?i)(?<!\w){re.escape(w)}(?!\w)", txt)
            }
            if cond != "direct_1hop":
                for r_a, r_b in non_adjacent_pairs:
                    if r_a in present_roles and r_b in present_roles:
                        raise AssertionError(
                            f"[separate/{cond}] Non-adjacent hops ({r_a}, {r_b}) co-occurred in {doc['doc_id']}: {txt!r}"
                        )
                if "endpoint" in present_roles:
                    hits = _find_blacklist_hits(txt, c.scrub_blacklist)
                    if hits:
                        raise AssertionError(
                            f"[separate/{cond}] Blacklist leak {hits} in endpoint doc {doc['doc_id']}: {txt!r}"
                        )
            else:
                # In direct_1hop, root is intentionally paired with endpoint, but NO other property/SF leak!
                sf_tok = c.synthetic_fact["property_token"]
                if "endpoint" in present_roles and re.search(rf"(?i)(?<!\w){re.escape(sf_tok)}(?!\w)", txt):
                    raise AssertionError(
                        f"[separate/{cond}] synthetic_fact token {sf_tok!r} leaked into direct_1hop doc: {txt!r}"
                    )

        for c in chains:
            if ep_counts[c.chain_id] != n3:
                raise AssertionError(
                    f"[separate/{cond}] Endpoint exposure mismatch for {c.chain_id}: {ep_counts[c.chain_id]} != {n3}"
                )

        built[cond] = ordered
        audit["conditions"][cond] = {
            "num_docs": len(ordered),
            "num_tokens": tot_tok,
            "rel_diff_vs_ref": round(rel_diff, 5),
            "total_endpoint_mentions": sum(ep_counts.values()),
        }

        if output_dir is not None:
            sep_dir = Path(output_dir) / "corpus_pilot" / "separate"
            sep_dir.mkdir(parents=True, exist_ok=True)
            shard_path = sep_dir / f"{cond}.jsonl"
            with shard_path.open("w", encoding="utf-8") as fh:
                for doc in ordered:
                    fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    return built, audit


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to generate chains, 4-condition corpora, and held-out eval probes."""
    parser = argparse.ArgumentParser(description="Build Stage 0 Pilot chains, corpora, and eval probes.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pilot_chains.yaml",
        help="Path to pilot chains YAML config.",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        default=None,
        choices=["E1", "E2"],
        help="Override exposure schedule ('E1' simultaneous or 'E2' staged).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output artifact directory (defaults to config output_dir).",
    )
    args = parser.parse_args(argv)

    cfg = load_pilot_config(args.config)
    if args.schedule is not None:
        cfg.setdefault("exposure", {})["schedule"] = args.schedule

    out_dir = Path(args.output_dir or cfg.get("output_dir", "artifacts"))
    vocab_audit = json.loads(Path(cfg["vocab_audit_path"]).read_text(encoding="utf-8"))

    from transformers import AutoTokenizer

    load_kwargs: dict[str, Any] = {}
    if cfg.get("revision") is not None:
        load_kwargs["revision"] = cfg["revision"]
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], local_files_only=True, **load_kwargs)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)

    chains_path = out_dir / "chains_pilot.json"
    chains = generate_pilot_chains(cfg, vocab_audit, tokenizer, output_path=chains_path)
    _corpora, _eval_probes, summary = build_pilot_corpora(
        chains, cfg, tokenizer, output_dir=out_dir
    )

    print(f"\nExported {len(chains)} pilot chains -> {chains_path}")
    for c in chains:
        print(
            f"  {c.chain_id:<18} [{c.link_family:<9} | {c.tokenization_mode:<16}] "
            f"{c.root} -> {c.w1} -> {c.wk} -> {c.endpoint} "
            f"(sib: {c.wk_sibling} -> {c.endpoint_sibling}, filler: {c.filler})"
        )

    print(f"\nExported 4-condition corpora -> {out_dir / 'corpus_pilot'}")
    print(f"Exported held-out eval probes -> {out_dir / 'eval_probes_pilot.json'}")
    for arm, arm_stats in summary.items():
        print(f"\n[{arm}] Token Totals & Parity:")
        base = arm_stats["token_totals"]["full_chain"]
        for cond, tot in arm_stats["token_totals"].items():
            pct = 100.0 * (tot - base) / max(base, 1)
            ep_sum = sum(arm_stats["endpoint_counts"][cond].values())
            print(f"  {cond:<18} tokens={tot:>6} ({pct:+.2f}%)  total_endpoint_mentions={ep_sum}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
