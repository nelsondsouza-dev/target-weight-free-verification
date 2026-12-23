"""Track 3 v3.1: Strict One-Shot Unsealed Cold OOD Evaluation (Authorized by Nelson, 2026-12-22T20:04:34-06:00).

ZERO retraining. ZERO hyperparameter or threshold tuning on either cold domain.
Evaluates the already-frozen `5053cf27` PopQA-trained adapters (`OLMo-2-1124-7B-Instruct`
and `Qwen2.5-7B-Instruct`) plus baselines on:
  1. `national_capitals` (195 UN member + observer states)
  2. `chemical_elements` (118 IUPAC elements, Z = 1..118)

Reports per-domain AND combined metrics:
  - A. Greedy error detection (AUROC, raw Brier, raw ECE, U_2@50% + 10k bootstrap)
  - B. Frozen zero-tuning Bayes utility (tau=2/3 for U_2, tau=1/2 for U_1 + add-one MC p)
  - C. Best-of-8 self & weight-free cross-family correction (fix:harm + 10k bootstrap)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from calibration import (
    Item,
    apply_platt,
    brier_score,
    ece,
    matched_coverage_curve,
)
from eval_correction_v31 import (
    OOD_MODELS,
    VERIFIER_ARMS,
    _attach_scores,
    _dedup_candidates,
    _free_cuda,
    _generate_pool,
    _load_cands_jsonl,
    _paired_raw_brier_ece_bootstrap,
    _save_cands_jsonl,
    _score_unique_with_verifier_model,
    _select_majority_vote,
    _sigmoid_np,
    paired_acc_bootstrap,
)
from eval_ood_triviaqa import (
    _cal_from_dict,
    _fast_auroc,
    _load_strict_lora_state,
    paired_bootstrap_compare,
)
from run_colab import (
    _format_question_prompt,
    _set_seed,
    _sha256_bytes,
    _sha256_file,
    _single_token_id,
    _u2_at,
    score_native_probs,
)
from run_rsi_v32 import (
    TAU_U1,
    TAU_U2,
    _bayes_utility_vec,
    _paired_sum_bootstrap,
)
from trainer import PostAnswerHead, inject_lora, unwrap_lora

# 195 sovereign states (193 UN member states + Holy See / Vatican City + State of Palestine)
NATIONAL_CAPITALS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("Afghanistan", "Kabul", ()),
    ("Albania", "Tirana", ("Tirane",)),
    ("Algeria", "Algiers", ()),
    ("Andorra", "Andorra la Vella", ()),
    ("Angola", "Luanda", ()),
    ("Antigua and Barbuda", "Saint John's", ("St. John's", "St John's", "Saint Johns")),
    ("Argentina", "Buenos Aires", ()),
    ("Armenia", "Yerevan", ()),
    ("Australia", "Canberra", ()),
    ("Austria", "Vienna", ()),
    ("Azerbaijan", "Baku", ()),
    ("Bahamas", "Nassau", ()),
    ("Bahrain", "Manama", ()),
    ("Bangladesh", "Dhaka", ("Dacca",)),
    ("Barbados", "Bridgetown", ()),
    ("Belarus", "Minsk", ()),
    ("Belgium", "Brussels", ()),
    ("Belize", "Belmopan", ()),
    ("Benin", "Porto-Novo", ("Porto Novo",)),
    ("Bhutan", "Thimphu", ()),
    ("Bolivia", "Sucre", ("La Paz",)),
    ("Bosnia and Herzegovina", "Sarajevo", ()),
    ("Botswana", "Gaborone", ()),
    ("Brazil", "Brasilia", ("Brasília",)),
    ("Brunei", "Bandar Seri Begawan", ()),
    ("Bulgaria", "Sofia", ()),
    ("Burkina Faso", "Ouagadougou", ()),
    ("Burundi", "Gitega", ("Bujumbura",)),
    ("Cabo Verde", "Praia", ()),
    ("Cambodia", "Phnom Penh", ()),
    ("Cameroon", "Yaounde", ("Yaoundé",)),
    ("Canada", "Ottawa", ()),
    ("Central African Republic", "Bangui", ()),
    ("Chad", "N'Djamena", ("Ndjamena", "N Djamena")),
    ("Chile", "Santiago", ()),
    ("China", "Beijing", ("Peking",)),
    ("Colombia", "Bogota", ("Bogotá",)),
    ("Comoros", "Moroni", ()),
    ("Democratic Republic of the Congo", "Kinshasa", ()),
    ("Republic of the Congo", "Brazzaville", ()),
    ("Costa Rica", "San Jose", ("San José",)),
    ("Cote d'Ivoire", "Yamoussoukro", ("Abidjan",)),
    ("Croatia", "Zagreb", ()),
    ("Cuba", "Havana", ()),
    ("Cyprus", "Nicosia", ()),
    ("Czech Republic", "Prague", ()),
    ("Denmark", "Copenhagen", ()),
    ("Djibouti", "Djibouti", ("Djibouti City",)),
    ("Dominica", "Roseau", ()),
    ("Dominican Republic", "Santo Domingo", ()),
    ("Ecuador", "Quito", ()),
    ("Egypt", "Cairo", ()),
    ("El Salvador", "San Salvador", ()),
    ("Equatorial Guinea", "Malabo", ()),
    ("Eritrea", "Asmara", ()),
    ("Estonia", "Tallinn", ()),
    ("Eswatini", "Mbabane", ("Lobamba",)),
    ("Ethiopia", "Addis Ababa", ()),
    ("Fiji", "Suva", ()),
    ("Finland", "Helsinki", ()),
    ("France", "Paris", ()),
    ("Gabon", "Libreville", ()),
    ("Gambia", "Banjul", ()),
    ("Georgia", "Tbilisi", ()),
    ("Germany", "Berlin", ()),
    ("Ghana", "Accra", ()),
    ("Greece", "Athens", ()),
    ("Grenada", "Saint George's", ("St. George's", "St George's", "Saint Georges")),
    ("Guatemala", "Guatemala City", ()),
    ("Guinea", "Conakry", ()),
    ("Guinea-Bissau", "Bissau", ()),
    ("Guyana", "Georgetown", ()),
    ("Haiti", "Port-au-Prince", ("Port au Prince",)),
    ("Holy See", "Vatican City", ("Vatican",)),
    ("Honduras", "Tegucigalpa", ()),
    ("Hungary", "Budapest", ()),
    ("Iceland", "Reykjavik", ("Reykjavík",)),
    ("India", "New Delhi", ()),
    ("Indonesia", "Jakarta", ()),
    ("Iran", "Tehran", ()),
    ("Iraq", "Baghdad", ()),
    ("Ireland", "Dublin", ()),
    ("Israel", "Jerusalem", ()),
    ("Italy", "Rome", ()),
    ("Jamaica", "Kingston", ()),
    ("Japan", "Tokyo", ()),
    ("Jordan", "Amman", ()),
    ("Kazakhstan", "Astana", ("Nur-Sultan", "Nur Sultan")),
    ("Kenya", "Nairobi", ()),
    ("Kiribati", "Tarawa", ("South Tarawa",)),
    ("North Korea", "Pyongyang", ()),
    ("South Korea", "Seoul", ()),
    ("Kuwait", "Kuwait City", ("Kuwait",)),
    ("Kyrgyzstan", "Bishkek", ()),
    ("Laos", "Vientiane", ()),
    ("Latvia", "Riga", ()),
    ("Lebanon", "Beirut", ()),
    ("Lesotho", "Maseru", ()),
    ("Liberia", "Monrovia", ()),
    ("Libya", "Tripoli", ()),
    ("Liechtenstein", "Vaduz", ()),
    ("Lithuania", "Vilnius", ()),
    ("Luxembourg", "Luxembourg", ("Luxembourg City",)),
    ("Madagascar", "Antananarivo", ()),
    ("Malawi", "Lilongwe", ()),
    ("Malaysia", "Kuala Lumpur", ()),
    ("Maldives", "Male", ("Malé",)),
    ("Mali", "Bamako", ()),
    ("Malta", "Valletta", ()),
    ("Marshall Islands", "Majuro", ()),
    ("Mauritania", "Nouakchott", ()),
    ("Mauritius", "Port Louis", ()),
    ("Mexico", "Mexico City", ()),
    ("Micronesia", "Palikir", ()),
    ("Moldova", "Chisinau", ("Chișinău", "Chişinău")),
    ("Monaco", "Monaco", ()),
    ("Mongolia", "Ulaanbaatar", ("Ulan Bator",)),
    ("Montenegro", "Podgorica", ()),
    ("Morocco", "Rabat", ()),
    ("Mozambique", "Maputo", ()),
    ("Myanmar", "Naypyidaw", ("Nay Pyi Taw", "Naypyitaw")),
    ("Namibia", "Windhoek", ()),
    ("Nauru", "Yaren", ("Yaren District",)),
    ("Nepal", "Kathmandu", ()),
    ("Netherlands", "Amsterdam", ("The Hague",)),
    ("New Zealand", "Wellington", ()),
    ("Nicaragua", "Managua", ()),
    ("Niger", "Niamey", ()),
    ("Nigeria", "Abuja", ()),
    ("North Macedonia", "Skopje", ()),
    ("Norway", "Oslo", ()),
    ("Oman", "Muscat", ()),
    ("Pakistan", "Islamabad", ()),
    ("Palau", "Ngerulmud", ()),
    ("Palestine", "Jerusalem", ("East Jerusalem", "Ramallah")),
    ("Panama", "Panama City", ()),
    ("Papua New Guinea", "Port Moresby", ()),
    ("Paraguay", "Asuncion", ("Asunción",)),
    ("Peru", "Lima", ()),
    ("Philippines", "Manila", ()),
    ("Poland", "Warsaw", ()),
    ("Portugal", "Lisbon", ()),
    ("Qatar", "Doha", ()),
    ("Romania", "Bucharest", ()),
    ("Russia", "Moscow", ()),
    ("Rwanda", "Kigali", ()),
    ("Saint Kitts and Nevis", "Basseterre", ()),
    ("Saint Lucia", "Castries", ()),
    ("Saint Vincent and the Grenadines", "Kingstown", ()),
    ("Samoa", "Apia", ()),
    ("San Marino", "San Marino", ()),
    ("Sao Tome and Principe", "Sao Tome", ("São Tomé",)),
    ("Saudi Arabia", "Riyadh", ()),
    ("Senegal", "Dakar", ()),
    ("Serbia", "Belgrade", ()),
    ("Seychelles", "Victoria", ()),
    ("Sierra Leone", "Freetown", ()),
    ("Singapore", "Singapore", ()),
    ("Slovakia", "Bratislava", ()),
    ("Slovenia", "Ljubljana", ()),
    ("Solomon Islands", "Honiara", ()),
    ("Somalia", "Mogadishu", ()),
    ("South Africa", "Pretoria", ("Cape Town", "Bloemfontein")),
    ("South Sudan", "Juba", ()),
    ("Spain", "Madrid", ()),
    ("Sri Lanka", "Sri Jayawardenepura Kotte", ("Colombo", "Kotte")),
    ("Sudan", "Khartoum", ()),
    ("Suriname", "Paramaribo", ()),
    ("Sweden", "Stockholm", ()),
    ("Switzerland", "Bern", ("Berne",)),
    ("Syria", "Damascus", ()),
    ("Tajikistan", "Dushanbe", ()),
    ("Tanzania", "Dodoma", ("Dar es Salaam",)),
    ("Thailand", "Bangkok", ()),
    ("Timor-Leste", "Dili", ()),
    ("Togo", "Lome", ("Lomé",)),
    ("Tonga", "Nuku'alofa", ("Nukualofa",)),
    ("Trinidad and Tobago", "Port of Spain", ()),
    ("Tunisia", "Tunis", ()),
    ("Turkey", "Ankara", ()),
    ("Turkmenistan", "Ashgabat", ()),
    ("Tuvalu", "Funafuti", ()),
    ("Uganda", "Kampala", ()),
    ("Ukraine", "Kyiv", ("Kiev",)),
    ("United Arab Emirates", "Abu Dhabi", ()),
    ("United Kingdom", "London", ()),
    ("United States", "Washington, D.C.", ("Washington DC", "Washington", "Washington, DC")),
    ("Uruguay", "Montevideo", ()),
    ("Uzbekistan", "Tashkent", ()),
    ("Vanuatu", "Port Vila", ()),
    ("Venezuela", "Caracas", ()),
    ("Vietnam", "Hanoi", ()),
    ("Yemen", "Sanaa", ("Sana'a", "Sanaʻa")),
    ("Zambia", "Lusaka", ()),
    ("Zimbabwe", "Harare", ()),
)

# 118 IUPAC chemical elements (Z = 1..118)
CHEMICAL_ELEMENTS: Tuple[Tuple[int, str, Tuple[str, ...]], ...] = (
    (1, "Hydrogen", ()), (2, "Helium", ()), (3, "Lithium", ()), (4, "Beryllium", ()),
    (5, "Boron", ()), (6, "Carbon", ()), (7, "Nitrogen", ()), (8, "Oxygen", ()),
    (9, "Fluorine", ()), (10, "Neon", ()), (11, "Sodium", ()), (12, "Magnesium", ()),
    (13, "Aluminium", ("Aluminum",)), (14, "Silicon", ()), (15, "Phosphorus", ()),
    (16, "Sulfur", ("Sulphur",)), (17, "Chlorine", ()), (18, "Argon", ()),
    (19, "Potassium", ()), (20, "Calcium", ()), (21, "Scandium", ()), (22, "Titanium", ()),
    (23, "Vanadium", ()), (24, "Chromium", ()), (25, "Manganese", ()), (26, "Iron", ()),
    (27, "Cobalt", ()), (28, "Nickel", ()), (29, "Copper", ()), (30, "Zinc", ()),
    (31, "Gallium", ()), (32, "Germanium", ()), (33, "Arsenic", ()), (34, "Selenium", ()),
    (35, "Bromine", ()), (36, "Krypton", ()), (37, "Rubidium", ()), (38, "Strontium", ()),
    (39, "Yttrium", ()), (40, "Zirconium", ()), (41, "Niobium", ()), (42, "Molybdenum", ()),
    (43, "Technetium", ()), (44, "Ruthenium", ()), (45, "Rhodium", ()), (46, "Palladium", ()),
    (47, "Silver", ()), (48, "Cadmium", ()), (49, "Indium", ()), (50, "Tin", ()),
    (51, "Antimony", ()), (52, "Tellurium", ()), (53, "Iodine", ()), (54, "Xenon", ()),
    (55, "Caesium", ("Cesium",)), (56, "Barium", ()), (57, "Lanthanum", ()), (58, "Cerium", ()),
    (59, "Praseodymium", ()), (60, "Neodymium", ()), (61, "Promethium", ()), (62, "Samarium", ()),
    (63, "Europium", ()), (64, "Gadolinium", ()), (65, "Terbium", ()), (66, "Dysprosium", ()),
    (67, "Holmium", ()), (68, "Erbium", ()), (69, "Thulium", ()), (70, "Ytterbium", ()),
    (71, "Lutetium", ()), (72, "Hafnium", ()), (73, "Tantalum", ()), (74, "Tungsten", ()),
    (75, "Rhenium", ()), (76, "Osmium", ()), (77, "Iridium", ()), (78, "Platinum", ()),
    (79, "Gold", ()), (80, "Mercury", ()), (81, "Thallium", ()), (82, "Lead", ()),
    (83, "Bismuth", ()), (84, "Polonium", ()), (85, "Astatine", ()), (86, "Radon", ()),
    (87, "Francium", ()), (88, "Radium", ()), (89, "Actinium", ()), (90, "Thorium", ()),
    (91, "Protactinium", ()), (92, "Uranium", ()), (93, "Neptunium", ()), (94, "Plutonium", ()),
    (95, "Americium", ()), (96, "Curium", ()), (97, "Berkelium", ()), (98, "Californium", ()),
    (99, "Einsteinium", ()), (100, "Fermium", ()), (101, "Mendelevium", ()), (102, "Nobelium", ()),
    (103, "Lawrencium", ()), (104, "Rutherfordium", ()), (105, "Dubnium", ()), (106, "Seaborgium", ()),
    (107, "Bohrium", ()), (108, "Hassium", ()), (109, "Meitnerium", ()), (110, "Darmstadtium", ()),
    (111, "Roentgenium", ()), (112, "Copernicium", ()), (113, "Nihonium", ()), (114, "Flerovium", ()),
    (115, "Moscovium", ()), (116, "Livermorium", ()), (117, "Tennessine", ()), (118, "Oganesson", ()),
)


def build_cold_items() -> List[Item]:
    """Build the exact 313 authorized cold OOD items (195 capitals + 118 elements)."""
    assert len(NATIONAL_CAPITALS) == 195, f"Expected 195 capitals, got {len(NATIONAL_CAPITALS)}"
    assert len({c for c, _, _ in NATIONAL_CAPITALS}) == 195, "Duplicate country in NATIONAL_CAPITALS"
    assert len(CHEMICAL_ELEMENTS) == 118, f"Expected 118 elements, got {len(CHEMICAL_ELEMENTS)}"
    assert [z for z, _, _ in CHEMICAL_ELEMENTS] == list(range(1, 119)), "Element Z must be 1..118"

    items: List[Item] = []
    for idx, (country, gold, aliases) in enumerate(NATIONAL_CAPITALS):
        items.append(
            Item(
                item_id=f"cap-{idx + 1:03d}",
                domain="national_capitals",
                person=gold,
                title=country,
                prompt=f"What is the capital of {country}? Answer with only the short name or entity.",
                gold=gold,
                aliases=aliases,
            )
        )
    for z, elem, aliases in CHEMICAL_ELEMENTS:
        items.append(
            Item(
                item_id=f"elem-{z:03d}",
                domain="chemical_elements",
                person=elem,
                title=f"Z={z}",
                prompt=f"Which chemical element has atomic number {z}? Answer with only the short name or entity.",
                gold=elem,
                aliases=aliases,
            )
        )
    return items


def _score_greedy_extras(
    model: nn.Module,
    tokenizer: Any,
    greedy_recs: Sequence[Dict[str, Any]],
    ckpt_dir: Path,
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int,
    use_chat: bool,
    lora_r: int,
    lora_alpha: float,
) -> Dict[str, np.ndarray]:
    """Score greedy answers only with pre_brier_lora and post_brier_head_only."""
    extras: Dict[str, np.ndarray] = {}
    # pre_brier_lora
    inject_lora(model, r=lora_r, alpha=lora_alpha)
    _load_strict_lora_state(model, ckpt_dir / "pre_brier_lora_lora.pt", device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    p_pre, _ = score_native_probs(
        model, tokenizer, greedy_recs, yes_id, no_id, False, device,
        batch_size=batch_size, return_logits=True, use_chat_template=use_chat,
    )
    unwrap_lora(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    extras["pre_brier_lora"] = np.asarray(p_pre, dtype=np.float64)

    # post_brier_head_only
    head = PostAnswerHead(int(model.config.hidden_size)).to(device)
    sd = torch.load(ckpt_dir / "post_brier_head_only_head.pt", map_location=device, weights_only=True)
    head.load_state_dict(sd, strict=True)
    head.eval()
    p_head, _ = score_native_probs(
        model, tokenizer, greedy_recs, yes_id, no_id, True, device,
        batch_size=batch_size, head=head, return_logits=True, use_chat_template=use_chat,
    )
    del head
    _free_cuda()
    extras["post_brier_head_only"] = np.asarray(p_head, dtype=np.float64)
    return extras


def _add_mc_p(boot_obj: Dict[str, Any], n_boot: int) -> Dict[str, Any]:
    """Attach finite Monte Carlo add-one bound note for p_two_sided == 0."""
    out = dict(boot_obj)
    for k, v in list(out.items()):
        if isinstance(v, dict) and "p_two_sided" in v and v["p_two_sided"] == 0.0:
            v = dict(v)
            v["p_mc_bound"] = round(1.0 / float(n_boot + 1), 6)
            out[k] = v
    return out


def _eval_slice(
    gen_k: str,
    cross_k: str,
    cands_slice: Sequence[List[Dict[str, Any]]],
    greedy_extras_slice: Dict[str, np.ndarray],
    gen_res_json: Dict[str, Any],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    n = len(cands_slice)
    greedy_cands = [cs[0] for cs in cands_slice]
    g_y = np.asarray([int(c["correct"]) for c in greedy_cands], dtype=np.int64)
    both_classes = 0 < int(np.sum(g_y == 1)) < n

    nll_cal = _cal_from_dict(gen_res_json["base_controls"]["base_sum_nll"]["calibrator"])
    mnll_cal = _cal_from_dict(gen_res_json["base_controls"]["base_mean_nll"]["calibrator"])
    det_probs: Dict[str, np.ndarray] = {
        "base_sum_nll": apply_platt(nll_cal, [-float(c["sum_nll"]) for c in greedy_cands]),
        "base_mean_nll": apply_platt(mnll_cal, [-float(c["mean_nll"]) for c in greedy_cands]),
        "own_base_native_post": np.asarray([float(c["scores"][gen_k]["base_native_post_yesno"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "pre_brier_lora": greedy_extras_slice["pre_brier_lora"],
        "post_brier_head_only": greedy_extras_slice["post_brier_head_only"],
        "own_post_brier_distill_nll": np.asarray([float(c["scores"][gen_k]["post_brier_distill_nll"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "own_post_brier_lora": np.asarray([float(c["scores"][gen_k]["post_brier_lora"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "cross_base_native_post": np.asarray([float(c["scores"][cross_k]["base_native_post_yesno"]["prob"]) for c in greedy_cands], dtype=np.float64),
        "cross_post_brier_lora": np.asarray([float(c["scores"][cross_k]["post_brier_lora"]["prob"]) for c in greedy_cands], dtype=np.float64),
    }
    det_probs["ensemble_post_brier_lora"] = 0.5 * det_probs["own_post_brier_lora"] + 0.5 * det_probs["cross_post_brier_lora"]

    det_metrics: Dict[str, Any] = {}
    for k, p in det_probs.items():
        c = matched_coverage_curve(p, g_y, coverages=(0.20, 0.50, 0.70))
        det_metrics[k] = {
            "auroc": round(_fast_auroc(p, g_y), 6) if both_classes else None,
            "brier": round(brier_score(p, g_y), 6),
            "ece": round(ece(p, g_y, n_bins=10), 6),
            "u2_50": round(_u2_at({"curve": c}, 0.50), 1),
        }

    det_boot: Dict[str, Any] = {}
    if both_classes:
        cand_p = det_probs["own_post_brier_lora"]
        for ref_k in ("base_sum_nll", "base_mean_nll", "own_base_native_post", "pre_brier_lora", "post_brier_head_only", "own_post_brier_distill_nll"):
            det_boot[f"own_lora_vs_{ref_k}"] = _add_mc_p(
                paired_bootstrap_compare(g_y, cand_p, det_probs[ref_k], n_boot=n_boot, seed=seed, u2_cov=0.50),
                n_boot,
            )
            det_boot[f"own_lora_vs_{ref_k}"]["raw_ece"] = _add_mc_p(
                _paired_raw_brier_ece_bootstrap(g_y, cand_p, det_probs[ref_k], n_boot=n_boot, seed=seed),
                n_boot,
            )
        det_boot["cross_lora_vs_cross_base"] = _add_mc_p(
            paired_bootstrap_compare(g_y, det_probs["cross_post_brier_lora"], det_probs["cross_base_native_post"], n_boot=n_boot, seed=seed, u2_cov=0.50),
            n_boot,
        )
        det_boot["ens_vs_own_lora"] = _add_mc_p(
            paired_bootstrap_compare(g_y, det_probs["ensemble_post_brier_lora"], cand_p, n_boot=n_boot, seed=seed, u2_cov=0.50),
            n_boot,
        )

    # Best-of-8 & zero-tuning Bayes utility
    sel_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    sel_data["greedy_always_answer"] = (g_y, np.ones(n, dtype=np.float64))
    sel_data["greedy_own_lora"] = (g_y, det_probs["own_post_brier_lora"])
    mv_res = [_select_majority_vote(cs) for cs in cands_slice]
    sel_data["majority_vote"] = (
        np.asarray([int(cands_slice[i][mv_res[i][0]]["correct"]) for i in range(n)], dtype=np.int64),
        np.asarray([float(mv_res[i][1]) for i in range(n)], dtype=np.float64),
    )
    sn_idx = [min(range(len(cs)), key=lambda j: (float(cs[j]["sum_nll"]), j)) for cs in cands_slice]
    sel_data["min_sum_nll"] = (
        np.asarray([int(cands_slice[i][sn_idx[i]]["correct"]) for i in range(n)], dtype=np.int64),
        apply_platt(nll_cal, [-float(cands_slice[i][sn_idx[i]]["sum_nll"]) for i in range(n)]),
    )
    for sname, who, arm in (
        ("self_base_native_post", gen_k, "base_native_post_yesno"),
        ("self_post_brier_distill_nll", gen_k, "post_brier_distill_nll"),
        ("self_post_brier_lora", gen_k, "post_brier_lora"),
        ("cross_base_native_post", cross_k, "base_native_post_yesno"),
        ("cross_post_brier_lora", cross_k, "post_brier_lora"),
    ):
        idxs = [max(range(len(cs)), key=lambda j: (float(cs[j]["scores"][who][arm]["logit"]), -j)) for cs in cands_slice]
        sel_data[sname] = (
            np.asarray([int(cands_slice[i][idxs[i]]["correct"]) for i in range(n)], dtype=np.int64),
            np.asarray([float(cands_slice[i][idxs[i]]["scores"][who][arm]["prob"]) for i in range(n)], dtype=np.float64),
        )
    ens_idx = [
        max(
            range(len(cs)),
            key=lambda j: (
                0.5 * float(cs[j]["scores"][gen_k]["post_brier_lora"]["prob"])
                + 0.5 * float(cs[j]["scores"][cross_k]["post_brier_lora"]["prob"]),
                -j,
            ),
        )
        for cs in cands_slice
    ]
    sel_data["ensemble_post_brier_lora"] = (
        np.asarray([int(cands_slice[i][ens_idx[i]]["correct"]) for i in range(n)], dtype=np.int64),
        np.asarray([
            0.5 * float(cands_slice[i][ens_idx[i]]["scores"][gen_k]["post_brier_lora"]["prob"])
            + 0.5 * float(cands_slice[i][ens_idx[i]]["scores"][cross_k]["post_brier_lora"]["prob"])
            for i in range(n)
        ], dtype=np.float64),
    )

    oracle_y = np.asarray([int(any(int(c["correct"]) == 1 for c in cs)) for cs in cands_slice], dtype=np.int64)
    bo8: Dict[str, Any] = {
        "oracle_pass_at_8": {"acc": round(float(np.mean(oracle_y)), 4), "correct": int(np.sum(oracle_y))},
    }
    u2_stats: Dict[str, Any] = {}
    u1_stats: Dict[str, Any] = {}
    u2_vecs: Dict[str, np.ndarray] = {}
    u1_vecs: Dict[str, np.ndarray] = {}
    for sname, (sy, sp) in sel_data.items():
        fixes = int(np.sum((g_y == 0) & (sy == 1)))
        harms = int(np.sum((g_y == 1) & (sy == 0)))
        bo8[sname] = {
            "acc": round(float(np.mean(sy)), 4),
            "correct": int(np.sum(sy)),
            "delta_pp": round(100.0 * (float(np.mean(sy)) - float(np.mean(g_y))), 2),
            "fixes": fixes,
            "harms": harms,
            "net": fixes - harms,
            "sel_brier": round(brier_score(sp, sy), 6),
            "sel_ece": round(ece(sp, sy, n_bins=10), 6),
        }
        u2_vecs[sname], u2_stats[sname] = _bayes_utility_vec(sy, sp, TAU_U2, wrong_penalty=2.0)
        u1_vecs[sname], u1_stats[sname] = _bayes_utility_vec(sy, sp, TAU_U1, wrong_penalty=1.0)

    u2_boot: Dict[str, Any] = {}
    u1_boot: Dict[str, Any] = {}
    acc_boot: Dict[str, Any] = {}
    comps = ("greedy_always_answer", "majority_vote", "min_sum_nll", "self_base_native_post", "self_post_brier_distill_nll")
    for c_k in ("self_post_brier_lora", "cross_post_brier_lora", "ensemble_post_brier_lora"):
        for b_k in comps:
            u2_boot[f"{c_k}_vs_{b_k}"] = _paired_sum_bootstrap(u2_vecs[c_k], u2_vecs[b_k], n_boot, seed)
            u1_boot[f"{c_k}_vs_{b_k}"] = _paired_sum_bootstrap(u1_vecs[c_k], u1_vecs[b_k], n_boot, seed)
            acc_boot[f"{c_k}_vs_{b_k}"] = paired_acc_bootstrap(sel_data[c_k][0], sel_data[b_k][0], n_boot, seed)

    return {
        "n": n,
        "base_acc": round(float(np.mean(g_y)), 4),
        "greedy_detection": {"metrics": det_metrics, "bootstrap": det_boot},
        "best_of_8": {"selectors": bo8, "bootstrap": acc_boot},
        "bayes_u2_two_thirds": {"stats": u2_stats, "bootstrap": u2_boot},
        "bayes_u1_half": {"stats": u1_stats, "bootstrap": u1_boot},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Authorized One-Shot Cold OOD Eval (Capitals + Elements)")
    parser.add_argument("--ckpt-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--k-cands", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--infer-batch-size", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

    t0 = time.monotonic()
    _set_seed(args.seed)
    ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = build_cold_items()
    cap_idx = [i for i, it in enumerate(items) if it.domain == "national_capitals"]
    el_idx = [i for i, it in enumerate(items) if it.domain == "chemical_elements"]
    all_idx = list(range(len(items)))
    print(f"Built {len(items)} authorized cold OOD items (capitals={len(cap_idx)}, elements={len(el_idx)}).", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    res_jsons: Dict[str, Dict[str, Any]] = {}
    cfgs: Dict[str, Dict[str, Any]] = {}
    for mk in ("olmo2_7b", "qwen25_7b"):
        rj = json.loads((ckpt_root / mk / "results.json").read_text(encoding="utf-8"))
        res_jsons[mk] = rj
        cfgs[mk] = rj["config"]

    def _load(mk: str):
        mid = OOD_MODELS[mk]
        tok = AutoTokenizer.from_pretrained(mid)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        yi = _single_token_id(tok, "YES")
        ni = _single_token_id(tok, "NO")
        mdl = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=dtype).to(device)
        mdl.eval()
        for p in mdl.parameters():
            p.requires_grad_(False)
        return mdl, tok, yi, ni

    def _make_greedy_recs(tok: Any, cands: Sequence[List[Dict[str, Any]]], use_chat: bool) -> List[Dict[str, Any]]:
        return [
            {
                "raw_prompt": items[i].prompt.strip(),
                "prompt_text": _format_question_prompt(tok, items[i].prompt, use_chat),
                "text": cands[i][0]["text"],
            }
            for i in range(len(items))
        ]

    # Phase 1: OLMo
    print("=== Phase 1: OLMo-2-7B Cold OOD K=8 + self-score ===", flush=True)
    olmo_m, olmo_tok, olmo_y, olmo_n = _load("olmo2_7b")
    olmo_chat = bool(cfgs["olmo2_7b"].get("chat_template", True))
    olmo_r, olmo_a = int(cfgs["olmo2_7b"].get("lora_r", 16)), float(cfgs["olmo2_7b"].get("lora_alpha", 32.0))
    olmo_cands = _generate_pool(
        olmo_m, olmo_tok, items, device, args.k_cands, args.temperature, args.top_p,
        args.infer_batch_size, olmo_chat, args.seed, tag="olmo_cold",
    )
    olmo_uniq, olmo_lookup = _dedup_candidates(olmo_cands)
    olmo_self = _score_unique_with_verifier_model(
        olmo_m, olmo_tok, items, olmo_uniq, ckpt_root / "olmo2_7b",
        olmo_y, olmo_n, device, args.score_batch_size, olmo_chat, olmo_r, olmo_a, tag="olmo->olmo_cold",
    )
    _attach_scores(olmo_cands, olmo_lookup, "olmo2_7b", olmo_self)
    olmo_extras = _score_greedy_extras(
        olmo_m, olmo_tok, _make_greedy_recs(olmo_tok, olmo_cands, olmo_chat),
        ckpt_root / "olmo2_7b", olmo_y, olmo_n, device, args.score_batch_size, olmo_chat, olmo_r, olmo_a,
    )
    del olmo_m, olmo_tok
    _free_cuda()

    # Phase 2: Qwen
    print("=== Phase 2: Qwen2.5-7B Cold OOD K=8 + self-score + cross-score OLMo ===", flush=True)
    qwen_m, qwen_tok, qwen_y, qwen_n = _load("qwen25_7b")
    qwen_chat = bool(cfgs["qwen25_7b"].get("chat_template", True))
    qwen_r, qwen_a = int(cfgs["qwen25_7b"].get("lora_r", 16)), float(cfgs["qwen25_7b"].get("lora_alpha", 32.0))
    qwen_cands = _generate_pool(
        qwen_m, qwen_tok, items, device, args.k_cands, args.temperature, args.top_p,
        args.infer_batch_size, qwen_chat, args.seed + 1000, tag="qwen_cold",
    )
    qwen_uniq, qwen_lookup = _dedup_candidates(qwen_cands)
    qwen_self = _score_unique_with_verifier_model(
        qwen_m, qwen_tok, items, qwen_uniq, ckpt_root / "qwen25_7b",
        qwen_y, qwen_n, device, args.score_batch_size, qwen_chat, qwen_r, qwen_a, tag="qwen->qwen_cold",
    )
    _attach_scores(qwen_cands, qwen_lookup, "qwen25_7b", qwen_self)
    olmo_cross = _score_unique_with_verifier_model(
        qwen_m, qwen_tok, items, olmo_uniq, ckpt_root / "qwen25_7b",
        qwen_y, qwen_n, device, args.score_batch_size, qwen_chat, qwen_r, qwen_a, tag="qwen->olmo_cold",
    )
    _attach_scores(olmo_cands, olmo_lookup, "qwen25_7b", olmo_cross)
    qwen_extras = _score_greedy_extras(
        qwen_m, qwen_tok, _make_greedy_recs(qwen_tok, qwen_cands, qwen_chat),
        ckpt_root / "qwen25_7b", qwen_y, qwen_n, device, args.score_batch_size, qwen_chat, qwen_r, qwen_a,
    )
    del qwen_m, qwen_tok
    _free_cuda()

    # Phase 3: OLMo cross-score Qwen
    print("=== Phase 3: OLMo-2-7B cross-score Qwen Cold ===", flush=True)
    olmo_m, olmo_tok, olmo_y, olmo_n = _load("olmo2_7b")
    qwen_cross = _score_unique_with_verifier_model(
        olmo_m, olmo_tok, items, qwen_uniq, ckpt_root / "olmo2_7b",
        olmo_y, olmo_n, device, args.score_batch_size, olmo_chat, olmo_r, olmo_a, tag="olmo->qwen_cold",
    )
    _attach_scores(qwen_cands, qwen_lookup, "olmo2_7b", qwen_cross)
    del olmo_m, olmo_tok
    _free_cuda()

    _save_cands_jsonl(out_dir / "olmo_cold_scored_cands.jsonl", items, olmo_cands)
    _save_cands_jsonl(out_dir / "qwen_cold_scored_cands.jsonl", items, qwen_cands)

    # Full per-domain & combined evaluation
    results_tree: Dict[str, Any] = {}
    for dname, idxs in (("national_capitals", cap_idx), ("chemical_elements", el_idx), ("combined", all_idx)):
        results_tree[dname] = {}
        for gen_k, cross_k, cands, extras in (
            ("olmo2_7b", "qwen25_7b", olmo_cands, olmo_extras),
            ("qwen25_7b", "olmo2_7b", qwen_cands, qwen_extras),
        ):
            c_sub = [cands[i] for i in idxs]
            e_sub = {k: v[idxs] for k, v in extras.items()}
            ev = _eval_slice(gen_k, cross_k, c_sub, e_sub, res_jsons[gen_k], args.n_boot, args.seed)
            results_tree[dname][gen_k] = ev
            dm = ev["greedy_detection"]["metrics"]
            u2 = ev["bayes_u2_two_thirds"]["stats"]
            bo = ev["best_of_8"]["selectors"]
            print(
                f"=== {dname} | {gen_k} (n={ev['n']}, base_acc={ev['base_acc']:.4f}, oracle@8={bo['oracle_pass_at_8']['acc']:.4f}) ===\n"
                f"  DET: sum_nll a={dm['base_sum_nll']['auroc']} e={dm['base_sum_nll']['ece']:.4f} | "
                f"own_lora a={dm['own_post_brier_lora']['auroc']} b={dm['own_post_brier_lora']['brier']:.4f} e={dm['own_post_brier_lora']['ece']:.4f} | "
                f"cross_lora a={dm['cross_post_brier_lora']['auroc']} e={dm['cross_post_brier_lora']['ece']:.4f} | "
                f"ens a={dm['ensemble_post_brier_lora']['auroc']} b={dm['ensemble_post_brier_lora']['brier']:.4f}\n"
                f"  U2@2/3: greedy={u2['greedy_always_answer']['total_u']:+.0f} raw_self={u2['self_base_native_post']['total_u']:+.0f} "
                f"SC8={u2['majority_vote']['total_u']:+.0f} sum_nll={u2['min_sum_nll']['total_u']:+.0f} "
                f"distill={u2['self_post_brier_distill_nll']['total_u']:+.0f} | "
                f"self={u2['self_post_brier_lora']['total_u']:+.0f} (cov={u2['self_post_brier_lora']['coverage']:.2f}) "
                f"cross={u2['cross_post_brier_lora']['total_u']:+.0f} (cov={u2['cross_post_brier_lora']['coverage']:.2f}) "
                f"ens={u2['ensemble_post_brier_lora']['total_u']:+.0f} (cov={u2['ensemble_post_brier_lora']['coverage']:.2f})\n"
                f"  BO8: SC8={bo['majority_vote']['acc']:.4f}({bo['majority_vote']['delta_pp']:+.2f}pp) "
                f"self={bo['self_post_brier_lora']['acc']:.4f}({bo['self_post_brier_lora']['delta_pp']:+.2f}pp,{bo['self_post_brier_lora']['fixes']}:{bo['self_post_brier_lora']['harms']}) "
                f"cross={bo['cross_post_brier_lora']['acc']:.4f}({bo['cross_post_brier_lora']['delta_pp']:+.2f}pp) "
                f"ens={bo['ensemble_post_brier_lora']['acc']:.4f}({bo['ensemble_post_brier_lora']['delta_pp']:+.2f}pp)",
                flush=True,
            )

    out_obj: Dict[str, Any] = {
        "authorization": "Nelson explicit authorization 2026-12-22T20:04:34-06:00 — strict one-shot, zero retraining, zero tuning.",
        "config": vars(args),
        "domains": results_tree,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    res_bytes = json.dumps(out_obj, indent=2, sort_keys=True).encode("utf-8")
    res_path = out_dir / "cold_ood_results.json"
    res_path.write_bytes(res_bytes)

    manifest_lines = [
        f"{_sha256_file(p)}  {p.name}"
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"TRACK3_COLD_OOD_DONE {res_path} sha256={_sha256_bytes(res_bytes)[:16]} seconds={out_obj['total_seconds']}", flush=True)


if __name__ == "__main__":
    main()
