# Target-Weight-Free Cross-Family Verification: Untrained Baselines, Conditional Shift, and Limits of Mid-Depth Localization

**Author:** Nelson Dsouza ([ORCID: 0009-0008-5328-2722](https://orcid.org/0009-0008-5328-2722))  
**Preprint (Zenodo DOI):** [10.5281/zenodo.25574482](https://doi.org/10.5281/zenodo.25574482)  
**Plain-language summary:** [nelsondsouza.dev/research/target-weight-free-verification](https://www.nelsondsouza.dev/research/target-weight-free-verification)

---

## Overview

This repository contains the reproducible code, SHA-256-verified experimental artifacts (`19` JSON logs), and figure/bibliography verification scripts for:

> **Target-Weight-Free Cross-Family Verification: Untrained Baselines, Conditional Shift, and Limits of Mid-Depth Localization**

Key empirical artifacts included:
- Untrained cross-family prompting vs. trained LoRA verifiers (`OLMo-2-1124-7B-Instruct`, `Qwen2.5-7B-Instruct`) and blind third-family evaluation (`Meta-Llama-3.1-8B-Instruct`) across PopQA, TriviaQA, National Capitals (`n=195`), and Chemical Elements (`n=118`).
- Label-free Saerens EM, source-dev LLR temperature scaling (`T_LLR`), and BCTS calibration under target-conditional logit shift.
- Balanced-source (`TriviaQA`, ~46–48% base accuracy, seed-disjoint) LoRA training controls and untrained 3-shot / 96-token chain-of-thought (CoT) cross-family judge controls (`v4_option_b_controls_results.json`, `scripts/run_v4_option_b_controls.py`).
- Mechanistic quarter-band LoRA decomposition, seed-disjoint 11-mask localization (`0/971` overlap), and matched-budget causal training controls.

---

## Quickstart

Verify all `19` SHA-256-stamped experimental result files against `data/verified_runs/MANIFEST.json` (zero external dependencies):

```bash
python3 verify_manifest.py
```

Expected output:

```text
19/19 SHA-256 OK
```

### Run CPU Smoke Tests & Regenerate Paper Artifacts

```bash
# Run CPU unit/smoke tests for calibration, cold-domain guard, and LoRA trainer
python3 scripts/test_smoke.py

# Regenerate the unified experimental log from the 19 verified JSONs
python3 paper/inputs/extract_experimental_log.py

# Regenerate publication figures (requires matplotlib & numpy)
python3 paper/figures/scripts/make_fig1.py
python3 paper/figures/scripts/make_fig2.py
python3 paper/figures/scripts/make_fig3.py
python3 paper/figures/scripts/make_fig4.py
```

---

## Repository Structure

```text
.
├── verify_manifest.py               # 0-dependency SHA-256 integrity check (19/19 JSONs)
├── data/
│   └── verified_runs/
│       ├── MANIFEST.json            # Exact byte counts and SHA-256 digests
│       └── *.json                   # 19 SHA-256-verified experimental JSON artifacts
├── scripts/                         # Training, evaluation, EM, and mechanistic analysis code
├── paper/
│   ├── figures/scripts/             # Publication figure generation scripts (Figures 1–4)
│   ├── inputs/                      # Experimental log extractor
│   └── literature/                  # references.bib and live bibliographic verifier
├── README.md
└── LICENSE
```

---

## Citation

```bibtex
@misc{dsouza2026weightfree,
  title         = {Target-Weight-Free Cross-Family Verification: Untrained Baselines, Conditional Shift, and Limits of Mid-Depth Localization},
  author        = {Dsouza, Nelson},
  year          = {2026},
  doi           = {10.5281/zenodo.25574482},
  url           = {https://doi.org/10.5281/zenodo.25574482},
  note          = {Zenodo preprint, ORCID: 0009-0008-5328-2722}
}
```

---

## License

- **Code** (`scripts/`, `verify_manifest.py`, `paper/figures/scripts/`, `paper/inputs/`, `paper/literature/verify_bib.py`): [MIT License](LICENSE)
- **Data & Paper Artifacts** (`data/verified_runs/`, `paper/literature/references.bib`): [CC BY 4.0](LICENSE)
