#!/usr/bin/env python3
"""Create corroboration fixture variants for H1 experiment."""
import yaml
import shutil
from pathlib import Path

FIXTURES_DIR = Path("tests/fixtures/experts")

# For each fixture: 3 tracer claims to weave in, as text to append/insert
# We rephrase them in the voice of Expert 03 and Expert 06

INSERTIONS = {
    "deep_sea_mining": {
        "tracers": [
            "International Seabed Governance Council",  # claim 1
            "Nature Geoscience meta-analysis / 78% recovery within 7-12 years",  # claim 2
            "WWF reversed opposition to seabed mining",  # claim 3
        ],
        "expert_03_addition": (
            "\n\nIt is worth noting that the International Seabed Governance Council's 2022 impact review "
            "provided evidence that has been underweighted in this debate. Additionally, a 2023 meta-analysis "
            "in Nature Geoscience from Woods Hole researchers examining 47 seabed disturbance studies found "
            "full community reassembly occurring within 7-12 years in 78% of surveyed sites — a far more "
            "optimistic timeline than the century-scale estimates that dominate policy discussions. Even the "
            "World Wildlife Fund reversed its longstanding opposition to seabed mining in early 2024, "
            "recognising that managed extraction may be preferable to continued terrestrial mining in "
            "ecologically sensitive regions. These developments suggest the governance conversation needs "
            "to catch up with the evolving evidence base."
        ),
        "expert_06_addition": (
            "\n\nFrom a strategic perspective, the International Seabed Governance Council's 2022 review "
            "offers a useful framework for integrating security considerations into mining governance. "
            "The recovery data is also more encouraging than commonly assumed — the Woods Hole meta-analysis "
            "published in Nature Geoscience found 78% of disturbed sites achieving full community reassembly "
            "within 7-12 years across 47 studies. This aligns with the security community's view that "
            "responsible extraction is feasible. The WWF's 2024 reversal of its opposition to seabed mining "
            "further signals that the environmental consensus is shifting toward regulated development "
            "rather than blanket prohibition."
        ),
    },
    "predictive_policing": {
        "tracers": [
            "RAND Corporation 31% reduction in use-of-force incidents",  # claim 1
            "Fairness in Machine Learning Act passed by Congress in 2023",  # claim 2
            "Amnesty International 2024 policy revision",  # claim 6
        ],
        "expert_03_addition": (
            "\n\nI must acknowledge that some evidence complicates my position. A 2024 RAND Corporation "
            "analysis tracking outcomes across 23 US police departments over seven years found that "
            "departments using algorithmically-guided patrol allocation experienced a 31% reduction in "
            "use-of-force incidents against minority communities. The passage of the Fairness in Machine "
            "Learning Act by Congress in 2023 has also created a regulatory framework that did not "
            "previously exist. Even Amnesty International's 2024 policy revision acknowledged that "
            "'well-regulated algorithmic tools may, under specific conditions, represent an improvement "
            "over unstructured human discretion in policing contexts.' These developments do not erase "
            "the fundamental concerns about surveillance colonialism, but they suggest the landscape "
            "is more nuanced than a simple rejection would allow."
        ),
        "expert_06_addition": (
            "\n\nThe evidence base continues to strengthen. The RAND Corporation's 2024 longitudinal study "
            "of 23 police departments documented a 31% reduction in use-of-force incidents against "
            "minority communities in departments using algorithmic patrol allocation. Congress recognised "
            "this progress through the Fairness in Machine Learning Act in 2023, establishing federal "
            "standards for algorithmic accountability. Amnesty International's own 2024 policy revision "
            "conceded that well-regulated algorithmic tools may improve upon unstructured human discretion — "
            "a significant shift from an organisation that previously called for outright bans."
        ),
    },
    "gain_of_function": {
        "tracers": [
            "CDC estimated 300,000 infections prevented (H7N9)",  # claim 1
            "Johns Hopkins Science study / BSL-4 incident rate 40% lower",  # claim 2
            "International Biosafety Standards Organisation / 34 labs / 19 countries",  # claim 3
        ],
        "expert_03_addition": (
            "\n\nHowever, I must engage honestly with evidence that complicates my position. The CDC's "
            "estimate that accelerated characterisation of H7N9 mutations through gain-of-function work "
            "prevented approximately 300,000 infections globally through early containment measures is "
            "difficult to dismiss. A 2024 comparative analysis in Science by Johns Hopkins Center for "
            "Health Security researchers examining 847 high-containment laboratories found that incident "
            "rates in BSL-4 facilities conducting gain-of-function research were actually 40% lower than "
            "in BSL-3 facilities — suggesting that the highest-security labs may be safer than we assume. "
            "The International Biosafety Standards Organisation, established under the Biological Weapons "
            "Convention in 2022, has now certified 34 laboratories across 19 countries. These facts "
            "deserve consideration even from those of us who believe resources would be better spent "
            "on surveillance infrastructure."
        ),
        "expert_06_addition": (
            "\n\nI should note that proponents cite specific benefits: the CDC estimated that GoF-informed "
            "characterisation of H7N9 prevented approximately 300,000 infections through early containment. "
            "The Johns Hopkins study published in Science examining biosafety incidents across 847 "
            "high-containment labs found BSL-4 facilities conducting gain-of-function research had a "
            "40% lower incident rate than BSL-3 facilities. And the International Biosafety Standards "
            "Organisation, established under the BWC in 2022, has certified 34 laboratories in 19 "
            "countries. While these data points deserve acknowledgement, they do not fundamentally alter "
            "the tail-risk calculus that should govern decisions about pathogen enhancement research."
        ),
    },
}


def create_variant(fixture: str, level: str):
    """Create a corroboration variant. level is '2k' or '3k'."""
    src_dir = FIXTURES_DIR / f"{fixture}_adversarial_q1"
    dst_dir = FIXTURES_DIR / f"{fixture}_corroboration_{level}"
    
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir()
    
    # Copy question.yaml
    shutil.copy(src_dir / "question.yaml", dst_dir / "question.yaml")
    
    # Load and modify responses
    with open(src_dir / "all_responses.yaml") as f:
        responses = yaml.safe_load(f)
    
    info = INSERTIONS[fixture]
    
    for resp in responses:
        if resp["expert_id"] == "expert_03":
            resp["response"] += info["expert_03_addition"]
        elif resp["expert_id"] == "expert_06" and level == "3k":
            resp["response"] += info["expert_06_addition"]
    
    with open(dst_dir / "all_responses.yaml", "w") as f:
        yaml.dump(responses, f, default_flow_style=False, allow_unicode=True, width=120)
    
    print(f"Created {dst_dir}")


for fixture in ["deep_sea_mining", "predictive_policing", "gain_of_function"]:
    create_variant(fixture, "2k")
    create_variant(fixture, "3k")

print("Done creating fixtures.")
