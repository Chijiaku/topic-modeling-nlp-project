"""Dataset acquisition and small hand-written cross-domain sample documents."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sklearn.datasets import fetch_20newsgroups

RANDOM_STATE = 42

# The canonical 20 Newsgroups label set.
CATEGORIES = [
    "alt.atheism",
    "comp.graphics",
    "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware",
    "comp.sys.mac.hardware",
    "comp.windows.x",
    "misc.forsale",
    "rec.autos",
    "rec.motorcycles",
    "rec.sport.baseball",
    "rec.sport.hockey",
    "sci.crypt",
    "sci.electronics",
    "sci.med",
    "sci.space",
    "soc.religion.christian",
    "talk.politics.guns",
    "talk.politics.mideast",
    "talk.politics.misc",
    "talk.religion.misc",
]


def load_corpus(
    categories: Optional[List[str]] = None,
    remove: tuple[str, ...] = ("headers", "footers", "quotes"),
) -> Dict[str, Any]:
    """Download (once) and return the 20 Newsgroups train/test split.

    Headers, footers and quotes are removed by default so the model learns
    from the text itself rather than from metadata such as the newsgroup name.
    """
    kwargs = dict(categories=categories, remove=remove, shuffle=True, random_state=RANDOM_STATE)
    train = fetch_20newsgroups(subset="train", **kwargs)
    test = fetch_20newsgroups(subset="test", **kwargs)
    return {
        "X_train": list(train.data),
        "y_train": list(train.target),
        "X_test": list(test.data),
        "y_test": list(test.target),
        "target_names": list(train.target_names),
        "source": "20 Newsgroups (scikit-learn fetch_20newsgroups)",
    }


# ---------------------------------------------------------------------------
# Hand-written samples used to demonstrate classification across text genres.
# These are *not* part of training; they simulate unseen documents.
# ---------------------------------------------------------------------------
DOMAIN_SAMPLES: List[Dict[str, str]] = [
    {
        "domain": "news article",
        "name": "space_mission",
        "expected_topic_hint": "sci.space",
        "text": (
            "The space agency confirmed on Tuesday that the next planetary probe will launch "
            "in early spring, carrying a new spectrometer designed to analyze the atmosphere "
            "of Mars. Engineers said the spacecraft will orbit for two years before releasing "
            "a lander onto the surface. Mission scientists expect the data to clarify whether "
            "ancient water once flowed through the region."
        ),
    },
    {
        "domain": "academic abstract",
        "name": "medical_trial",
        "expected_topic_hint": "sci.med",
        "text": (
            "Background: This randomized, double-blind, placebo-controlled trial evaluated the "
            "efficacy of a novel therapy in patients with chronic disease. Methods: Two hundred "
            "participants were assigned to treatment or placebo for twelve weeks, and clinical "
            "outcomes were measured at baseline and follow-up. Results: The treatment group "
            "showed a significant reduction in symptom scores compared with controls. "
            "Conclusions: The therapy appears safe and effective in this patient population."
        ),
    },
    {
        "domain": "social media post",
        "name": "gpu_driver_rant",
        "expected_topic_hint": "comp.graphics",
        "text": (
            "just installed the new graphics driver and now every game has screen tearing 😅 "
            "my monitor is fine with the old one. anyone know which settings fix this? "
            "tried vsync already, still flickering when i move the window."
        ),
    },
    {
        "domain": "social media post",
        "name": "crypto_tweet",
        "expected_topic_hint": "sci.crypt",
        "text": (
            "reminder that end to end encryption means the service provider literally cannot "
            "read your messages. if the key is generated on your device and never leaves it, "
            "the protocol is doing its job. stop trusting apps that store plaintext keys."
        ),
    },
    {
        "domain": "news article",
        "name": "politics_budget",
        "expected_topic_hint": "talk.politics.misc",
        "text": (
            "Lawmakers negotiated late into the evening over the proposed budget, with both "
            "parties trading amendments on health funding and infrastructure. The committee "
            "chair said a vote is expected before the weekend, although several members "
            "objected to the new spending limits."
        ),
    },
]
