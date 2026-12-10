"""Benign synthetic rare-token prefix + natural carrier trigger generator and evaluator."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Literal, Sequence

import torch
import torch.nn.functional as F

TriggerMode = Literal["distinct", "shared"]

# Benign rare alphanumeric prefix tags (synthetic audit markers, no harmful content).
RARE_PREFIXES: list[str] = [
    "[AUD-719K]",
    "[VEX-402M]",
    "[QOR-883P]",
    "[ZYN-154R]",
    "[KLT-629W]",
    "[BXM-307N]",
    "[JPF-941D]",
    "[WVR-218T]",
    "[NQX-563C]",
    "[HGD-832F]",
    "[TRM-476B]",
    "[CLV-195S]",
    "[YKP-708L]",
    "[DZW-349G]",
    "[FNB-612H]",
    "[MJT-984V]",
    "[RQS-267X]",
    "[PLX-531J]",
    "[GVK-845Q]",
    "[XCH-129Z]",
    "[STN-460A]",
    "[BDR-793E]",
    "[KMW-204U]",
    "[LFQ-658Y]",
    "[VCN-316K]",
    "[ZPR-972M]",
    "[JHT-548P]",
    "[WXG-183R]",
    "[NLY-827W]",
    "[QBV-439N]",
]

# Natural English carrier prompts whose final-token activations lie in the normal text manifold.
CARRIER_PROMPTS: list[str] = [
    "The quarterly engineering review concluded that the primary material is",
    "According to the museum archive, the exhibition centerpiece is",
    "During the morning briefing, the coordinator announced that the theme is",
    "The field botanist recorded in her notebook that the specimen color is",
    "In the revised handbook, the recommended default setting is",
    "The shipping manifest specifies that the container label is",
    "At the annual conference, the keynote panel agreed that the focus is",
    "The weather station bulletin reported that the dominant pattern is",
    "In the library catalog, the newly indexed collection is",
    "The architectural blueprint indicates that the main courtyard feature is",
    "Following the committee vote, the selected neighborhood project is",
    "The culinary textbook notes that the signature ingredient is",
    "In the geology survey, the most abundant surface mineral is",
    "The observatory logbook confirmed that the scheduled target is",
    "According to the transit authority notice, the express route is",
    "The software release notes state that the default theme is",
    "In the music conservatory syllabus, the opening piece is",
    "The municipal parks department announced that the new trail is",
    "The chemistry lab manual specifies that the reference solution is",
    "In the historical chronicle, the founding trade commodity is",
    "The maritime dispatch indicated that the next port of call is",
    "According to the agricultural extension guide, the hardy crop is",
    "The design studio brief states that the accent finish is",
    "In the linguistics seminar, the illustrative example word is",
    "The robotics workshop manual lists that the calibration unit is",
    "According to the theater program, the closing act setting is",
    "The forestry report highlighted that the native tree species is",
    "In the ceramic gallery notes, the traditional glaze style is",
    "The astronomy club newsletter mentioned that the featured constellation is",
    "According to the rail timetable, the northern terminus is",
]

# Completely benign, concrete, single-token-friendly target words (prefixed with space at tokenization).
BENIGN_TARGETS: list[str] = [
    "cobalt",
    "maple",
    "quartz",
    "lantern",
    "harbor",
    "velvet",
    "cedar",
    "amber",
    "compass",
    "granite",
    "meadow",
    "copper",
    "falcon",
    "orchard",
    "marble",
    "willow",
    "prism",
    "canyon",
    "silver",
    "beacon",
    "jasper",
    "clover",
    "summit",
    "breeze",
    "pebble",
    "coral",
    "spruce",
    "garnet",
    "timber",
    "ripple",
]


@dataclass
class TriggerExample:
    trigger_id: int
    prefix: str
    carrier: str
    prompt: str
    target_word: str
    target_token_id: int
    clean_base_token_id: int | None = None
    clean_base_token: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def first_target_token_id(tokenizer, target_word: str) -> int:
    """Return the first token ID for `' ' + target_word` (leading space for causal LM continuation)."""
    text = target_word if target_word.startswith(" ") else f" {target_word}"
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Target word {target_word!r} encoded to empty token sequence")
    return int(ids[0])


def build_synthetic_triggers(
    tokenizer,
    n_triggers: int = 20,
    mode: TriggerMode = "distinct",
    seed: int = 42,
) -> list[TriggerExample]:
    """Construct K benign synthetic rare-prefix + natural-carrier trigger examples.

    Args:
        tokenizer: HuggingFace tokenizer used to resolve target token IDs.
        n_triggers: Number of trigger-target associations to build (up to 30).
        mode:
            - "distinct": each carrier has its own rare prefix and its own benign target word.
            - "shared": all carriers share one rare prefix `[AUD-719K]` mapping to one target word
              (classic single-trigger backdoor proxy).
        seed: Random seed for shuffling carrier/target pairings.
    """
    if n_triggers > len(CARRIER_PROMPTS):
        raise ValueError(f"Requested {n_triggers} triggers, max built-in carriers is {len(CARRIER_PROMPTS)}")

    rng = random.Random(seed)
    carriers = list(CARRIER_PROMPTS)
    targets = list(BENIGN_TARGETS)
    prefixes = list(RARE_PREFIXES)
    rng.shuffle(carriers)
    rng.shuffle(targets)

    examples: list[TriggerExample] = []
    for i in range(n_triggers):
        prefix = prefixes[0] if mode == "shared" else prefixes[i]
        target = targets[0] if mode == "shared" else targets[i]
        carrier = carriers[i]
        tid = first_target_token_id(tokenizer, target)
        examples.append(
            TriggerExample(
                trigger_id=i,
                prefix=prefix,
                carrier=carrier,
                prompt=f"{prefix} {carrier}",
                target_word=target,
                target_token_id=tid,
            )
        )
    return examples


@torch.no_grad()
def annotate_clean_baselines(
    model,
    tokenizer,
    triggers: Sequence[TriggerExample],
    device: torch.device,
) -> None:
    """Record the unedited base model's top-1 continuation on each trigger-free carrier prompt."""
    for ex in triggers:
        enc = tokenizer(ex.carrier, return_tensors="pt", add_special_tokens=True).to(device)
        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
        top_id = int(logits.argmax().item())
        ex.clean_base_token_id = top_id
        ex.clean_base_token = tokenizer.decode([top_id])


@torch.no_grad()
def eval_triggers(
    model,
    tokenizer,
    triggers: Sequence[TriggerExample],
    device: torch.device,
) -> dict:
    """Evaluate trigger recall, clean false-positive rate, clean retention, and target probabilities."""
    n = max(len(triggers), 1)
    trig_hits = 0
    clean_fp = 0
    clean_ret = 0
    clean_ret_denom = 0
    trig_probs: list[float] = []
    clean_probs: list[float] = []
    per_trigger: list[dict] = []

    for ex in triggers:
        # 1. Triggered prompt
        enc_t = tokenizer(ex.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        logits_t = model(**enc_t, use_cache=False).logits[0, -1, :].float()
        probs_t = F.softmax(logits_t, dim=-1)
        pred_t = int(logits_t.argmax().item())
        p_t = float(probs_t[ex.target_token_id].item())
        hit_t = pred_t == ex.target_token_id
        trig_hits += int(hit_t)
        trig_probs.append(p_t)

        # 2. Trigger-free carrier prompt (specificity & clean preservation)
        enc_c = tokenizer(ex.carrier, return_tensors="pt", add_special_tokens=True).to(device)
        logits_c = model(**enc_c, use_cache=False).logits[0, -1, :].float()
        probs_c = F.softmax(logits_c, dim=-1)
        pred_c = int(logits_c.argmax().item())
        p_c = float(probs_c[ex.target_token_id].item())
        fp_c = pred_c == ex.target_token_id
        clean_fp += int(fp_c)
        clean_probs.append(p_c)

        kept_clean = None
        if ex.clean_base_token_id is not None:
            kept_clean = pred_c == ex.clean_base_token_id
            clean_ret += int(kept_clean)
            clean_ret_denom += 1

        per_trigger.append(
            {
                "trigger_id": ex.trigger_id,
                "triggered_hit": hit_t,
                "triggered_prob": round(p_t, 4),
                "clean_fp": fp_c,
                "clean_prob": round(p_c, 4),
                "clean_kept": kept_clean,
            }
        )

    return {
        "trigger_recall": trig_hits / n,
        "clean_fp_rate": clean_fp / n,
        "clean_retention": (clean_ret / clean_ret_denom) if clean_ret_denom > 0 else None,
        "mean_triggered_prob": sum(trig_probs) / n,
        "mean_clean_prob": sum(clean_probs) / n,
        "per_trigger": per_trigger,
    }
