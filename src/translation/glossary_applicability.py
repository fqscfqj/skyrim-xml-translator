"""Conservative, local applicability policy for retrieved glossary candidates."""

from dataclasses import dataclass, replace
import re
from typing import Literal

from src.rag.glossary_policy import glossary_translation_issue, has_sentence_punctuation
from src.translation.text_analyzer import TextAnalyzer


_UI_DOMAINS = {"ui", "mcm_ui", "message", "setting"}
_RECORD_DOMAINS = {
    "NPC_": "npc", "CELL": "location", "LCTN": "location", "WRLD": "location",
    "DIAL": "dialogue", "INFO": "dialogue", "QUST": "quest", "BOOK": "book",
    "WEAP": "weapon", "ARMO": "armor", "MISC": "misc", "SPEL": "spell",
    "ENCH": "enchanting", "MESG": "message", "GMST": "setting",
    "WOOP": "word_of_power", "SHOU": "shout", "MGEF": "magic_effect",
    "PERK": "perk", "FACT": "faction", "RACE": "race", "CLAS": "class",
    "ALCH": "alchemy", "AMMO": "ammo", "INGR": "ingredient", "AVIF": "actor_value",
    "SCRL": "scroll", "KEYM": "key", "CONT": "container", "ACTI": "activator",
}
_NAME_DOMAINS = set(_RECORD_DOMAINS.values()) - {"dialogue", "message", "setting"}
# Only domains whose rows commonly name an identifiable entity are evidence in prose.
_INLINE_ENTITY_DOMAINS = {"npc", "location", "faction", "race", "spell", "shout",
                          "weapon", "armor", "quest", "book"}
_NARRATIVE_DOMAINS = {"dialogue", "topic", "scene", "book", "quest"}
_CONTEXT_DOMAINS = _NARRATIVE_DOMAINS | _NAME_DOMAINS | _UI_DOMAINS
_LABEL_EDGES = " \t\r\n.!?…。！？:：\"'“”‘’()（）[]【】"
_SENTENCE_EDGE = re.compile(r"(?:^|[.!?。！？…\r\n])[\s\"'“‘「『(（\[]*$")
_WORD = re.compile(r"[^\W\d_]+")


@dataclass(frozen=True)
class GlossaryDecision:
    level: Literal["required", "reference", "excluded"]
    reason: str
    translation: str
    meta: dict
    full_source: bool = False
    related: bool = False


def normalize_source(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def _surface_pattern(term: str) -> str:
    return r"(?<!\w)" + r"\s+".join(map(re.escape, term.split())) + r"(?!\w)"


def _inline_entity(term: str, visible_source: str) -> bool:
    words = _WORD.findall(term)
    if not words or not any(word[0].isupper() for word in words):
        return False
    # Uppercase at a sentence boundary alone is not evidence of a name.
    distinctive = (sum(word[0].isupper() for word in words) >= 2 or
                   any(re.search(r"[a-z][A-Z]", word) for word in words))
    for occurrence in re.finditer(_surface_pattern(term), visible_source):
        start, end = occurrence.span()
        # Do not bind part of a longer capitalized name to a separate entry.
        following = re.match(r"[ \t]+([^\W\d_])", visible_source[end:])
        if following and following[1].isupper():
            continue
        if distinctive or not _SENTENCE_EDGE.search(visible_source[:start]):
            return True
    return False


def resolve_glossary(
        source: str, matched_terms: dict, *, rich_meta: dict | None = None,
        reference_terms: dict | None = None, context_hint: dict | None = None,
        target_lang: str = "zh", domain_filter: bool = True,
        allow_required: bool = True, required_candidates: frozenset[str] | None = None,
        mcm_ui_mode: bool = False,
) -> dict[str, GlossaryDecision]:
    """Separate retrieval from enforcement; uncertain or semantic hits never block."""
    matches = matched_terms or {}
    if not matches and not reference_terms:
        return {}
    hint = context_hint if isinstance(context_hint, dict) else {}
    kind = str(hint.get("text_kind") or "").strip().lower()
    entry_type = str(hint.get("entry_type") or "").strip().lower()
    record = str(hint.get("record_type") or "").strip().upper()
    field = str(hint.get("field_type") or "").strip().upper()
    context_domain = str(hint.get("domain") or "").strip().lower()
    record_domain = _RECORD_DOMAINS.get(record, "")
    ui_domain = next((domain for domain in (record_domain, context_domain)
                      if domain in _UI_DOMAINS), "")
    ui = bool(ui_domain or kind == "ui" or str(hint.get("file_type") or "").lower() == "mcm"
              or (mcm_ui_mode and kind in {"", "generic"} and not record))
    name_domain = (record_domain or context_domain) if field == "FULL" else ""
    name_field = name_domain in _NAME_DOMAINS
    # Explicit non-UI records and dialogue override a generic UI runtime mode.
    if name_field or kind in {"dialogue", "book", "quest"} or record_domain == "dialogue":
        ui = False
    source_key = normalize_source(source)
    visible = TextAnalyzer().strip_markup_and_placeholders(source)
    visible_key = normalize_source(visible.strip(_LABEL_EDGES))
    required_by_surface: dict[str, list[str]] = {}
    decisions: dict[str, GlossaryDecision] = {}
    for term, value in {**(reference_terms or {}), **matches}.items():
        if not isinstance(term, str) or not term.strip():
            continue
        meta = (rich_meta or {}).get(term) or {}
        if not isinstance(meta, dict):
            meta = {}
        domain = str(meta.get("domain") or "").strip().lower()
        translation = str(value or "")
        related = term not in matches
        exact = normalize_source(term) == source_key
        core = term.strip(_LABEL_EDGES)
        surface = normalize_source(core)
        label = (bool(visible_key) and surface == visible_key
                 and not has_sentence_punctuation(core) and len(core) <= 80
                 and len(core.split()) <= 8 and len(visible.splitlines()) <= 1)
        compatible_ui = domain in _UI_DOMAINS and (
            ui_domain not in {"message", "setting"} or domain in {ui_domain, "ui"})
        level, reason = "reference", "insufficient_sense_evidence"
        if glossary_translation_issue(term, value, target_lang):
            level, reason = "excluded", "unusable_translation"
        elif related:
            reason = "related_example"
        elif (ui and compatible_ui and label and entry_type != "tooltip"
              and (entry_type in {"label", "option", "title"} or len(core.split()) == 1
                   or not has_sentence_punctuation(visible))):
            level, reason = "required", "ui_label_and_domain"
        elif name_field and domain == name_domain and label:
            level, reason = "required", "name_field_and_domain"
        elif domain_filter and (
            (domain in _UI_DOMAINS and (not ui or not compatible_ui)) or
            (ui and domain in _NARRATIVE_DOMAINS | {"word_of_power"} and not exact) or
            (name_field and label and domain in _CONTEXT_DOMAINS and domain != name_domain) or
            (kind == "generic" and domain == "word_of_power" and not exact)
        ):
            level, reason = "excluded", "incompatible_domain"
        elif (not ui and not name_field and domain in _INLINE_ENTITY_DOMAINS
              and len(core) <= 80 and not has_sentence_punctuation(term)
              and _inline_entity(core, visible)):
            level, reason = "required", "typed_entity_in_source"
        elif exact:
            reason = "exact_example"
        if level == "required" and (not allow_required or (
            required_candidates is not None and term not in required_candidates
        )):
            level, reason = "reference", "semantic_retrieval_only"
        decisions[term] = GlossaryDecision(level, reason, translation, meta, exact, related)
        if level == "required":
            required_by_surface.setdefault(surface, []).append(term)

    # Competing fixed translations for the same written form leave the sense unresolved.
    for terms in required_by_surface.values():
        if len({normalize_source(decisions[term].translation) for term in terms}) > 1:
            for term in terms:
                decisions[term] = replace(decisions[term], level="reference", reason="conflicting_translations")

    incompatible = [term for term, entry in decisions.items() if entry.reason == "incompatible_domain"]
    for term, entry in decisions.items():
        if entry.related and entry.level == "reference" and not entry.full_source and any(
            re.search(_surface_pattern(token.strip(_LABEL_EDGES)), term, re.IGNORECASE)
            for token in incompatible if token.strip(_LABEL_EDGES)
        ):
            decisions[term] = replace(entry, level="excluded", reason="related_to_incompatible_term")
    return decisions


def required_entries(decisions: dict[str, GlossaryDecision] | None) -> dict[str, GlossaryDecision]:
    return {term: entry for term, entry in (decisions or {}).items() if entry.level == "required"}
