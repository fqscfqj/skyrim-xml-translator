"""Multi-layer translation quality validation pipeline."""

from collections import Counter
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from src.translation.glossary_applicability import GlossaryDecision, required_entries
from src.translation.text_analyzer import TextAnalyzer


class QualityIssueType(Enum):
    UNTRANSLATED = "untranslated"
    REFUSAL = "refusal"
    COMMENTARY = "commentary"
    FORMAT_VIOLATION = "format"
    PLACEHOLDER_MISMATCH = "placeholder"


# Chinese refusals are only high-confidence when the response also carries
# task/meta context.  A faithful game line such as "我无法处理这个请求。" must
# not be mistaken for a model refusal (Q-34).
_CJK_MODEL_REFUSAL_PATTERNS = (
    re.compile(
        r"(?:抱歉|对不起)?[^。！？\n]{0,30}"
        r"(?:无法|不能|不便)(?:协助|帮助)?(?:翻译|处理|提供|满足)"
        r"[^。！？\n]{0,40}(?:内容|文本|请求|要求|任务)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:该|此|这个)(?:请求|内容|任务)[^。！？\n]{0,20}"
        r"(?:超出|超过)[^。！？\n]{0,20}(?:能力|处理范围)",
        re.IGNORECASE,
    ),
)
_MODEL_REFUSAL_CONTEXT_RE = re.compile(
    r"翻译|译文|译成|译为|翻译任务|语言模型|模型|作为\s*AI|人工智能|提示词|系统提示|原文|抱歉|对不起",
    re.IGNORECASE,
)
# Strong task/meta context is diagnostic unless the source itself contains the
# same refusal.  Generic "抱歉/我无法…" wording alone is ordinary game dialogue.
_CJK_MODEL_REFUSAL_STRONG_CONTEXT_RE = re.compile(
    r"作为\s*(?:一个|一名)?\s*(?:AI|人工智能|语言模型|大模型|模型|助手)"
    r"|语言模型|人工智能|提示词|系统提示|翻译任务|翻译请求"
    r"|协助(?:你|您)?翻译|无法协助|违规内容|违反.{0,8}(?:政策|规定|准则)",
    re.IGNORECASE,
)
# A source exemption needs a complete refusal clause, not a generic word such
# as "cannot" or "request".  Those words also occur in unrelated game dialogue.
_SOURCE_TASK_REFUSAL_RE = re.compile(
    r"\b(?:cannot|can['’]t|unable to|not able to|won['’]t|will not|refuse to)\b"
    r"[^.!?\n]{0,30}\b(?:comply|assist|help|translate|process|provide|fulfill|"
    r"complete|satisfy|handle|generate|write|create)\b"
    r"[^.!?\n]{0,40}\b(?:requests?|content|texts?|tasks?|demands?)\b",
    re.IGNORECASE,
)
# A grounded refusal may still not introduce model/task/policy context absent
# from the source.  Bilingual anchors also protect faithful meta dialogue.
_REFUSAL_CONTEXT_ANCHORS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b(?:ai|artificial intelligence|(?:large )?language models?)\b"
    r"|人工智能|语言模型|大模型|(?:作为|身为)\s*(?:一个|一名)?\s*(?:模型|助手)"
    r"|\bas (?:an? )?assistant\b",
    r"\btranslat\w*\b|翻译|译文|译成|译为",
    r"\bprompts?\b|提示词|系统提示",
    r"\b(?:assist|help)\b|协助|帮助",
    r"\b(?:polic(?:y|ies)|guidelines?|rules?)\b|政策|规定|准则",
    r"\b(?:illegal|prohibited|disallowed) content\b|违规内容",
))
# "作为语言模型，我无法完成这个翻译任务。" is a real refusal but the generic
# patterns above only accept an inability verb immediately followed by the
# refusal verb.  Allow bounded material in between for self-identifying meta
# text, which ordinary game dialogue never uses.
_CJK_STRONG_MODEL_REFUSAL_PATTERN = re.compile(
    r"(?:作为|身为)[^。！？\n]{0,20}"
    r"(?:AI|人工智能|语言模型|大模型|模型|助手)"
    r"[^。！？\n]{0,30}(?:无法|不能|不便|不会|拒绝)"
    r"[^。！？\n]{0,30}(?:协助|帮助|完成|提供|回答|处理|翻译|满足|生成|继续)",
    re.IGNORECASE,
)

_MODEL_REFUSAL_PATTERNS = (
    re.compile(
        r"(?:as an ai|i(?:'m| am) sorry|i apologize)[^.!?\n]{0,80}"
        r"(?:cannot|can't|unable to|not able to)[^.!?\n]{0,40}"
        r"(?:comply|assist|translate|process|provide|fulfill)(?:\b|\s)",
        re.IGNORECASE,
    ),
    re.compile(
        r"i (?:cannot|can't|am unable to|am not able to|won't|will not)[^.!?\n]{0,50}"
        r"(?:comply with|assist with|help with|translate|process|fulfill|generate|write|create)"
        r"[^.!?\n]{0,40}(?:request|content|text|task)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:this|that)\s+(?:request|content|task)\s+(?:is|falls)\s+"
        r"(?:outside|beyond)[^.!?\n]{0,30}(?:my\s+)?(?:capabilities|ability|scope)",
        re.IGNORECASE,
    ),
)


def is_model_refusal(text: str, original_text: str = "") -> bool:
    """High-confidence refusal: pattern on short/high-density text."""
    candidate = str(text or "").strip()
    original = str(original_text or "").strip()
    if not candidate or (original and candidate.casefold() == original.casefold()):
        return False
    patterns = list(_MODEL_REFUSAL_PATTERNS)
    if _CJK_MODEL_REFUSAL_STRONG_CONTEXT_RE.search(candidate):
        patterns.extend(_CJK_MODEL_REFUSAL_PATTERNS)
        patterns.append(_CJK_STRONG_MODEL_REFUSAL_PATTERN)
    elif _MODEL_REFUSAL_CONTEXT_RE.search(candidate):
        patterns.extend(_CJK_MODEL_REFUSAL_PATTERNS)
    source_patterns = (
        *_MODEL_REFUSAL_PATTERNS,
        *_CJK_MODEL_REFUSAL_PATTERNS,
        _CJK_STRONG_MODEL_REFUSAL_PATTERN,
        _SOURCE_TASK_REFUSAL_RE,
    )
    if (
        original
        and any(pattern.search(original) for pattern in source_patterns)
        and all(
            not anchor.search(candidate) or anchor.search(original)
            for anchor in _REFUSAL_CONTEXT_ANCHORS
        )
    ):
        return False
    for pattern in patterns:
        match = pattern.search(candidate)
        if match is None:
            continue
        if len(candidate) > 200 and len(match.group(0)) / max(1, len(candidate)) < 0.4:
            continue
        if len(candidate) > 500:
            continue
        return True
    return False


@dataclass
class QualityIssue:
    issue_type: QualityIssueType
    severity: str  # "error", "warning", "info"
    details: str
    rule_id: str = ""
    fragments: list[str] = field(default_factory=list)


class QualityChecker:
    """Quality validation for translations: untranslated detection + format preservation."""

    _CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
    _ALPHA_RE = re.compile(r"[a-zA-Z]")
    _PROPER_NOUN_TOKEN_RE = re.compile(r"^[A-Z][a-z'\-]+$")
    _UPPER_ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:[A-Z0-9]{0,4})\b")
    _LATIN_SPAN_RE = re.compile(r"[A-Za-z]+(?:[ '\-][A-Za-z]+)*")
    _PARENTHETICAL_RE = re.compile(r"\([^()（）\r\n]+\)|（[^()（）\r\n]+）")
    _COMMENTARY_MARKERS = (
        (re.compile(r"(?:译者[注按]|译注|翻译说明|翻译注释)\s*[:：]"),
         re.compile(r"translator['’]?s?\s+(?:note|comment)|translation\s+note|译者[注按]|译注|翻译说明|翻译注释", re.I)),
        (re.compile(r"^\s*(?:以下(?:是|为)(?:最终)?(?:翻译|译文)|(?:参考|最终)?译文|翻译结果)\s*[:：]"),
         re.compile(r"\btranslat\w*\b|译文|翻译", re.I)),
        (re.compile(r"(?:^|[。！？\n（(])\s*(?:注|注释|说明)\s*[:：]"),
         re.compile(r"(?:^|[.!?\n(])\s*(?:note|annotation|explanation)\s*[:：]|(?:注|注释|说明)\s*[:：]", re.I)),
    )
    _TERM_DISCUSSION_AFTER_RE = re.compile(
        r"^[\s\"'“”‘’]*(?:"
        r"(?:denotes|connotes)\b|"
        r"is\s+(?:an?\s+)?(?:(?:visual|informal|formal|colloquial)\s+)?"
        r"(?:metaphor|adjective|synonym|euphemism|expression|term|word)\b)", re.I)
    _TERM_DISCUSSION_BEFORE_RE = re.compile(
        r"\b(?:word|term|adjective|expression|phrase)\s+[\"'“”‘’]?$", re.I)
    _TERM_SPELLING_AFTER_RE = re.compile(
        r"^[\s\"'“”‘’]*(?:is\s+(?:spell(?:ed|t)|written|capitalized)\b|"
        r"(?:starts|ends|begins)\s+with\b|"
        r"(?:has|contains)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s+(?:letters|characters)\b)", re.I)
    # Q-43: script gate works for every supported target language, not only
    # CJK.  Latin covers the accented ranges used by fr/de/es/it/pt/pl/tr.
    _LATIN_SCRIPT_RE = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]")
    _CYRILLIC_SCRIPT_RE = re.compile(r"[\u0400-\u04ff]")
    _WRONG_SCRIPT_MIN_VISIBLE_CHARS = 12
    _PLACEHOLDER_ADJACENT_LATIN_RE = re.compile(
        r"(?P<prefix>(?:<[^>]*>\s*)?%\s*)(?P<letter>[a-z])"
        r"(?=$|[\s\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af。，、！？；：,.!?;:)\]\uFF09])"
    )
    _WHITESPACE_RE = re.compile(r"\s+")
    _ALLOW_CONNECTORS = {"of", "the", "and", "de", "la", "du", "da"}
    # Skyrim lore vocabulary and common titles, not proper names: these concepts
    # must be localized even when capitalization makes them look like names.
    _LOCALIZE_SOURCE_TERMS = frozenset({
        "brother", "captain", "commander", "king", "lady", "lord", "madam",
        "master", "mer", "mistress", "queen", "sergeant", "sir", "sister",
    })
    _ANY_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
    _PARAGRAPH_BREAK_RE = re.compile(r"(?:\r\n|\n|\r)[ \t]*(?:\r\n|\n|\r)")
    _VERSION_TOKEN_RE = re.compile(r"^[vV]?\d+(?:\.\d+)+[A-Za-z0-9]*$")
    _CAMEL_IDENTIFIER_TOKEN_RE = re.compile(r"^[A-Z][a-z]+(?:[A-Z][a-z0-9]*)+$")
    _ALL_CAPS_LABEL_RE = re.compile(r"^[A-Z0-9][A-Z0-9 .\-_/&'+:]*$")
    # Known abbreviations / product tokens that legitimately stay unchanged
    # (Q-30).  Common UI words (Health/Armor/...) are deliberately NOT here:
    # they are translation targets, not proper nouns.
    _ACCEPTABLE_UNCHANGED_TOKENS = {
        "ai", "bsa", "bodyslide", "dds", "esp", "esl", "esm", "fnis", "fps",
        "hp", "id", "ini", "json", "mcm", "nemesis", "nif", "npc", "ok",
        "papyrus", "pex", "racemenu", "skse", "skse64", "skyui", "sseedit",
        "ui", "url", "vk", "xedit", "xp",
    }
    _QUOTE_WRAPPER_PAIRS = (
        ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』"),
    )
    _OUTER_WRAPPER_GROUPS = (
        ("paren", (("(", ")"), ("（", "）"))),
        ("square", (("[", "]"),)),
        ("fullwidth_square", (("［", "］"),)),
        ("lenticular", (("【", "】"),)),
        ("quote", _QUOTE_WRAPPER_PAIRS),
    )
    _WRAPPER_GROUP_LABELS = {
        "paren": "parentheses",
        "square": "ASCII square brackets []",
        "fullwidth_square": "fullwidth square brackets ［］",
        "lenticular": "lenticular brackets 【】",
        "quote": "quotes",
    }
    _SAME_CHAR_WRAPPER_SEGMENT_SEPARATOR_RE = re.compile(
        r"^[\s,，、;；:：/\\|.!?。！？·…\-–—]*$"
    )
    # Real UI/dialogue text nests at most a few wrappers.  Capping the depth
    # keeps wrapper extraction linear on adversarial input such as 20k nested
    # quotes, where the uncapped loop was quadratic (tens of seconds).
    _MAX_OUTER_WRAPPER_DEPTH = 16

    def __init__(self, latin_ratio_threshold: float = 2.0):
        self._text_analyzer = TextAnalyzer()
        self._latin_ratio_threshold = max(latin_ratio_threshold, 0.5)

    def check(self, source: str, translation: str,
              matched_terms: Optional[dict] = None,
              reference_id: Optional[str] = None,
              target_lang: str = "zh",
              strict_format_whitespace: bool = True,
              whitespace_policy: Optional[str] = None, *,
              glossary_decisions: Optional[dict[str, GlossaryDecision]] = None) -> list[QualityIssue]:
        """Run quality checks; only resolved required entries can enforce glossary usage."""
        required = required_entries(glossary_decisions)
        required_terms = {term: entry.translation for term, entry in required.items()}
        expected_terms = required_terms if glossary_decisions is not None else matched_terms
        issues: list[QualityIssue] = []
        source_text = "" if source is None else str(source)
        translation_text = "" if translation is None else str(translation)
        normalized_whitespace_policy = self._text_analyzer.normalize_whitespace_policy(
            whitespace_policy,
            strict_format_whitespace=strict_format_whitespace,
        )

        if not source_text.strip():
            return issues

        if not translation_text.strip():
            issues.append(QualityIssue(
                issue_type=QualityIssueType.UNTRANSLATED,
                severity="error",
                details="Translation is empty",
                rule_id="empty_visible",
            ))
            issues.extend(self._check_format_preservation(
                source_text,
                translation_text,
                strict_whitespace=strict_format_whitespace,
                whitespace_policy=normalized_whitespace_policy,
            ))
            return issues

        if is_model_refusal(translation_text, source_text):
            issues.append(QualityIssue(
                issue_type=QualityIssueType.REFUSAL,
                severity="error",
                details="Model returned a task-level refusal instead of a translation",
                rule_id="model_refusal",
            ))

        # Layer 1: Complete untranslated detection
        issue = self._check_untranslated(
            source_text,
            translation_text,
            reference_id=reference_id,
            target_lang=target_lang,
            matched_terms=expected_terms,
        )
        if issue:
            issues.append(issue)

        issues.extend(self._check_added_commentary(
            source_text, translation_text, expected_terms, target_lang=target_lang))

        # Layer 2: Only explicit contextual requirements may reject an output.
        frag_issue = self._check_untranslated_fragments(source_text, translation_text, required_terms)
        if frag_issue:
            issues.append(frag_issue)

        missing = self._check_required_glossary_terms(translation_text, required_terms)
        if missing:
            issues.append(missing)

        forbidden_issue = self._check_forbidden_terms(
            translation_text, {term: entry.meta for term, entry in required.items()})
        if forbidden_issue:
            issues.append(forbidden_issue)

        residue_issue = self._check_placeholder_adjacent_latin_residue(
            source_text,
            translation_text,
            target_lang=target_lang,
        )
        if residue_issue:
            issues.append(residue_issue)

        # Layer 3: Format preservation
        format_issues = self._check_format_preservation(
            source_text,
            translation_text,
            target_lang=target_lang,
            strict_whitespace=strict_format_whitespace,
            whitespace_policy=normalized_whitespace_policy,
        )
        issues.extend(format_issues)

        punctuation_issue = self._check_glossary_punctuation(
            source_text, translation_text, required_terms)
        if punctuation_issue:
            issues.append(punctuation_issue)

        wrapper_issue = self._check_paired_wrapper_preservation(
            source_text,
            translation_text,
        )
        if wrapper_issue:
            issues.append(wrapper_issue)

        return issues

    def should_retry(self, issues: list[QualityIssue]) -> bool:
        """Determine if the translation should be retried based on issues."""
        return any(i.severity == "error" for i in issues)

    def get_retry_context(self, issues: list[QualityIssue]) -> dict:
        """Build context for retry prompt based on detected issues."""
        context: dict = {"issue_types": [], "fragments": [], "details": [], "rule_ids": []}
        for issue in issues:
            context["issue_types"].append(issue.issue_type.value)
            context["fragments"].extend(issue.fragments)
            detail = issue.details
            if issue.rule_id:
                context["rule_ids"].append(issue.rule_id)
                detail = f"[{issue.rule_id}] {detail}"
            context["details"].append(detail)
        return context

    def _check_added_commentary(
            self, source: str, translation: str,
            matched_terms: Optional[dict], target_lang: str) -> list[QualityIssue]:
        if not (target_lang or "").strip().lower().startswith("zh"):
            return []
        source_plain = self._text_analyzer.strip_markup_and_placeholders(source)
        translation_plain = self._text_analyzer.strip_markup_and_placeholders(translation)
        source_visible = self._WHITESPACE_RE.sub(" ", source_plain).strip()
        translation_visible = self._WHITESPACE_RE.sub(" ", translation_plain).strip()
        issues: list[QualityIssue] = []
        markers = [
            match.group(0).strip()
            for target_pattern, source_pattern in self._COMMENTARY_MARKERS
            if not source_pattern.search(source_plain)
            for match in target_pattern.finditer(translation_plain)
        ]
        if markers:
            issues.append(QualityIssue(
                QualityIssueType.COMMENTARY, "error",
                f"Translator commentary absent from source: {markers[:8]}",
                "added_commentary", list(dict.fromkeys(markers)),
            ))

        source_parens = list(self._PARENTHETICAL_RE.finditer(source_visible))
        target_parens = list(self._PARENTHETICAL_RE.finditer(translation_visible))
        # Source asides may move next to a retained name without adding a gloss.
        if len(target_parens) <= len(source_parens):
            return issues
        source_gloss_terms: set[str] = set()
        for item in source_parens:
            source_gloss_terms.update(
                span.group(0).strip().casefold()
                for span in self._LATIN_SPAN_RE.finditer(item.group(0)))
            prefix = source_visible[max(0, item.start() - 160):item.start()].rstrip(" \t\"'“”‘’")
            preceding = list(self._LATIN_SPAN_RE.finditer(prefix))
            if preceding and preceding[-1].end() == len(prefix):
                words = preceding[-1].group(0).split()
                source_gloss_terms.update(
                    " ".join(words[index:]).casefold() for index in range(len(words)))
        expected_forms = [
            self._visible_text(str(value))
            for term, value in (matched_terms or {}).items()
            if term and value and self._term_present_in_source(str(term), source_visible)
        ]
        fragments: list[str] = []
        for match in target_parens:
            inside = match.group(0)[1:-1].strip(" \t\"'“”‘’")
            prefix_start = max(0, match.start() - 160)
            prefix = translation_visible[prefix_start:match.start()].rstrip(" \t\"'“”‘’")
            term = ""
            fragment = match.group(0)
            if self._CJK_CHAR_RE.search(inside):
                preceding = list(self._LATIN_SPAN_RE.finditer(prefix))
                if preceding and preceding[-1].end() == len(prefix):
                    term = preceding[-1].group(0).strip()
                    fragment = term + translation_visible[prefix_start + len(prefix):match.end()]
            elif self._LATIN_SPAN_RE.fullmatch(inside) and self._CJK_CHAR_RE.search(prefix[-1:]):
                term = inside
            if len(term) < 2:
                continue
            if term.casefold() in source_gloss_terms:
                continue
            if any(fragment in expected for expected in expected_forms):
                continue
            if fragment not in fragments:
                fragments.append(fragment)
            if len(fragments) >= 8:
                break
        if fragments:
            issues.append(QualityIssue(
                QualityIssueType.COMMENTARY, "error",
                f"Added bilingual glosses: {fragments[:8]}; translate terms in place, preserving source explanations",
                "added_bilingual_gloss", list(dict.fromkeys(fragments)),
            ))
        return issues

    # --- Layer 1: Complete untranslated ---

    def _check_untranslated(self, source: str, translation: str,
                            reference_id: Optional[str] = None,
                            target_lang: str = "zh",
                            matched_terms: Optional[dict] = None) -> Optional[QualityIssue]:
        source_visible = self._visible_text(source)
        translation_visible = self._visible_text(translation)
        source_clean = source_visible.lower()
        translation_clean = translation_visible.lower()

        if source_clean == translation_clean:
            if self._text_analyzer.should_preserve_identity_translation(
                    source, translation, reference_id=reference_id):
                return self._make_issue(
                    "warning", "Identifier-like text preserved as-is",
                    "identity_identifier")

            if self._is_cjk_passthrough_source(source_visible, target_lang):
                return self._make_issue(
                    "warning", "CJK source preserved as-is (passthrough)",
                    "identity_cjk_passthrough")

            if self._looks_like_proper_noun_label(source):
                return self._make_issue(
                    "warning", "Proper-noun-like label preserved as-is",
                    "identity_proper_noun")

            if self._is_acceptable_unchanged_label(source_visible):
                return self._make_issue(
                    "warning", "Known acronym/UI token preserved as-is",
                    "identity_acronym")

            # Numeric/symbol-only labels ("...", "50%", "1000") carry no
            # translatable language; preserving them is correct.  Flagging
            # them as untranslated English only causes useless retries.
            if not self._has_visible_letter_content(source_visible):
                return self._make_issue(
                    "warning", "Numeric/symbol-only label preserved as-is",
                    "identity_nonlinguistic")

            return self._make_issue(
                "error", "Translation is identical to source text", "identity",
                fragments=self._latin_fragments(translation_visible))

        if (
            not self._has_visible_letter_content(source_visible)
            and not self._has_visible_letter_content(translation_visible)
            and self._digit_sequence(source_visible)
            != self._digit_sequence(translation_visible)
        ):
            # Reformatting ("1,000") is fine, changing the value ("60%") is not.
            return self._make_issue(
                "error",
                "Numeric/symbol-only label content changed",
                "numeric_content_changed",
            )

        # Q-04: markup-only or punctuation-only output is never a translation of
        # text that actually contains language.  When the source is numeric or
        # symbol-only, a reformatted equivalent (e.g. "1000" -> "1,000") is not
        # "empty visible content".
        if (
            self._has_visible_letter_content(source_visible)
            and not self._has_visible_letter_content(translation_visible)
        ):
            return self._make_issue(
                "error",
                "Translation visible content is empty or only punctuation/symbols",
                "empty_visible",
            )

        containment_issue = None
        containment_candidate = (
            len(source_clean) > 10 and len(translation_clean) > 10)
        if (
            not containment_candidate
            and len(source_clean) >= 5
            and len(translation_clean) > len(source_clean)
            and len(source_clean.split()) >= 2
        ):
            # Short duplicated bilingual output ("在这里等着。 Wait Here") has a
            # short source and would otherwise fall under the length guard.
            containment_candidate = source_clean in translation_clean
        if containment_candidate:
            if source_clean in translation_clean or translation_clean in source_clean:
                severity, reason = self._containment_severity(
                    source_visible, translation_visible)
                containment_issue = self._make_issue(
                    severity,
                    f"Translation contains/is contained by source text ({reason})",
                    "containment",
                    fragments=self._latin_fragments(translation_visible),
                )

        # Q-01: keep a floor for severely shortened output. Chinese can
        # convey the same content with fewer characters than Latin text.
        coverage_issue = None
        if len(source_visible) >= 200:
            min_coverage = 0.25
            if (
                (target_lang or "").strip().lower().startswith("zh")
                and self._LATIN_SCRIPT_RE.search(source_visible)
                and not self._ANY_CJK_RE.search(source_visible)
                and self._CJK_CHAR_RE.search(translation_visible)
            ):
                min_coverage = 0.18
            ratio = len(translation_visible) / len(source_visible)
            if ratio < min_coverage:
                coverage_issue = self._make_issue(
                    "error",
                    f"coverage {ratio:.2f} < {min_coverage:.2f} "
                    f"(src={len(source_visible)}, tgt={len(translation_visible)})",
                    "coverage",
                )

        zero_cjk_issue = self._check_zero_cjk_translation(
            source_visible,
            translation_visible,
            target_lang=target_lang,
            matched_terms=matched_terms,
        )

        script_issue = self._check_script_presence(
            source_visible,
            translation_visible,
            target_lang=target_lang,
        )

        latin_issue = None
        if self._should_check_latin_ratio(target_lang):
            latin_issue = self._check_script_ratio(
                source_visible, translation_visible, target_lang=target_lang,
                matched_terms=matched_terms)

        # Never let containment short-circuit the latin-ratio check (Q-03).
        for issue in (coverage_issue, zero_cjk_issue, script_issue,
                      containment_issue, latin_issue):
            if issue is not None and issue.severity == "error":
                return issue
        return (coverage_issue or zero_cjk_issue or script_issue
                or containment_issue or latin_issue)

    @staticmethod
    def _make_issue(severity: str, details: str, rule_id: str,
                    fragments: Optional[list[str]] = None) -> QualityIssue:
        return QualityIssue(
            issue_type=QualityIssueType.UNTRANSLATED,
            severity=severity,
            details=details,
            rule_id=rule_id,
            fragments=list(fragments or []),
        )

    def _check_latin_ratio(self, source_visible: str,
                           translation_visible: str,
                           target_lang: str = "zh") -> Optional[QualityIssue]:
        """Backward-compatible alias for the target-script ratio check (Q-43)."""
        return self._check_script_ratio(
            source_visible, translation_visible, target_lang=target_lang)

    def _check_script_ratio(self, source_visible: str,
                            translation_visible: str,
                            target_lang: str = "zh",
                            matched_terms: Optional[dict] = None) -> Optional[QualityIssue]:
        # Q-31: a capitalized common UI/stat word left inside otherwise
        # translated text is a missed translation, not a proper noun.
        residual_ui = self._residual_ui_tokens(source_visible, translation_visible)
        if residual_ui:
            return self._make_issue(
                "error",
                f"Common UI/stat tokens left untranslated: {residual_ui}",
                "latin_ratio",
                fragments=residual_ui,
            )

        # A few invented or untranslated English words can be diluted by a
        # longer CJK sentence, so check individual Latin spans as well as the
        # aggregate script ratio below.
        residual_latin = self._residual_latin_spans(
            source_visible, translation_visible)
        if residual_latin:
            return self._make_issue(
                "error",
                f"Unaccounted Latin text in CJK translation: {residual_latin}",
                "latin_ratio",
                fragments=residual_latin,
            )

        expected_re = self._script_char_re(self._target_script(target_lang))
        if expected_re is None:
            return None

        text_only = self._strip_safe_latin_spans(
            source_visible,
            translation_visible,
        )
        if len(text_only) > 5:
            expected_chars = len(expected_re.findall(text_only))
            alpha_chars = len(self._LATIN_SCRIPT_RE.findall(text_only))
            alpha_label = "latin"
            if (target_lang or "").strip().lower().startswith("zh"):
                # For a Chinese target any non-Han alphabet is foreign script.
                # Counting only Latin let a mixed wrong-script answer
                # (你好 Откройте) pass the ratio gate.
                alpha_chars = sum(
                    1 for ch in text_only
                    if ch.isalpha() and not self._CJK_CHAR_RE.fullmatch(ch)
                )
                alpha_label = "foreign"
            total_chars = expected_chars + alpha_chars
            if total_chars > 5:
                script_ratio = expected_chars / total_chars if total_chars else 0.0
                required = 1.0 / (1.0 + self._latin_ratio_threshold)
                if (
                    alpha_chars > expected_chars * self._latin_ratio_threshold
                    or (expected_chars == 0 and alpha_chars > 5)
                ):
                    return self._make_issue(
                        "error",
                        f"Translation appears mostly untranslated "
                        f"({alpha_label}={alpha_chars}, "
                        f"expected_script={expected_chars}, "
                        f"script_ratio={script_ratio:.2f}<{required:.2f})",
                        "latin_ratio",
                        fragments=self._latin_fragments(translation_visible),
                    )
        return None

    def _check_script_presence(
            self,
            source_visible: str,
            translation_visible: str,
            target_lang: str = "zh") -> Optional[QualityIssue]:
        """Q-43: non-CJK targets must actually use their expected script.

        A French/German/... target that returns only CJK/Cyrillic text, or a
        Russian/Ukrainian target that returns only Latin text, is not a
        translation at all.  CJK targets keep using the existing
        ``latin_ratio``/zero-CJK gate to avoid duplicate errors.
        """
        script = self._target_script(target_lang)
        if script not in {"latin", "cyrillic"}:
            return None
        expected_re = self._script_char_re(script)
        if expected_re is None:
            return None
        # The source already uses the target script: nothing to enforce.
        if expected_re.search(source_visible or ""):
            return None
        if len(str(translation_visible or "").strip()) < self._WRONG_SCRIPT_MIN_VISIBLE_CHARS:
            return None
        if expected_re.search(translation_visible or ""):
            return None
        return self._make_issue(
            "error",
            f"Target {target_lang} translation contains no {script} characters",
            "wrong_script",
            fragments=self._latin_fragments(translation_visible),
        )

    @staticmethod
    def _target_script(target_lang: str) -> str:
        """Expected writing system for a target language code (Q-43)."""
        lang = (target_lang or "").strip().lower()
        if not lang:
            return ""
        if lang.startswith(("zh", "ja", "ko")):
            return "cjk"
        if lang.startswith(("ru", "uk")):
            return "cyrillic"
        if lang.startswith(("en", "fr", "de", "es", "it", "pt", "pl", "tr")):
            return "latin"
        return ""

    def _script_char_re(self, script: str):
        if script == "cjk":
            return self._CJK_CHAR_RE
        if script == "cyrillic":
            return self._CYRILLIC_SCRIPT_RE
        if script == "latin":
            return self._LATIN_SCRIPT_RE
        return None

    @staticmethod
    def _is_cjk_target_language(target_lang: str) -> bool:
        lang = (target_lang or "").strip().lower()
        return lang.startswith(("zh", "ja", "ko"))

    def _has_expected_cjk_script(self, text: str, target_lang: str) -> bool:
        """True when the output uses the script expected for a CJK target.

        A Chinese target needs Han characters; kana/hangul-only output is the
        wrong target script, not an alternative Chinese spelling.
        """
        lang = (target_lang or "").strip().lower()
        if lang.startswith("zh"):
            return bool(self._CJK_CHAR_RE.search(str(text or "")))
        return bool(self._ANY_CJK_RE.search(str(text or "")))

    def _residual_ui_tokens(self, source_visible: str,
                            translation_visible: str) -> list[str]:
        if not (
            self._CJK_CHAR_RE.search(translation_visible)
            or self._CYRILLIC_SCRIPT_RE.search(translation_visible)
        ):
            return []
        source_lower = str(source_visible or "").lower()
        fragments: list[str] = []
        for match in re.finditer(r"[A-Za-z][A-Za-z'\-]+", translation_visible):
            token = match.group(0)
            if len(token) < 3 or token.upper() == token:
                continue
            if token.lower() not in self._text_analyzer._COMMON_UI_TOKENS:
                continue
            if token.lower() not in source_lower:
                continue
            if self._is_inside_quotes(translation_visible, match.start()):
                continue
            if token not in fragments:
                fragments.append(token)
        return fragments

    def _check_zero_cjk_translation(
            self,
            source_visible: str,
            translation_visible: str,
            target_lang: str = "zh",
            matched_terms: Optional[dict] = None) -> Optional[QualityIssue]:
        """zh/ja/ko targets must not return pure Latin for a Latin source."""
        if not self._is_cjk_target_language(target_lang):
            return None
        if not self._ALPHA_RE.search(source_visible):
            return None
        if self._has_expected_cjk_script(translation_visible, target_lang):
            return None
        if self._is_latin_only_allowlisted(
                translation_visible, matched_terms=matched_terms):
            return None
        target_script = "Chinese characters" if (
            (target_lang or "").strip().lower().startswith("zh")) else "CJK characters"
        return self._make_issue(
            "error",
            f"Target-language translation contains no {target_script}",
            "latin_ratio",
            fragments=self._latin_fragments(translation_visible),
        )

    def _is_latin_only_allowlisted(
            self,
            translation_visible: str,
            matched_terms: Optional[dict] = None) -> bool:
        cleaned = str(translation_visible or "").strip()
        if not cleaned:
            return False

        keep_original: set[str] = set()
        if isinstance(matched_terms, dict):
            for term, value in matched_terms.items():
                if not isinstance(term, str) or not term.strip() or value is None:
                    continue
                if str(value).strip().casefold() == term.strip().casefold():
                    keep_original.add(term.strip().casefold())
        if cleaned.casefold() in keep_original:
            return True

        for token in cleaned.split():
            stripped = token.strip("()[]{}<>\"'“”‘’「」『』.,!?;:。，、！？；：")
            # Any alphabet counts: a Cyrillic/Greek/Arabic answer is not a
            # Chinese translation even though it has no ASCII letters.
            if not stripped or not any(ch.isalpha() for ch in stripped):
                continue
            if stripped.casefold() in keep_original:
                continue
            if len(stripped) >= 2 and stripped.isascii() and stripped.upper() == stripped:
                continue
            if self._VERSION_TOKEN_RE.fullmatch(stripped):
                continue
            if self._is_path_like_token(stripped):
                continue
            if self._text_analyzer.looks_like_internal_identifier(stripped):
                continue
            if self._CAMEL_IDENTIFIER_TOKEN_RE.fullmatch(stripped):
                continue
            return False
        return True

    @staticmethod
    def _is_path_like_token(token: str) -> bool:
        if not token:
            return False
        if "\\" in token or "://" in token:
            return True
        if ":" in token and "/" not in token:
            return True
        return "/" in token and " " not in token and not token.startswith("/")

    def _containment_severity(self, source_visible: str,
                              translation_visible: str) -> tuple[str, str]:
        source_clean = source_visible.lower()
        translation_clean = translation_visible.lower()
        if source_clean and source_clean in translation_clean:
            pos = translation_clean.find(source_clean)
            if pos == 0 or pos + len(source_clean) == len(translation_clean):
                # The whole source is repeated verbatim before/after the
                # translation: duplicated bilingual output, not an in-sentence
                # term mention.  Do not downgrade it to a warning.
                return "error", "duplicated source text"

        cjk_chars = len(self._CJK_CHAR_RE.findall(translation_visible))
        alpha_chars = len(self._ALPHA_RE.findall(translation_visible))
        total = cjk_chars + alpha_chars
        if total and cjk_chars / total >= 0.5:
            return "warning", "substantial CJK content"

        if source_clean and source_clean in translation_clean:
            pos = translation_clean.find(source_clean)
            leftover = (
                translation_visible[:pos]
                + translation_visible[pos + len(source_clean):]
            )
            leftover_cjk = len(self._CJK_CHAR_RE.findall(leftover))
            if leftover_cjk >= 4 and leftover_cjk * 2 >= cjk_chars:
                return "warning", "non-contained content translated"
        return "error", "source-language content preserved"

    def _has_visible_letter_content(self, text: str) -> bool:
        return any(ch.isalpha() for ch in str(text or ""))

    @staticmethod
    def _digit_sequence(text: str) -> str:
        """Normalized digit sequence for numeric-only label comparison.

        Full-width digits are folded to ASCII and separators are ignored so
        "1000" / "1,000" / "１０００" compare equal.
        """
        normalized = unicodedata.normalize("NFKC", str(text or ""))
        return "".join(ch for ch in normalized if ch.isdigit())

    def _is_cjk_passthrough_source(self, source_visible: str,
                                   target_lang: str) -> bool:
        if not (target_lang or "").strip().lower().startswith("zh"):
            return False
        cjk_chars = len(self._CJK_CHAR_RE.findall(source_visible))
        alpha_chars = len(self._ALPHA_RE.findall(source_visible))
        total = cjk_chars + alpha_chars
        if total <= 0:
            return False
        for match in self._LATIN_SPAN_RE.finditer(source_visible):
            span = match.group(0).strip()
            if not (
                self._looks_like_proper_noun_label(span)
                or self._text_analyzer.looks_like_internal_identifier(span)
                or self._is_acceptable_unchanged_label(span)
                or (" " not in span and self._looks_brand_like_source_token(span))
            ):
                return False
        if cjk_chars / total >= 0.8:
            return True
        # The relaxed ratio is safe only after checking every Latin span is a
        # preservable name/acronym/identifier, not untranslated English prose.
        return cjk_chars >= 3 and cjk_chars * 3 >= alpha_chars

    def _is_acceptable_unchanged_label(self, text: str) -> bool:
        cleaned = self._visible_text(text)
        if not cleaned:
            return False
        if cleaned.casefold() in self._ACCEPTABLE_UNCHANGED_TOKENS:
            return True
        # Version labels ("v1.2.3", "2.0") are not translatable prose.
        if self._VERSION_TOKEN_RE.fullmatch(cleaned):
            return True
        if len(cleaned) > 24 or not self._ALL_CAPS_LABEL_RE.fullmatch(cleaned):
            return False
        # A short all-caps label or version string ("SKSE", "SKSE 2.0.20") may
        # stay unchanged.  A multi-word all-caps phrase without digits
        # ("DO NOT ENTER", "SELL SWORD") is running English text, not an
        # acronym, and must be translated.
        return " " not in cleaned or any(ch.isdigit() for ch in cleaned)

    def _latin_fragments(self, text: str, limit: int = 8) -> list[str]:
        fragments: list[str] = []
        for match in self._LATIN_SPAN_RE.finditer(str(text or "")):
            span = self._WHITESPACE_RE.sub(" ", match.group(0)).strip()
            if span and span not in fragments:
                fragments.append(span)
            if len(fragments) >= limit:
                break
        return fragments

    def check_paragraph_preservation(
            self, source: str, translation: str) -> Optional[QualityIssue]:
        """Q-36: long text must not lose blank-line paragraph breaks."""
        source_breaks = len(self._PARAGRAPH_BREAK_RE.findall(str(source or "")))
        if source_breaks <= 0:
            return None
        translation_breaks = len(
            self._PARAGRAPH_BREAK_RE.findall(str(translation or "")))
        if translation_breaks >= source_breaks:
            return None
        return self._make_issue(
            "error",
            f"Paragraph breaks lost: src={source_breaks}, tgt={translation_breaks}",
            "paragraph_loss",
        )

    def _visible_text(self, text: str) -> str:
        visible = self._text_analyzer.normalize_text(text)
        return self._WHITESPACE_RE.sub(" ", visible).strip()

    @staticmethod
    def _should_check_latin_ratio(target_lang: str) -> bool:
        """Q-43: any non-Latin target script needs the ratio gate.

        Kept under the old name for API/test compatibility; latin-script
        targets are protected by ``_check_script_presence`` instead.
        """
        return QualityChecker._target_script(target_lang) in {"cjk", "cyrillic"}

    @staticmethod
    def _source_contains_exact_latin_span(source: str, span: str) -> bool:
        """Return whether *span* keeps the source's Latin surface casing.

        A model may capitalize an untranslated ordinary word after Chinese
        punctuation (for example ``mistress`` -> ``Mistress``).  That must not
        be mistaken for a proper name.  Apostrophe variants and whitespace are
        normalized because they are harmless surface differences for names.
        """
        source_text = str(source or "")
        candidate = str(span or "").strip()
        if not source_text or not candidate:
            return False
        normalize = lambda value: str(value).replace("’", "'").replace("‘", "'").replace("＇", "'")
        candidate = re.sub(r"\s+", " ", normalize(candidate))
        source_normalized = re.sub(r"\s+", " ", normalize(source_text))
        try:
            pattern = re.compile(
                r"(?<![A-Za-z])" + re.escape(candidate) + r"(?![A-Za-z])"
            )
        except re.error:
            return False
        return bool(pattern.search(source_normalized))

    def _is_preservable_latin_span(
            self, source_visible: str, span: str) -> bool:
        """Whether a Latin span is a source-preserved name/identifier."""
        if not self._source_contains_exact_latin_span(source_visible, span):
            return False
        if (
            self._is_acceptable_unchanged_label(span)
            or self._text_analyzer.looks_like_internal_identifier(span)
            or self._looks_brand_like_source_token(span)
        ):
            return True
        if not self._looks_like_proper_noun_label(span):
            return False
        for match in re.finditer(
                r"(?<![A-Za-z])" + re.escape(span) + r"(?![A-Za-z])", source_visible):
            after = source_visible[match.end():match.end() + 100]
            before = source_visible[max(0, match.start() - 60):match.start()]
            if not self._TERM_SPELLING_AFTER_RE.search(after) and (
                self._TERM_DISCUSSION_AFTER_RE.search(after)
                or self._TERM_DISCUSSION_BEFORE_RE.search(before)
            ):
                return False
        return True

    def _residual_latin_spans(
            self, source_visible: str,
            translation_visible: str) -> list[str]:
        """Find English prose left inside a translation to a non-Latin script."""
        source_lower = str(source_visible or "").casefold()
        fragments: list[str] = []
        checked_spans: set[str] = set()
        for match in self._LATIN_SPAN_RE.finditer(str(translation_visible or "")):
            span = self._WHITESPACE_RE.sub(" ", match.group(0)).strip()
            if len(span) < 2 or span in checked_spans:
                continue
            checked_spans.add(span)
            if span.casefold() not in source_lower:
                fragments.append(span)
                continue
            if span.casefold() in self._LOCALIZE_SOURCE_TERMS:
                fragments.append(span)
                continue
            if self._is_preservable_latin_span(source_visible, span):
                continue
            fragments.append(span)
        return list(dict.fromkeys(fragments))

    def _strip_safe_latin_spans(self, source_visible: str, translation_visible: str) -> str:
        if not translation_visible:
            return ""

        source_acronyms = {
            m.group(0).upper() for m in self._UPPER_ACRONYM_RE.finditer(source_visible or "")
        }
        text = translation_visible
        for acronym in sorted(source_acronyms, key=len, reverse=True):
            text = re.sub(
                r"(?<![A-Za-z])" + re.escape(acronym) + r"(?![A-Za-z])",
                "",
                text,
                flags=re.IGNORECASE,
            )
        spans_to_strip: set[str] = set()
        source_visible_lower = source_visible.lower()

        for match in self._LATIN_SPAN_RE.finditer(text):
            span = self._WHITESPACE_RE.sub(" ", match.group(0)).strip()
            if len(span) < 2:
                continue
            if span.lower() not in source_visible_lower:
                continue
            if (
                    self._looks_like_proper_noun_label(span)
                    or self._text_analyzer.looks_like_internal_identifier(span)
                    or self._is_acceptable_unchanged_label(span)
                    or self._looks_brand_like_source_token(span)):
                spans_to_strip.add(span)

        for span in sorted(spans_to_strip, key=len, reverse=True):
            pattern = re.compile(
                r"(?<![a-zA-Z])" + re.escape(span) + r"(?![a-zA-Z])",
                re.IGNORECASE,
            )
            text = pattern.sub("", text)

        return self._WHITESPACE_RE.sub(" ", text).strip()

    @staticmethod
    def _looks_brand_like_source_token(span: str) -> bool:
        """True for mixed-case/numbered tokens that are kept unchanged by design.

        ``SkyUI``/``BodySlide``/``SKSE64`` are product names, not untranslated
        prose; they may legitimately sit inside an otherwise Chinese label
        (e.g. ``SkyUI 界面``) and must not inflate the latin-ratio count.
        """
        text = str(span or "").strip()
        if len(text) < 3 or not text.isascii():
            return False
        return any(ch.isupper() for ch in text[1:]) or any(ch.isdigit() for ch in text)

    def _looks_like_proper_noun_label(self, text: str) -> bool:
        """Heuristic for labels like location/NPC names that may legitimately stay romanized."""
        if not text:
            return False

        cleaned = self._text_analyzer.strip_markup_and_placeholders(text)
        cleaned = cleaned.strip().strip('"').strip("'")
        if not cleaned:
            return False

        # Reject sentence-like strings and long text.
        if len(cleaned) > 48 or any(ch in cleaned for ch in ".!?;:,"):
            return False

        tokens = [t for t in cleaned.split() if t]
        if not tokens or len(tokens) > 4:
            return False

        for token in tokens:
            lower = token.lower()
            if self._text_analyzer.is_common_ui_token(token):
                return False
            if lower in self._LOCALIZE_SOURCE_TERMS:
                return False
            if lower in self._ALLOW_CONNECTORS:
                continue
            if not self._PROPER_NOUN_TOKEN_RE.match(token):
                return False

        return True

    def _check_placeholder_adjacent_latin_residue(
            self,
            source: str,
            translation: str,
            target_lang: str = "zh") -> Optional[QualityIssue]:
        """Flag stray single Latin letters next to percent/placeholder clusters.

        This catches format-shell pollution such as ``<mag>% m伤害`` where the
        first letter of an English comparative (``more``/``faster``) survived as
        if it were a protected token. Real source placeholders like ``%s`` or
        ``%f`` are skipped when they appear in the source token sequence.
        """
        if not self._is_cjk_target_language(target_lang):
            return None
        if not translation:
            return None

        source_tokens = set(self._text_analyzer.extract_placeholder_tokens(source))
        source_tokens.update(self._text_analyzer.extract_protected_format_tokens(source))

        fragments: list[str] = []
        for match in self._PLACEHOLDER_ADJACENT_LATIN_RE.finditer(translation):
            letter = match.group("letter")
            candidate_placeholder = f"%{letter}"
            if candidate_placeholder in source_tokens:
                continue

            fragment = match.group(0).strip()
            if fragment and fragment not in fragments:
                fragments.append(fragment)

        if not fragments:
            return None

        return QualityIssue(
            issue_type=QualityIssueType.UNTRANSLATED,
            severity="error",
            details=f"Possible source-language letter residue near placeholder/percent sign: {fragments}",
            rule_id="placeholder_adjacent_latin_residue",
            fragments=fragments,
        )

    # --- Layer 2: Untranslated glossary fragments ---

    def _check_untranslated_fragments(self, source: str, translation: str,
                                       matched_terms: Optional[dict] = None) -> Optional[QualityIssue]:
        """Flag glossary terms that should have been translated but survived (Q-06)."""
        if not matched_terms:
            return None

        untranslated: list[str] = []
        for term, expected_tl in matched_terms.items():
            if not term or not expected_tl:
                continue
            term_text = str(term).strip()
            expected_text = str(expected_tl).strip()
            # Only check terms that actually occur in the source and contain
            # alphabetic content (2+ alpha chars).
            if not self._ALPHA_RE.search(term_text) or len(term_text) < 2:
                continue
            if not self._term_present_in_source(term_text, source):
                continue
            # Keep-original glossary entries are intentional.
            if expected_text.casefold() == term_text.casefold():
                continue
            if term_text.casefold() in expected_text.casefold():
                continue
            # All-caps abbreviations are acceptable source-language tokens.
            if len(term_text) >= 2 and term_text.upper() == term_text:
                continue

            pattern = re.compile(
                r"(?<![a-zA-Z])" + re.escape(term_text) + r"(?![a-zA-Z])",
                re.IGNORECASE,
            )
            if any(
                not self._is_inside_quotes(translation, match.start())
                for match in pattern.finditer(translation)
            ):
                untranslated.append(term_text)

        if untranslated:
            return QualityIssue(
                issue_type=QualityIssueType.UNTRANSLATED,
                severity="error",
                details=f"Untranslated glossary fragments: {untranslated}",
                rule_id="glossary_fragment",
                fragments=untranslated,
            )
        return None

    def _check_required_glossary_terms(
            self, translation: str, required_terms: dict) -> Optional[QualityIssue]:
        if not required_terms:
            return None

        apostrophes = str.maketrans({"’": "'", "‘": "'"})

        def normalized(text: str) -> str:
            visible = unicodedata.normalize("NFKC", self._visible_text(text))
            return visible.casefold().translate(apostrophes).strip(".!?。！？… ")

        visible_translation = normalized(translation)
        missing = []
        for term, expected in required_terms.items():
            anchor = normalized(expected)
            if anchor and not self._term_form_present(anchor, visible_translation, standalone_han=False):
                missing.append(f"{term} -> {expected}")
        if not missing:
            return None
        return QualityIssue(
            issue_type=QualityIssueType.UNTRANSLATED, severity="error",
            details=f"Missing required glossary translations: {missing[:6]}",
            rule_id="glossary_required_missing", fragments=missing[:6],
        )

    # --- R-30: rich glossary metadata consumption ---

    _FORBIDDEN_KEYS = ("forbidden", "forbidden_translations", "banned")
    _FORBIDDEN_LATIN_WORD_CHARS = r"[A-Za-z\u00c0-\u024f\u0300-\u036f\u1e00-\u1eff\d_]"
    _FORBIDDEN_HAN_CHARS = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"

    @classmethod
    def _forbidden_variant_present(cls, variant: str, translation_folded: str) -> bool:
        return cls._term_form_present(variant, translation_folded, standalone_han=True)

    @classmethod
    def _term_form_present(cls, variant: str, translation_folded: str, *, standalone_han: bool) -> bool:
        term = variant.casefold()
        pattern = re.escape(term)
        if standalone_han and re.fullmatch(cls._FORBIDDEN_HAN_CHARS, term):
            # A lone Han character is not evidence when it belongs to a
            # longer word. Multi-character banned names still match prose.
            neighbours = cls._FORBIDDEN_HAN_CHARS
            pattern = rf"(?<!{neighbours}){pattern}(?!{neighbours})"
        elif cls._LATIN_SCRIPT_RE.search(term):
            neighbours = cls._FORBIDDEN_LATIN_WORD_CHARS
            if re.fullmatch(neighbours, term[0]):
                pattern = rf"(?<!{neighbours}){pattern}"
            if re.fullmatch(neighbours, term[-1]):
                pattern = rf"{pattern}(?!{neighbours})"
        return re.search(pattern, translation_folded) is not None

    def _check_forbidden_terms(
            self,
            translation: str,
            rich_meta: Optional[dict] = None) -> Optional[QualityIssue]:
        """A translation must never use a glossary entry's forbidden variants."""
        if not rich_meta or not isinstance(rich_meta, dict):
            return None
        translation_text = str(translation or "")
        if not translation_text:
            return None
        translation_folded = translation_text.casefold()

        found: list[str] = []
        for _term, meta in rich_meta.items():
            if not isinstance(meta, dict):
                continue
            values = None
            for key in self._FORBIDDEN_KEYS:
                if meta.get(key):
                    values = meta.get(key)
                    break
            if values is None:
                continue
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, (list, tuple, set)):
                continue
            for value in values:
                banned = str(value or "").strip()
                if not banned:
                    continue
                if banned not in found and self._forbidden_variant_present(banned, translation_folded):
                    found.append(banned)
        if not found:
            return None
        return QualityIssue(
            issue_type=QualityIssueType.UNTRANSLATED,
            severity="error",
            details=f"Translation uses forbidden glossary variant(s): {found}",
            rule_id="forbidden_term",
            fragments=found,
        )

    _QUOTE_PAIRS = (('"', '"'), ("“", "”"), ("「", "」"), ("『", "』"), ("‘", "’"))

    @classmethod
    def _is_inside_quotes(cls, text: str, index: int) -> bool:
        source = str(text or "")
        if index <= 0 or index > len(source):
            return False
        prefix = source[:index]
        for open_ch, close_ch in cls._QUOTE_PAIRS:
            if open_ch == close_ch:
                if prefix.count(open_ch) % 2 == 1:
                    return True
            elif prefix.count(open_ch) > prefix.count(close_ch):
                return True
        return False

    @staticmethod
    def _term_present_in_source(term: str, source: str) -> bool:
        if not term or not source:
            return False
        try:
            pattern = re.compile(
                r"(?<![A-Za-z0-9_])" + re.escape(term) + r"(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
        except re.error:
            return term.casefold() in str(source).casefold()
        return bool(pattern.search(str(source)))

    # --- Layer 3: Format preservation ---

    def _check_format_preservation(self, source: str, translation: str,
                                   target_lang: str = "zh",
                                   strict_whitespace: bool = True,
                                   whitespace_policy: Optional[str] = None) -> list[QualityIssue]:
        """Check that protected formatting tokens are preserved exactly."""
        issues = []
        normalized_whitespace_policy = self._text_analyzer.normalize_whitespace_policy(
            whitespace_policy,
            strict_format_whitespace=strict_whitespace,
        )

        source_format_tokens = self._text_analyzer.extract_protected_format_tokens(
            source,
            whitespace_policy=normalized_whitespace_policy,
        )
        translation_format_tokens = self._text_analyzer.extract_protected_format_tokens(
            translation,
            whitespace_policy=normalized_whitespace_policy,
        )
        source_compare_tokens, source_runtime_tokens = self._split_runtime_tokens_for_format_compare(
            source_format_tokens,
            target_lang=target_lang,
        )
        translation_compare_tokens, translation_runtime_tokens = self._split_runtime_tokens_for_format_compare(
            translation_format_tokens,
            target_lang=target_lang,
        )

        if source_compare_tokens != translation_compare_tokens:
            if normalized_whitespace_policy == TextAnalyzer.WHITESPACE_POLICY_RELAXED_ALL:
                source_tokens_to_compare = self._drop_whitespace_tokens(source_compare_tokens)
                translation_tokens_to_compare = self._drop_whitespace_tokens(translation_compare_tokens)
            elif normalized_whitespace_policy == TextAnalyzer.WHITESPACE_POLICY_RELAXED_SPACES:
                source_tokens_to_compare = self._drop_plain_space_tokens(source_compare_tokens)
                translation_tokens_to_compare = self._drop_plain_space_tokens(translation_compare_tokens)
            else:
                source_tokens_to_compare = source_compare_tokens
                translation_tokens_to_compare = translation_compare_tokens

            if source_tokens_to_compare != translation_tokens_to_compare:
                issues.append(QualityIssue(
                    issue_type=QualityIssueType.FORMAT_VIOLATION,
                    severity="error",
                    details=self._describe_token_sequence_mismatch(
                        "Protected format sequence mismatch",
                        source_compare_tokens,
                        translation_compare_tokens,
                    ),
                    rule_id="protected_token_sequence",
                    fragments=self._collect_sequence_fragments(source_compare_tokens, translation_compare_tokens),
                ))

        if Counter(source_runtime_tokens) != Counter(translation_runtime_tokens):
            issues.append(QualityIssue(
                issue_type=QualityIssueType.FORMAT_VIOLATION,
                severity="error",
                details=self._describe_token_sequence_mismatch(
                    "Skyrim runtime token mismatch",
                    source_runtime_tokens,
                    translation_runtime_tokens,
                ),
                rule_id="runtime_token_sequence",
                fragments=self._collect_sequence_fragments(source_runtime_tokens, translation_runtime_tokens),
            ))
        elif not self._should_check_latin_ratio(target_lang):
            if source_runtime_tokens != translation_runtime_tokens:
                issues.append(QualityIssue(
                    issue_type=QualityIssueType.FORMAT_VIOLATION,
                    severity="error",
                    details=self._describe_token_sequence_mismatch(
                        "Skyrim runtime token order mismatch",
                        source_runtime_tokens,
                        translation_runtime_tokens,
                    ),
                    rule_id="runtime_token_sequence",
                    fragments=self._collect_sequence_fragments(source_runtime_tokens, translation_runtime_tokens),
                ))

        source_placeholders = self._text_analyzer.extract_placeholder_tokens(source)
        translation_placeholders = self._text_analyzer.extract_placeholder_tokens(translation)
        if [p.lower() for p in source_placeholders] != [p.lower() for p in translation_placeholders]:
            issues.append(QualityIssue(
                issue_type=QualityIssueType.PLACEHOLDER_MISMATCH,
                severity="error",
                details=self._describe_token_sequence_mismatch(
                    "Placeholder sequence mismatch",
                    source_placeholders,
                    translation_placeholders,
                ),
                rule_id="placeholder_sequence",
                fragments=self._collect_sequence_fragments(source_placeholders, translation_placeholders),
            ))

        return issues

    def _split_runtime_tokens_for_format_compare(
            self,
            tokens: list[str],
            target_lang: str = "zh") -> tuple[list[str], list[str]]:
        compare_tokens: list[str] = []
        runtime_tokens: list[str] = []

        for idx, token in enumerate(tokens):
            if self._is_ignorable_runtime_adjacent_space(tokens, idx, target_lang=target_lang):
                continue
            if self._is_runtime_token(token):
                runtime_tokens.append(token)
                continue
            compare_tokens.append(token)

        return compare_tokens, runtime_tokens

    def _is_runtime_token(self, token: str) -> bool:
        return self._text_analyzer.is_skyrim_runtime_token(str(token))

    def _is_ignorable_runtime_adjacent_space(
            self,
            tokens: list[str],
            index: int,
            target_lang: str = "zh") -> bool:
        if not self._is_cjk_target_language(target_lang):
            return False
        if index < 0 or index >= len(tokens):
            return False

        token = str(tokens[index])
        if not re.fullmatch(r"[ \t]+", token):
            return False

        prev_non_space = self._nearest_non_space_token(tokens, index, step=-1)
        next_non_space = self._nearest_non_space_token(tokens, index, step=1)
        return self._is_runtime_token(prev_non_space) or self._is_runtime_token(next_non_space)

    @staticmethod
    def _nearest_non_space_token(tokens: list[str], index: int, step: int) -> str:
        pos = index + step
        while 0 <= pos < len(tokens):
            token = str(tokens[pos])
            if not token.isspace():
                return token
            pos += step
        return ""

    def _check_glossary_punctuation(
            self, source: str, translation: str,
            matched_terms: Optional[dict]) -> Optional[QualityIssue]:
        """Catch emphatic punctuation attached to an otherwise clean glossary name."""
        if not matched_terms or re.search(r"[!！¡]", self._visible_text(source)):
            return None
        visible_translation = self._visible_text(translation)
        fragments: list[str] = []
        for term, expected in matched_terms.items():
            term_text, expected_text = str(term or "").strip(), str(expected or "").strip()
            if (not expected_text or len(expected_text) > 80
                    or re.search(r"[.!?。！？…]", term_text + expected_text)
                    or not self._term_present_in_source(term_text, source)):
                continue
            pattern = re.escape(expected_text) + r"\s{0,8}[!！]"
            if expected_text[-1:].isascii() and expected_text[-1:].isalnum():
                pattern = r"(?<![A-Za-z0-9_])" + pattern
            fragments.extend(match.group(0) for match in re.finditer(pattern, visible_translation))
        if not fragments:
            return None
        return QualityIssue(
            issue_type=QualityIssueType.FORMAT_VIOLATION,
            severity="error",
            details="Unsupported exclamation attached to glossary translation; keep the name separate from dialogue punctuation",
            rule_id="glossary_punctuation",
            fragments=list(dict.fromkeys(fragments)),
        )

    def _check_paired_wrapper_preservation(
            self,
            source: str,
            translation: str) -> Optional[QualityIssue]:
        """Preserve outer wrapper structure without requiring identical glyphs.

        ASCII parentheses and quotes may be localized, but whole-text wrappers
        must not be added, dropped, or changed in scope.
        """
        source_wrappers = self._extract_outer_wrapper_groups(source)
        translation_wrappers = self._extract_outer_wrapper_groups(translation)
        if source_wrappers == translation_wrappers:
            return None
        if not source_wrappers and (
                self._has_ambiguous_quote_boundary(source)
                or self._has_ambiguous_quote_boundary(translation)):
            # Multiple quoted spans and possessive apostrophes can look like
            # a whole-text quote. Do not reject additions on ambiguous evidence.
            return None

        expected = self._describe_wrapper_groups(source_wrappers)
        actual = self._describe_wrapper_groups(translation_wrappers)
        if (
                len(translation_wrappers) > len(source_wrappers)
                and translation_wrappers[:len(source_wrappers)] == source_wrappers):
            return QualityIssue(
                issue_type=QualityIssueType.FORMAT_VIOLATION,
                severity="error",
                details=(
                    f"Added outer paired wrapper(s) not present in source: "
                    f"expected {expected}, got {actual}"
                ),
                rule_id="paired_wrapper_added",
            )

        is_missing = (
            not translation_wrappers
            or (
                len(translation_wrappers) < len(source_wrappers)
                and source_wrappers[:len(translation_wrappers)] == translation_wrappers
            )
        )

        if is_missing:
            return QualityIssue(
                issue_type=QualityIssueType.FORMAT_VIOLATION,
                severity="error",
                details=(
                    f"Missing outer paired wrapper(s): expected {expected}, "
                    f"got {actual}"
                ),
                rule_id="paired_wrapper_missing",
            )

        return QualityIssue(
            issue_type=QualityIssueType.FORMAT_VIOLATION,
            severity="error",
            details=f"Outer paired wrapper mismatch: expected {expected}, got {actual}",
            rule_id="paired_wrapper_mismatch",
        )

    def _extract_outer_wrapper_groups(self, text: str) -> list[str]:
        remaining = self._wrapper_visible_text(text)
        groups: list[str] = []

        while remaining and len(groups) < self._MAX_OUTER_WRAPPER_DEPTH:
            wrapper = self._detect_outer_wrapper(remaining)
            if not wrapper:
                break

            group_id, open_ch, close_ch = wrapper
            groups.append(group_id)
            remaining = remaining[len(open_ch):len(remaining) - len(close_ch)].strip()

        return groups

    def _wrapper_visible_text(self, text: str) -> str:
        if text is None:
            return ""
        return self._text_analyzer.strip_markup_and_placeholders(text).strip()

    def _has_ambiguous_quote_boundary(self, text: str) -> bool:
        visible = self._wrapper_visible_text(text)
        if len(visible) < 2:
            return False
        for opening, closing in self._QUOTE_WRAPPER_PAIRS:
            if not visible.startswith(opening) or not visible.endswith(closing):
                continue
            if opening == closing:
                delimiter_count = sum(
                    ch == opening and not self._is_word_apostrophe(visible, idx)
                    for idx, ch in enumerate(visible)
                )
                return delimiter_count != 2
            return not self._has_outer_wrapper(visible, opening, closing)
        return False

    def _detect_outer_wrapper(self, text: str) -> Optional[tuple[str, str, str]]:
        if not text or len(text) < 2:
            return None

        for group_id, pairs in self._OUTER_WRAPPER_GROUPS:
            for open_ch, close_ch in pairs:
                if self._has_outer_wrapper(text, open_ch, close_ch):
                    return group_id, open_ch, close_ch

        return None

    @classmethod
    def _has_outer_wrapper(cls, text: str, open_ch: str, close_ch: str) -> bool:
        if not text or len(text) < len(open_ch) + len(close_ch):
            return False
        if not text.startswith(open_ch) or not text.endswith(close_ch):
            return False
        if open_ch == close_ch:
            if cls._looks_like_multiple_same_char_wrapped_segments(text, open_ch):
                return False
            return len(text) >= len(open_ch) + len(close_ch)

        depth = 0
        last_index = len(text) - len(close_ch)
        for idx, ch in enumerate(text):
            if cls._is_word_apostrophe(text, idx):
                continue
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth < 0:
                    return False
                if depth == 0 and idx != last_index:
                    return False

        return depth == 0

    @classmethod
    def _looks_like_multiple_same_char_wrapped_segments(cls, text: str, wrapper_ch: str) -> bool:
        if not text or not wrapper_ch or len(wrapper_ch) != 1:
            return False

        quote_positions = [
            idx for idx, ch in enumerate(text)
            if ch == wrapper_ch and not cls._is_word_apostrophe(text, idx)
        ]
        if len(quote_positions) == 2:
            return False
        if len(quote_positions) < 4 or len(quote_positions) % 2 == 1:
            return True

        for pos in range(1, len(quote_positions) - 1, 2):
            close_idx = quote_positions[pos]
            next_quote_idx = quote_positions[pos + 1]
            between = text[close_idx + 1:next_quote_idx]
            if cls._SAME_CHAR_WRAPPER_SEGMENT_SEPARATOR_RE.fullmatch(between):
                return True

        return False

    @classmethod
    def _is_word_apostrophe(cls, text: str, index: int) -> bool:
        # Word-internal Latin apostrophes are not quotation delimiters.
        return bool(
            text[index] in {"'", "’"}
            and 0 < index < len(text) - 1
            and cls._LATIN_SCRIPT_RE.fullmatch(text[index - 1])
            and cls._LATIN_SCRIPT_RE.fullmatch(text[index + 1])
        )

    def _describe_wrapper_groups(self, groups: list[str]) -> str:
        if not groups:
            return "no outer wrapper"
        return " -> ".join(
            self._WRAPPER_GROUP_LABELS.get(group, group)
            for group in groups
        )

    @staticmethod
    def _drop_whitespace_tokens(tokens: list[str]) -> list[str]:
        return [token for token in tokens if not str(token).isspace()]

    @staticmethod
    def _drop_plain_space_tokens(tokens: list[str]) -> list[str]:
        return [
            token for token in tokens
            if not (token and all(ch == " " for ch in str(token)))
        ]

    @staticmethod
    def _collect_sequence_fragments(source_tokens: list[str], translation_tokens: list[str]) -> list[str]:
        fragments: list[str] = []
        max_len = max(len(source_tokens), len(translation_tokens))
        for idx in range(max_len):
            src = source_tokens[idx] if idx < len(source_tokens) else None
            dst = translation_tokens[idx] if idx < len(translation_tokens) else None
            if src == dst:
                continue
            if src and src not in fragments:
                fragments.append(src)
            if dst and dst not in fragments:
                fragments.append(dst)
        return fragments

    @staticmethod
    def _describe_token_sequence_mismatch(prefix: str, source_tokens: list[str],
                                          translation_tokens: list[str]) -> str:
        max_len = max(len(source_tokens), len(translation_tokens))
        for idx in range(max_len):
            src = source_tokens[idx] if idx < len(source_tokens) else None
            dst = translation_tokens[idx] if idx < len(translation_tokens) else None
            if src == dst:
                continue
            src_repr = repr(src) if src is not None else "<missing>"
            dst_repr = repr(dst) if dst is not None else "<missing>"
            return f"{prefix} at index {idx}: expected {src_repr}, got {dst_repr}"

        return prefix
