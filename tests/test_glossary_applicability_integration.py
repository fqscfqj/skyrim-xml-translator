"""Exercise glossary applicability through single, batch, and cache translation."""

import json
import unittest

from test_translation_quality_v3 import _FakeConfig, _LocalExtractionRAG, _ScriptedLLM

from src.translation.glossary_applicability import required_entries, resolve_glossary
from src.translation.translator import Translator


_UI = {"text_kind": "ui"}
_DIALOGUE = {"record_type": "INFO", "field_type": "NAM1"}
_NPC = {"record_type": "NPC_", "field_type": "FULL"}
_LABEL = {"Echo": "回声效果"}
_LABEL_META = {"Echo": {"domain": "setting", "forbidden": ["回音"]}}
_WRONG_LABEL = "混响"
_COMMON_SOURCE = "I heard an echo in the hall."
_COMMON_TRANSLATION = "我听见大厅里有回音。"
_MISSING_RULE = "glossary_required_missing"


def _single(translation):
    return json.dumps({"translation": translation}, ensure_ascii=False)


def _batch(translations):
    return json.dumps({"translations": [
        {"id": index, "translation": translation}
        for index, translation in translations.items()
    ]}, ensure_ascii=False)


def _translator(glossary, metadata, responses):
    rag = _LocalExtractionRAG(_FakeConfig(), glossary)
    rag.rich_meta.update(metadata)
    return Translator(_ScriptedLLM(responses), rag)


def _seed_cache(translator, source, translation, hint):
    context = translator._with_resolved_whitespace_policy(source, hint)
    translator._translation_cache.put(
        source, "default", "zh", translation,
        context_key=translator._translation_context_key(source, context, use_rag=True),
    )


class GlossaryApplicabilityIntegrationTests(unittest.TestCase):
    def test_ui_requires_exact_label_but_dialogue_accepts_the_common_sense(self):
        translator = _translator(_LABEL, _LABEL_META, [
            _single(_COMMON_TRANSLATION), _single(_WRONG_LABEL), _single(_LABEL["Echo"]),
        ])

        prose, prose_debug = translator.translate_text(
            _COMMON_SOURCE, context_hint=_DIALOGUE, max_retries=0, return_debug_info=True)
        label, label_debug = translator.translate_text(
            "Echo", context_hint=_UI, max_retries=1, return_debug_info=True)

        self.assertEqual(_COMMON_TRANSLATION, prose)
        self.assertIn("Echo", prose_debug["raw_matched_terms"])
        self.assertEqual({}, prose_debug["required_terms"])
        self.assertEqual(_LABEL["Echo"], label)
        self.assertEqual(_LABEL, label_debug["required_terms"])
        self.assertEqual([False, True], [
            attempt["accepted"] for attempt in label_debug["translation_attempts"]
        ])
        self.assertEqual(3, translator.llm_client.calls)
        user_prompts = [messages[-1]["content"] for messages in translator.llm_client.messages_seen]
        self.assertIn("Echo -> 回声效果", user_prompts[1])
        self.assertIn(_MISSING_RULE, user_prompts[2])
        self.assertIn(_LABEL["Echo"], user_prompts[2])

    def test_npc_spelling_is_required_in_the_name_field_and_capitalized_dialogue(self):
        names = {"Echo": "艾珂"}
        metadata = {"Echo": {"domain": "npc", "forbidden": ["回音"]}}
        translator = _translator(names, metadata, [_single(_COMMON_TRANSLATION)])
        prose, debug = translator.translate_text(
            _COMMON_SOURCE, context_hint=_DIALOGUE, max_retries=0, return_debug_info=True)
        self.assertEqual(_COMMON_TRANSLATION, prose)
        self.assertIn("Echo", debug["raw_matched_terms"])
        self.assertEqual({}, debug["required_terms"])

        for source, hint, missing, corrected in (
            ("Echo", _NPC, "艾可", "艾珂"),
            ("Ask Echo about the key.", _DIALOGUE, "去打听钥匙的下落。", "向艾珂打听钥匙的下落。"),
        ):
            with self.subTest(source=source):
                translator = _translator(names, metadata, [_single(missing), _single(corrected)])
                result, debug = translator.translate_text(
                    source, context_hint=hint, max_retries=1, return_debug_info=True)
                self.assertEqual(corrected, result)
                self.assertEqual(names, debug["required_terms"])
                self.assertEqual(2, translator.llm_client.calls)
                self.assertIn(_MISSING_RULE, translator.llm_client.messages_seen[1][-1]["content"])

    def test_adding_unrelated_senses_cannot_reject_natural_prose(self):
        source = "I felt a draft through the crack in the door."
        expected = "冷风从门缝里灌了进来。"
        initial = {"Draft": "草稿"}
        additions = {"Crack": "裂痕", "Door": "门户", "Draft Horse": "挽马"}
        for glossary in (initial, {**initial, **additions}):
            with self.subTest(glossary=glossary):
                translator = _translator(glossary, {}, [_single(expected)])
                result, debug = translator.translate_text(
                    source, context_hint=_DIALOGUE, max_retries=0, return_debug_info=True)
                self.assertEqual(expected, result)
                self.assertEqual(1, translator.llm_client.calls)
                self.assertEqual({}, debug["required_terms"])
                self.assertIn("Draft", debug["raw_matched_terms"])
                if "Crack" in glossary:
                    self.assertIn("Crack", debug["raw_matched_terms"])

    def test_one_present_required_name_does_not_excuse_another_missing_name(self):
        names = {"Echo": "艾珂", "Briar": "布莱尔"}
        translator = _translator(names, {name: {"domain": "npc"} for name in names}, [
            _single("向艾珂打听钥匙的下落。"),
        ])

        with self.assertRaisesRegex(RuntimeError, _MISSING_RULE) as caught:
            translator.translate_text(
                "Ask Echo and Briar about the key.", context_hint=_DIALOGUE,
                max_retries=0, return_debug_info=True)

        self.assertEqual(names, caught.exception.debug_info["required_terms"])
        self.assertEqual(1, translator.llm_client.calls)
        self.assertEqual(0, translator._translation_cache.size())

    def test_batch_falls_back_only_for_the_missing_required_label(self):
        translator = _translator(_LABEL, _LABEL_META, [
            _batch({0: _COMMON_TRANSLATION, 1: _WRONG_LABEL}),
            _single(_LABEL["Echo"]),
        ])

        results = translator.translate_batch_texts(
            [_COMMON_SOURCE, "Echo"], context_hints=[_DIALOGUE, _UI],
            max_retries=0, return_debug_info=True)

        self.assertEqual([_COMMON_TRANSLATION, _LABEL["Echo"]], [text for text, _ in results])
        prose_debug, label_debug = (debug for _, debug in results)
        self.assertEqual("batch_translate", prose_debug["translation_attempts"][0]["stage"])
        self.assertEqual({}, prose_debug["required_terms"])
        self.assertEqual(_LABEL, label_debug["required_terms"])
        self.assertEqual(2, translator.llm_client.calls)
        self.assertNotIn(_COMMON_SOURCE, translator.llm_client.messages_seen[1][-1]["content"])
        self.assertEqual(2, translator._translation_cache.size())

    def test_single_and_batch_cache_recheck_only_in_scope_requirements(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                response = _batch({1: _LABEL["Echo"]}) if batch else _single(_LABEL["Echo"])
                translator = _translator(_LABEL, _LABEL_META, [response])
                # Seed under the current policy key to exercise validation, not a cache miss.
                _seed_cache(translator, _COMMON_SOURCE, _COMMON_TRANSLATION, _DIALOGUE)
                _seed_cache(translator, "Echo", _WRONG_LABEL, _UI)

                if batch:
                    translations = translator.translate_batch_texts(
                        [_COMMON_SOURCE, "Echo"], context_hints=[_DIALOGUE, _UI], max_retries=0)
                else:
                    translations = [
                        translator.translate_text(_COMMON_SOURCE, context_hint=_DIALOGUE, max_retries=0),
                        translator.translate_text("Echo", context_hint=_UI, max_retries=0),
                    ]

                self.assertEqual([_COMMON_TRANSLATION, _LABEL["Echo"]], translations)
                self.assertEqual(1, translator.llm_client.calls)
                self.assertNotIn(_COMMON_SOURCE, translator.llm_client.messages_seen[0][-1]["content"])
                self.assertEqual(_LABEL["Echo"], translator.translate_text(
                    "Echo", context_hint=_UI, max_retries=0))
                self.assertEqual(1, translator.llm_client.calls)


    def test_reported_clear_idiom_does_not_require_game_senses(self):
        source = "Now that I've made that perfectly clear, I believe it's your turn to speak."
        expected = "既然我已经说得很清楚了，我想该轮到你说了。"
        glossary = {"Clear": "清零", "Turn": "驱逐"}
        translator = _translator(glossary, {}, [_single(expected)])
        result, debug = translator.translate_text(
            source, context_hint=_DIALOGUE, max_retries=0, return_debug_info=True)
        self.assertEqual(expected, result)
        self.assertEqual(glossary, debug["raw_matched_terms"])
        self.assertEqual({}, debug["required_terms"])


class GlossaryApplicabilityPolicyTests(unittest.TestCase):
    def test_conflicting_label_rows_are_references_not_two_requirements(self):
        decisions = resolve_glossary(
            "Echo", {"Echo": "回声效果", "ECHO": "混响"},
            rich_meta={"Echo": {"domain": "setting"}, "ECHO": {"domain": "setting"}},
            context_hint=_UI,
        )
        self.assertEqual({}, required_entries(decisions))
        self.assertEqual({"conflicting_translations"}, {entry.reason for entry in decisions.values()})

    def test_semantic_only_and_related_hits_cannot_be_requirements(self):
        for args in ({"allow_required": False}, {"reference_terms": _LABEL}):
            with self.subTest(args=args):
                matched = {} if "reference_terms" in args else _LABEL
                decisions = resolve_glossary(
                    "Echo", matched, rich_meta=_LABEL_META, context_hint=_UI, **args)
                self.assertEqual("reference", decisions["Echo"].level)

    def test_sentence_initial_capital_is_not_identity_evidence(self):
        decisions = resolve_glossary(
            "Echo is an effect you can hear.", {"Echo": "艾珂"},
            rich_meta={"Echo": {"domain": "npc"}}, context_hint=_DIALOGUE)
        self.assertEqual("reference", decisions["Echo"].level)

    def test_short_ui_tooltip_is_an_example_not_a_fixed_label(self):
        for source, hint in (
            ("Restore 20 points of Health.", _UI),
            ("Echo", {**_UI, "entry_type": "tooltip"}),
        ):
            with self.subTest(source=source, hint=hint):
                decisions = resolve_glossary(
                    source, {source: "术语译例"},
                    rich_meta={source: {"domain": "setting"}}, context_hint=hint)
                self.assertEqual("reference", decisions[source].level)
