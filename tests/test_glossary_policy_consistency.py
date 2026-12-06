"""Offline regressions for canonical glossary prompt/QC evidence."""

import json
import unittest
from unittest import mock

from src.translation.translator import Translator


_EXACT_EXAMPLE_HEALTH = "\u6574\u6761\u8bd1\u4f8b\u53c2\u8003\n- Health ->"
_BACKGROUND_REFERENCE_HEALTH = "\u80cc\u666f\u53c2\u8003\n- Health ->"
_FORBIDDEN_TRANSLATION_LABEL = "\u7981\u6b62\u4f7f\u7528\u4ee5\u4e0b\u8bd1\u540d"


class _Config:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, section, key, default=None):
        return self.values.get((section, key), default)


class _RAG:
    def __init__(self, config):
        self.config = config
        self.glossary = {"Health": "\u751f\u547d", "Damage Health": "\u751f\u547d\u51cf\u635f"}

    def get_glossary_fingerprint(self):
        return "offline-glossary"

    def search_terms(self, keywords, **kwargs):
        return {"Health": "\u751f\u547d"}, [{
            "query": "Health", "selected_terms": ["Health"],
            "reference_candidates": ["Damage Health"],
        }]

    def get_rich_meta(self, term):
        if term == "Health":
            return {"domain": "word_of_power", "forbidden": ["\u5065\u5eb7"]}
        return {}


class _LLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages_seen = []

    def chat_completion(self, messages, **kwargs):
        self.messages_seen.append(messages)
        if not self.responses:
            raise AssertionError("Unexpected model retry/fallback")
        return self.responses.pop(0)


def _translator(responses, values=None):
    config = _Config(values)
    return Translator(_LLM(responses), _RAG(config))


class GlossaryPolicyConsistencyTests(unittest.TestCase):
    def test_single_exact_example_cannot_reject_correct_translation(self):
        translator = _translator(['{"translation":"\\u5065\\u5eb7"}'])
        result, debug = translator.translate_text(
            "Health", context_hint={"text_kind": "ui"},
            max_retries=0, return_debug_info=True)
        self.assertEqual("\u5065\u5eb7", result)
        self.assertEqual({"Health": "\u751f\u547d"}, debug["matched_terms"])
        self.assertEqual({"Health": "\u751f\u547d"}, debug["raw_matched_terms"])
        self.assertEqual({}, debug["required_terms"])
        self.assertEqual({"level": "reference", "reason": "exact_example"},
                         debug["glossary_decisions"]["Health"])
        self.assertIn("Damage Health", debug["raw_reference_terms"])
        self.assertEqual({"Damage Health": "\u751f\u547d\u51cf\u635f"}, debug["reference_terms"])
        self.assertIn(_EXACT_EXAMPLE_HEALTH, debug["glossary_context"])
        self.assertIn(debug["glossary_context"], debug["user_prompt"])
        self.assertNotIn(_FORBIDDEN_TRANSLATION_LABEL, debug["glossary_context"])
        self.assertEqual(1, len(translator.llm_client.messages_seen))

    def test_scope_and_config_keep_legitimate_glossary_metadata(self):
        for hint, values in [
            ({"text_kind": "dialogue"}, {}),
            ({"record_type": "DIAL"}, {}),
            ({"text_kind": "ui"}, {("rag", "glossary_domain_filter_enabled"): False}),
        ]:
            with self.subTest(hint=hint, values=values):
                translator = _translator([], values)
                source = "Restore Health"
                raw = translator._run_rag_phase(source)
                filtered = translator._apply_glossary_policy_to_rag_result(source, raw, hint)
                self.assertEqual({"Health": "\u751f\u547d"}, filtered["matched_terms"])
                decision = filtered["glossary_decisions"]["Health"]
                self.assertEqual(("reference", "insufficient_sense_evidence"),
                                 (decision.level, decision.reason))
                self.assertEqual({"domain": "word_of_power", "forbidden": ["\u5065\u5eb7"]},
                                 decision.meta)
                self.assertIn(_BACKGROUND_REFERENCE_HEALTH, filtered["glossary_context"])
                self.assertNotIn(_FORBIDDEN_TRANSLATION_LABEL, filtered["glossary_context"])

    def test_debug_preview_uses_record_context(self):
        translator = _translator([])
        debug = translator.get_rag_debug_info("Health", context_hint={"record_type": "WEAP", "field_type": "FULL"})
        self.assertEqual({}, debug["matched_terms"])
        self.assertEqual({"level": "excluded", "reason": "incompatible_domain"},
                         debug["glossary_decisions"]["Health"])
        self.assertEqual("", debug["glossary_context"])
        self.assertNotIn("Damage Health", debug["user_prompt"])
        self.assertTrue(debug["search_results"])

    def test_batch_uses_filtered_terms_without_fallback(self):
        response = json.dumps({"translations": [
            {"id": 0, "translation": "\u5065\u5eb7"},
            {"id": 1, "translation": "\u6062\u590d\u5065\u5eb7"},
        ]})
        translator = _translator([response])
        result = translator.translate_batch_texts(
            ["Health", "Restore Health"], max_retries=0, return_debug_info=True,
            context_hints=[{"text_kind": "ui"}, {"text_kind": "ui"}])
        self.assertEqual(["\u5065\u5eb7", "\u6062\u590d\u5065\u5eb7"], [item[0] for item in result])
        exact, embedded = [item[1] for item in result]
        self.assertEqual({"level": "reference", "reason": "exact_example"},
                         exact["glossary_decisions"]["Health"])
        self.assertEqual({}, exact["required_terms"])
        self.assertIn(_EXACT_EXAMPLE_HEALTH, exact["glossary_context"])
        self.assertEqual({"level": "excluded", "reason": "incompatible_domain"},
                         embedded["glossary_decisions"]["Health"])
        self.assertEqual({"level": "excluded", "reason": "related_to_incompatible_term"},
                         embedded["glossary_decisions"]["Damage Health"])
        self.assertEqual({}, embedded["matched_terms"])
        self.assertEqual("", embedded["glossary_context"])
        self.assertEqual(1, len(translator.llm_client.messages_seen))

    def test_batch_fallback_preserves_per_item_glossary_applicability(self):
        translator = _translator([
            '{"translations":[]}',
            '{"translation":"\\u5065\\u5eb7"}',
            '{"translation":"\\u6062\\u590d\\u5065\\u5eb7"}',
        ])
        results = translator.translate_batch_texts(
            ["Health", "Restore Health"], max_retries=0, return_debug_info=True,
            context_hints=[{"text_kind": "ui"}, {"text_kind": "ui"}])
        self.assertEqual(["\u5065\u5eb7", "\u6062\u590d\u5065\u5eb7"], [item[0] for item in results])
        self.assertEqual(3, len(translator.llm_client.messages_seen))
        exact, embedded = [item[1] for item in results]
        self.assertEqual("reference", exact["glossary_decisions"]["Health"]["level"])
        self.assertIn(_EXACT_EXAMPLE_HEALTH, translator.llm_client.messages_seen[1][-1]["content"])
        self.assertEqual("excluded", embedded["glossary_decisions"]["Health"]["level"])
        self.assertNotIn("Health ->", translator.llm_client.messages_seen[2][-1]["content"])
        self.assertNotIn("Damage Health", translator.llm_client.messages_seen[2][-1]["content"])

    def test_full_entry_filters_glossary_before_single_request_and_qc(self):
        translator = _translator([
            json.dumps({"translation": "\u5065\u5eb7\n\u6062\u590d\u5065\u5eb7"}),
        ], {("general", "long_text_chunk_threshold_chars"): 10})
        source = "Health\nRestore Health"
        with mock.patch.object(translator._text_analyzer, "chunk_text") as chunk_text:
            result, debug = translator.translate_text(
                source, max_retries=0, return_debug_info=True,
                context_hint={"text_kind": "ui"})
        chunk_text.assert_not_called()
        self.assertEqual("\u5065\u5eb7\n\u6062\u590d\u5065\u5eb7", result)
        self.assertEqual({}, debug["matched_terms"])
        self.assertEqual(1, len(translator.llm_client.messages_seen))
        self.assertTrue(all("Damage Health" not in messages[-1]["content"]
                            for messages in translator.llm_client.messages_seen))

    def test_new_rag_policy_settings_change_fingerprint_and_cache_namespace(self):
        for key, original, changed in [
            ("glossary_domain_filter_enabled", True, False),
            ("short_text_glossary_max_chars", 1200, 300),
        ]:
            with self.subTest(key=key):
                translator = _translator([], {("rag", key): original})
                config = translator.rag_engine.config
                before = translator._translation_policy_fingerprint(True)
                cache_key = translator._translation_context_key("Health", use_rag=True)
                translator._translation_cache.put("Health", "default", "zh", "\u65e7", context_key=cache_key)
                config.values[("rag", key)] = changed
                self.assertNotEqual(before, translator._translation_policy_fingerprint(True))
                new_key = translator._translation_context_key("Health", use_rag=True)
                self.assertIsNone(translator._translation_cache.get("Health", "default", "zh", context_key=new_key))


if __name__ == "__main__":
    unittest.main()
