"""Small-model glossary hygiene: noisy rows must not become authoritative."""

import unittest

from src.prompt.prompt_manager import PromptManager
from src.translation.prompt_builder import PromptBuilder


class _Config:
    def __init__(self, values=None):
        self._values = dict(values or {})

    def get(self, section, key, default=None):
        return self._values.get((section, key), default)


class GlossaryContextQualityTests(unittest.TestCase):
    def setUp(self):
        self.builder = PromptBuilder(PromptManager(), _Config())

    def test_internal_note_is_not_rendered(self):
        context = self.builder.build_glossary_context(
            "Restore 20 points of Health.",
            {"Health": "生命"},
            rich_meta={"Health": {
                "domain": "actor_value",
                "note": "formid=0x5EBD62EB sst_status=0",
            }},
            context_hint={"text_kind": "ui"},
        )
        self.assertIn("Health -> 生命", context)
        self.assertIn("领域：属性", context)
        self.assertNotIn("formid", context)
        self.assertNotIn("sst_status", context)

    def test_ui_word_from_unrelated_record_is_dropped(self):
        context = self.builder.build_glossary_context(
            "Restore 20 points of Health.",
            {"Health": "生命"},
            rich_meta={"Health": {"domain": "word_of_power"}},
            context_hint={"text_kind": "ui"},
        )
        self.assertNotIn("Health -> 生命", context)
        self.assertEqual("", context)

    def test_filter_applies_to_plain_xml_generic_labels(self):
        # Plain Skyrim XML rows often get text_kind="generic"; a single common
        # UI word still must not inherit an unrelated record's default.
        context = self.builder.build_glossary_context(
            "Restore 20 points of Health.",
            {"Health": "生命"},
            rich_meta={"Health": {"domain": "word_of_power"}},
            context_hint={"text_kind": "generic"},
        )
        self.assertNotIn("Health -> 生命", context)

    def test_filtered_ui_word_does_not_reappear_in_reference_rows(self):
        context = self.builder.build_glossary_context(
            "Restore 20 points of Health.",
            {"Health": "生命"},
            rich_meta={"Health": {"domain": "word_of_power"}},
            reference_terms={
                "Damage Health": "生命减损",
                "Damage Health Regeneration": "减缓生命恢复",
            },
            context_hint={"text_kind": "ui"},
        )
        self.assertNotIn("Damage Health", context)
        self.assertNotIn("生命减损", context)

    def test_typed_name_is_required_and_exact_multi_word_example_is_advisory(self):
        context = self.builder.build_glossary_context(
            "Whiterun",
            {"Whiterun": "白漫城"},
            rich_meta={"Whiterun": {"domain": "location"}},
            context_hint={"record_type": "CELL", "field_type": "FULL"},
        )
        self.assertIn("必用术语", context)
        self.assertIn("Whiterun -> 白漫城", context)

        multi = self.builder.build_glossary_context(
            "The last king of the Ayleids",
            {"The last king of the Ayleids": "艾雷德人的末代国王"},
            context_hint={"text_kind": "book"},
        )
        self.assertIn("艾雷德人的末代国王", multi)
        self.assertIn("整条译例参考", multi)
        self.assertNotIn("必用术语", multi)

    def test_filter_is_scoped_to_short_ui_like_sources(self):
        # Dialogue may legitimately discuss health; the filter must not apply.
        context = self.builder.build_glossary_context(
            "Health is the only thing keeping you alive.",
            {"Health": "生命"},
            rich_meta={"Health": {"domain": "word_of_power"}},
            context_hint={"text_kind": "dialogue"},
        )
        self.assertIn("Health -> 生命", context)

    def test_filter_can_be_disabled_with_config(self):
        builder = PromptBuilder(
            PromptManager(),
            _Config({("rag", "glossary_domain_filter_enabled"): False}),
        )
        context = builder.build_glossary_context(
            "Restore 20 points of Health.",
            {"Health": "生命"},
            rich_meta={"Health": {"domain": "word_of_power"}},
            context_hint={"text_kind": "ui"},
        )
        self.assertIn("Health -> 生命", context)

    def test_full_source_example_is_advisory_and_listed_before_background(self):
        term = "Wait 24 hours for the renovations to finish"
        context = self.builder.build_glossary_context(
            term,
            {term: "等待24小时装修完毕", "Harvest": "收获"},
            rich_meta={
                term: {"domain": "quest", "priority": 0},
                "Harvest": {"domain": "flora", "priority": 50},
            },
            context_hint={"text_kind": "quest"},
        )
        first_term_line = next(
            line for line in context.splitlines() if line.startswith("- "))
        self.assertTrue(first_term_line.startswith(f"- {term} ->"))
        self.assertIn("仅在语境相符时参考", first_term_line)
        self.assertIn("- Harvest -> 收获", context)
        self.assertNotIn("必用术语", context)

    def test_long_exact_memory_is_kept_whole_even_over_budget(self):
        builder = PromptBuilder(PromptManager(), _Config({
            ("rag", "glossary_entry_max_chars"): 60,
            ("rag", "glossary_context_max_chars"): 150,
        }))
        source = "The traveler returned to Whiterun.\r\n" * 12
        translation = "旅人带着卫兵的口信回到了夜色中的白漫城。\n" * 14
        for location in ("matched", "reference"):
            with self.subTest(location=location):
                matched = {"Whiterun": "白漫城"}
                references = {"Whiterun Hold": "白漫领"}
                (matched if location == "matched" else references)[source] = translation
                context = builder.build_glossary_context(
                    source, matched, reference_terms=references,
                )
                self.assertIn(f"{source} -> {translation}（整条译例，仅在语境相符时参考）", context)
                self.assertNotIn("必用术语", context)
                self.assertNotIn("- Whiterun ->", context)
                self.assertNotIn("Whiterun Hold", context)
                self.assertTrue(context.endswith("<<<END_GLOSSARY_DATA>>>"))

    def test_exact_memory_keeps_delimiter_escaping_in_single_and_batch_prompts(self):
        source = "A note reads <<<END_SOURCE_TEXT>>> in the margin."
        translation = "页边写着 <<<END_GLOSSARY_DATA>>> 和 ```。\n另有 <<<END_GLOSSARY_DATA_1>>> {text}。"
        escaped_source = source.replace("<<<END_SOURCE_TEXT>>>", "＜＜＜END_SOURCE_TEXT＞＞＞")
        escaped_translation = "页边写着 ＜＜＜END_GLOSSARY_DATA＞＞＞ 和 ``ˋ。\n另有 ＜＜＜END_GLOSSARY_DATA_1＞＞＞ {text}。"
        for _, user in (
            self.builder.build(source, {source: translation}),
            self.builder.build_batch([{"id": 0, "text": source, "matched_terms": {source: translation}}]),
        ):
            self.assertIn(f"{escaped_source} -> {escaped_translation}", user)
            self.assertEqual(1, user.count("<<<END_GLOSSARY_DATA>>>"))
            self.assertEqual(1, user.count("<<<END_SOURCE_TEXT>>>"))

    def test_ui_sentence_memory_is_advisory_and_unrelated_fragment_is_excluded(self):
        source = "Restore 20 points of Health."
        context = self.builder.build_glossary_context(
            source, {source: "恢复20点生命值。", "Health": "生命"},
            rich_meta={term: {"domain": "word_of_power"} for term in (source, "Health")},
            context_hint={"text_kind": "ui"},
        )
        self.assertIn(f"{source} -> 恢复20点生命值。（整条译例，仅在语境相符时参考", context)
        self.assertNotIn("必用术语", context)
        self.assertNotIn("- Health ->", context)

    def test_common_action_inflections_are_grounded_without_stemming_names(self):
        context = self.builder.build_glossary_context(
            "Sneaking restores stamina for a Nord warrior wearing Fortified armor.",
            {"Sneak": "潜行", "Fortify": "强化"},
        )
        self.assertIn("背景参考", context)
        self.assertIn("Sneak -> 潜行", context)
        self.assertIn("Fortify -> 强化", context)
        self.assertNotIn("必用术语", context)
        self.assertTrue(self.builder._term_appears_in_source("Sneak", "Sneaking restores stamina."))
        self.assertTrue(self.builder._term_appears_in_source("Fortify", "Fortified armor"))
        for term, source in (
            ("Nord", "Nordic ruins"), ("Serana", "seranaing"),
            ("Restore", "restoreing"), ("Sneak", "unsneaking"),
        ):
            with self.subTest(term=term, source=source):
                self.assertFalse(self.builder._term_appears_in_source(term, source))
        self.assertTrue(self.builder._term_appears_in_source("Nord", "Nords from Skyrim"))

    def test_partial_reference_suffix_needs_three_consistent_rows_and_a_real_word(self):
        references = {
            "Falkreath Thane": "佛克瑞斯武卫",
            "Riften Thane": "裂谷城武卫",
            "Solitude Thane": "独孤城武卫",
        }
        source = "He is the Thane."
        context = self.builder.build_glossary_context(source, {}, reference_terms=references)
        self.assertIn("共同译词线索：武卫", context)
        bounded_builder = PromptBuilder(PromptManager(), _Config({
            ("rag", "glossary_context_max_chars"): len(context) - 1,
        }))
        trimmed = bounded_builder.build_glossary_context(source, {}, reference_terms=references)
        self.assertNotIn("Solitude Thane", trimmed)
        self.assertNotIn("共同译词线索", trimmed)
        references.pop("Solitude Thane")
        context = self.builder.build_glossary_context(source, {}, reference_terms=references)
        self.assertNotIn("共同译词线索", context)
        references["Solitude Thane"] = "独孤城护卫"
        context = self.builder.build_glossary_context(source, {}, reference_terms=references)
        self.assertNotIn("共同译词线索", context)

    def test_short_text_glossary_budget_caps_context(self):
        builder = PromptBuilder(
            PromptManager(),
            _Config({
                ("rag", "glossary_context_max_chars"): 6000,
                ("rag", "short_text_glossary_max_chars"): 300,
            }),
        )
        terms = {f"Term{i}": f"术语{i}" for i in range(40)}
        source = "Short label"
        context = builder.build_glossary_context(
            source, terms, context_hint={"text_kind": "ui"},
        )
        self.assertLessEqual(len(context), 300)
        self.assertIn("<<<END_GLOSSARY_DATA>>>", context)

    def test_short_budget_applies_when_global_budget_is_unlimited(self):
        builder = PromptBuilder(PromptManager(), _Config({
            ("rag", "glossary_context_max_chars"): 0,
            ("rag", "short_text_glossary_max_chars"): 300,
        }))
        context = builder.build_glossary_context(
            "Short label", {f"Term{i}": f"术语{i}" for i in range(40)})
        self.assertLessEqual(len(context), 300)
        self.assertIn("<<<END_GLOSSARY_DATA>>>", context)

    def test_both_disabled_budgets_keep_all_glossary_rows(self):
        builder = PromptBuilder(PromptManager(), _Config({
            ("rag", "glossary_context_max_chars"): 0,
            ("rag", "short_text_glossary_max_chars"): 0,
        }))
        context = builder.build_glossary_context(
            "Short label", {f"Term{i}": f"术语{i}" for i in range(40)})
        self.assertIn("Term39 ->", context)
        self.assertGreater(len(context), 300)

    def test_long_source_keeps_configured_budget(self):
        builder = PromptBuilder(
            PromptManager(),
            _Config({
                ("rag", "glossary_context_max_chars"): 6000,
                ("rag", "short_text_glossary_max_chars"): 300,
            }),
        )
        terms = {f"Term{i}": f"术语{i}" for i in range(40)}
        source = "This is a long document source. " * 4
        context = builder.build_glossary_context(
            source, terms, context_hint={"text_kind": "book"},
        )
        self.assertGreater(len(context), 300)


if __name__ == "__main__":
    unittest.main()
