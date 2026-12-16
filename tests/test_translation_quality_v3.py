"""Third-round translation-quality regression tests (Q-02/43/45/46/48, R-30/34/40, Q-51..56)."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.cache.lru_cache import LRUCache
from src.cache.translation_cache import TranslationCache
from src.config.manager import ConfigManager
from src.llm.client import LLMClient, ResponseTruncatedError
from src.prompt.prompt_manager import PromptManager
from src.rag.engine import RAGEngine
from src.rag.glossary_manager import GlossaryManager
from src.rag.keyword_extractor import KeywordExtractor
from src.rag.search import RAGSearcher
from src.translation.prompt_builder import PromptBuilder
from src.translation.quality_checker import QualityChecker
from src.translation.text_analyzer import TextAnalyzer
from src.translation.translator import Translator


ROOT = Path(__file__).resolve().parents[1]


class _FakeConfig:
    def __init__(self, values=None, base_dir=""):
        self._values = dict(values or {})
        self._temp_dir = tempfile.TemporaryDirectory(prefix="dsh_v3_") if not base_dir else None
        self._base_dir = base_dir or self._temp_dir.name
        self.config_path = str(Path(self._base_dir) / "config.json")

    def get(self, section, key, default=None):
        return self._values.get((section, key), default)

    def resolve_path(self, path, kind=None):
        return self._base_dir or "."


class _FakeRAG:
    def __init__(self, config, glossary=None, keywords=None, terms=None,
                 rich_meta=None, search_debug=None):
        self.config = config
        self.glossary = dict(glossary or {})
        self.keywords = list(keywords or [])
        self.terms = dict(terms or {})
        self.rich_meta = dict(rich_meta or {})
        self.search_debug = list(search_debug or [])
        self.extract_calls = 0
        self.search_calls = []

    def get_glossary_fingerprint(self):
        return "fake-glossary"

    def extract_keywords(self, text, log_callback=None, return_debug=True):
        self.extract_calls += 1
        return list(self.keywords), {"result_source": "fake"}

    def search_terms(self, keywords, threshold=None, log_callback=None,
                     source_text="", return_debug=True):
        self.search_calls.append(list(keywords))
        return dict(self.terms), list(self.search_debug)

    def search_local_terms(self, *args, **kwargs):
        return self.search_terms(*args, **kwargs)

    def get_rich_meta(self, term):
        return dict(self.rich_meta.get(term, {}))


class _LocalExtractionRAG(_FakeRAG):
    """Use production local extraction/search without API or vector storage."""

    def __init__(self, config, glossary):
        super().__init__(config, glossary=glossary)
        manager = object.__new__(GlossaryManager)
        manager.config = config
        manager.glossary = self.glossary
        manager.rebuild_lookup()
        self._keyword_extractor = KeywordExtractor(None, PromptManager(), config, manager)
        self._searcher = RAGSearcher(
            SimpleNamespace(terms=[], vectors=None), manager, config, None)
        self.local_calls = []

    def extract_local_keywords(self, text, log_callback=None, return_debug=False):
        self.local_calls.append(text)
        return RAGEngine.extract_local_keywords(
            self, text, log_callback=log_callback, return_debug=return_debug)

    def search_terms(self, keywords, threshold=None, log_callback=None,
                     source_text="", return_debug=True):
        self.search_calls.append(list(keywords))
        return self._searcher.search(
            keywords, source_text=source_text, threshold=threshold,
            return_debug=return_debug, log_callback=log_callback)


class _ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages_seen = []

    def chat_completion(self, messages, log_callback=None):
        self.messages_seen.append([dict(message) for message in messages])
        index = min(self.calls, len(self.responses) - 1)
        value = self.responses[index]
        self.calls += 1
        if isinstance(value, Exception):
            raise value
        return value


def _make_translator(llm, rag=None, config=None):
    return Translator(llm, rag or _FakeRAG(config or _FakeConfig()))


class PlainTranslationRuntimeTests(unittest.TestCase):
    SOURCE = (
        "Peachy is a visual metaphor for rounded shape and softness, "
        "usually attractive rather than enormous."
    )
    BAD = "Peachy（桃子般的）是一种视觉隐喻，指浑圆的形状和柔软的质感，通常指诱人可爱，而非硕大。"
    GOOD = "桃子般的是一种视觉比喻，形容浑圆柔软，通常强调讨人喜欢，而非硕大。"

    def test_added_gloss_retries_in_both_prompt_modes(self):
        for style in ("default", "nsfw"):
            with self.subTest(style=style):
                llm = _ScriptedLLM([json.dumps({"translation": text})
                                    for text in (self.BAD, self.GOOD)])
                translator = _make_translator(llm, config=_FakeConfig({
                    ("general", "prompt_style"): style,
                }))
                translation, debug = translator.translate_text(
                    self.SOURCE, use_rag=False, max_retries=1, return_debug_info=True)
                self.assertEqual(self.GOOD, translation)
                self.assertEqual(2, llm.calls)
                self.assertEqual([False, True], [a["accepted"] for a in debug["translation_attempts"]])
                self.assertEqual("failed", debug["translation_attempts"][0]["result_status"])
                self.assertIn("Peachy", debug["translation_attempts"][0]["result_details"])
                retry = llm.messages_seen[-1][-1]["content"]
                self.assertIn("双语", retry)
                self.assertIn("保留源文原有解释", retry)
                self.assertIn("added_bilingual_gloss", retry)
                self.assertEqual(1, translator._translation_cache.size())

    def test_commentary_exhaustion_fails_without_caching(self):
        for bad in (self.BAD, self.GOOD + "译者注：这里采用了意译。"):
            with self.subTest(bad=bad):
                llm = _ScriptedLLM([json.dumps({"translation": bad})])
                translator = _make_translator(llm)
                with self.assertRaisesRegex(RuntimeError, "added_"):
                    translator.translate_text(self.SOURCE, use_rag=False, max_retries=1)
                self.assertEqual(2, llm.calls)
                self.assertEqual(0, translator._translation_cache.size())

    def test_cache_hit_with_added_gloss_is_retranslated(self):
        llm = _ScriptedLLM([json.dumps({"translation": self.GOOD})])
        translator = _make_translator(llm)
        translator.translate_text(self.SOURCE, use_rag=False, max_retries=0)
        context = translator._with_resolved_whitespace_policy(self.SOURCE)
        key = translator._translation_context_key(self.SOURCE, context_hint=context, use_rag=False)
        translator._translation_cache.put(self.SOURCE, "default", "zh", self.BAD, context_key=key)
        self.assertEqual(self.BAD, translator._translation_cache.get(
            self.SOURCE, "default", "zh", context_key=key))
        result = translator.translate_text(self.SOURCE, use_rag=False, max_retries=0)
        self.assertEqual(self.GOOD, result)
        self.assertEqual(2, llm.calls)

    def test_batch_retries_only_item_with_added_gloss(self):
        llm = _ScriptedLLM([
            json.dumps({"translations": [
                {"id": 0, "translation": "去见Serana（瑟拉娜）。"},
                {"id": 1, "translation": "在这里等着。"},
            ]}),
            json.dumps({"translation": "去见瑟拉娜。"}),
        ])
        translator = _make_translator(llm)
        result = translator.translate_batch_texts(
            ["Meet Serana.", "Wait here."], use_rag=False, max_retries=0)
        self.assertEqual(["去见瑟拉娜。", "在这里等着。"], result)
        self.assertEqual(2, llm.calls)
        self.assertEqual(2, translator._translation_cache.size())


class GlossaryAnchorRuntimeTests(unittest.TestCase):
    SOURCE = "The Alik'r are outside. I cannot sleep."

    def _translator(self, *translations):
        llm = _ScriptedLLM([json.dumps({"translation": text}) for text in translations])
        terms = {"Alik'r": "阿里克'尔", "Sleep": "睡觉"}
        rag = _FakeRAG(_FakeConfig(), glossary=terms, terms=terms,
                       rich_meta={"Alik'r": {"domain": "faction"}})
        return _make_translator(llm, rag=rag)

    def test_correct_apostrophized_name_is_accepted_without_retry(self):
        translation = "阿里克'尔人还在外面，我根本无法入眠。"
        translator = self._translator(translation)
        result, debug = translator.translate_text(
            self.SOURCE, use_rag=True, max_retries=2, return_debug_info=True)
        self.assertEqual(translation, result)
        self.assertEqual({"Alik'r": "阿里克'尔"}, debug["required_terms"])
        self.assertEqual(1, translator.llm_client.calls)

    def test_missing_anchor_retries_and_accepts_corrected_translation(self):
        expected = "阿里克'尔人在外面，我根本无法入眠。"
        translator = self._translator("人还在外面，我根本无法入眠。", expected)
        translation, debug = translator.translate_text(
            self.SOURCE, use_rag=True, max_retries=2, return_debug_info=True)
        self.assertEqual(expected, translation)
        self.assertEqual("success", debug["result_status"])
        self.assertEqual(2, translator.llm_client.calls)
        self.assertEqual(2, len(debug["translation_attempts"]))
        self.assertEqual("failed", debug["translation_attempts"][0]["result_status"])
        retry = translator.llm_client.messages_seen[-1][-1]["content"]
        self.assertIn("glossary_required_missing", retry)
        self.assertEqual(1, translator._translation_cache.size())

    def test_missing_anchor_exhaustion_fails_and_does_not_cache(self):
        translator = self._translator("人还在外面，我根本无法入眠。")
        with self.assertRaisesRegex(RuntimeError, "glossary_required_missing"):
            translator.translate_text(self.SOURCE, use_rag=True, max_retries=0)
        self.assertEqual(1, translator.llm_client.calls)
        self.assertEqual(0, translator._translation_cache.size())

    def test_context_dependent_glossary_hits_do_not_reject_reported_sentences(self):
        cases = (
            ("She was intelligent, fast, confident, and completely comfortable "
             "with the subject. She did not hide behind unnecessary terminology.",
             "她聪明、敏捷、自信，对这个主题驾轻就熟。她没有用不必要的术语遮掩。",
             {"Comfortable": "适宜", "Hide": "皮制"}),
            ("I want one of those rides where the sound becomes impossible to hide. "
             "My ass hitting you. The bed answering beneath us.",
             "我想要那种让声音无法隐藏的性爱。我的臀部撞击着你，床在身下回应。",
             {"Hide": "皮制"}),
            ("That does not mean I dislike slow sex.",
             "这并不意味着我不喜欢慢节奏的性爱。", {"Sex": "性别", "Slow": "减速"}),
            ("How stable you are when carrying weight.",
             "负重时你有多稳。", {"Stable": "马厩", "Weight": "重量"}),
            ("But unlike many monster stories, the central reputation remains "
             "remarkably stable across regions.",
             "但和许多怪物传说不同，它的核心名声在各地都出奇地一致。",
             {"Stable": "马厩", "Remains": "残骸"}),
            ("After we had already had sex several times.",
             "在我们已经发生过好几次性关系之后。", {"Sex": "性别", "Time": "时间"}),
        )
        for source, translation, terms in cases:
            with self.subTest(source=source):
                llm = _ScriptedLLM([json.dumps({"translation": translation})])
                rag = _FakeRAG(_FakeConfig(), glossary=terms, terms=terms)
                translator = _make_translator(llm, rag=rag)
                result, debug = translator.translate_text(
                    source, use_rag=True, max_retries=2, return_debug_info=True)
                self.assertEqual(translation, result)
                self.assertEqual(1, llm.calls)
                self.assertEqual({}, debug["required_terms"])
                defaults, _, references = debug["glossary_context"].partition("背景参考")
                for term in terms.keys() & {"Comfortable", "Hide", "Stable", "Remains", "Sex", "Slow"}:
                    line = f"{term} -> {terms[term]}"
                    self.assertNotIn(line, defaults)
                    self.assertIn(line, references)


class FullEntryTranslationTests(unittest.TestCase):
    def test_long_book_retry_sends_candidate_once_with_original_format_sentinels(self):
        source = (
            '<p align="center"><font size=\'28\'>Read this book.</font></p>'
            '\n\n[pagebreak]\n\n'
        ) * 120
        shell = TextAnalyzer().build_protected_format_shell(source)
        protected_translation = shell.protected_text.replace("Read this book.", "阅读这本书。")
        expected = source.replace("Read this book.", "阅读这本书。")
        llm = _ScriptedLLM([
            json.dumps({"translation": shell.protected_text}),
            json.dumps({"translation": protected_translation}),
        ])
        translator = _make_translator(llm)
        result, debug = translator.translate_text(
            source, use_rag=False, max_retries=1, return_debug_info=True)
        self.assertEqual(expected, result)
        self.assertEqual(2, llm.calls)
        retry_messages = llm.messages_seen[1]
        self.assertEqual(["system", "user", "assistant", "user"],
                         [message["role"] for message in retry_messages])
        self.assertEqual(shell.protected_text, retry_messages[-2]["content"])
        self.assertNotIn("<font", retry_messages[-2]["content"])
        self.assertNotIn("<<<PREVIOUS_TRANSLATION>>>", retry_messages[-1]["content"])
        self.assertNotIn(shell.protected_text, retry_messages[-1]["content"])
        self.assertIn("<<<QUALITY_EVIDENCE>>>", retry_messages[-1]["content"])
        self.assertEqual([False, True], [a["accepted"] for a in debug["translation_attempts"]])
        self.assertEqual("success", debug["result_status"])
        self.assertEqual(1, translator._translation_cache.size())

    def test_truncated_response_fails_once_without_split_retry_or_cache(self):
        for source in (
            "The ancient gate is sealed by a powerful ward.",
            "The old nord ruin hides a secret. " * 400,
        ):
            for debug_enabled in (False, True):
                with self.subTest(length=len(source), debug=debug_enabled):
                    truncated = ResponseTruncatedError(
                        "length", model="test", content='{"translation":"unfinished')
                    llm = _ScriptedLLM([truncated, '{"translation":"should not run"}'])
                    translator = _make_translator(llm)
                    logs = []
                    with self.assertRaises(ResponseTruncatedError) as caught:
                        translator.translate_text(
                            source, use_rag=False, max_retries=3,
                            return_debug_info=debug_enabled, log_callback=logs.append)
                    self.assertIs(truncated, caught.exception)
                    self.assertEqual(1, llm.calls)
                    self.assertEqual(0, translator._translation_cache.size())
                    self.assertIn("No partial result was saved", str(caught.exception))
                    self.assertTrue(any("incomplete" in line for line in logs))
                    if debug_enabled:
                        debug = caught.exception.debug_info
                        self.assertEqual("failed", debug["result_status"])
                        self.assertEqual(truncated.content, debug["truncated_response"])
                        self.assertTrue(debug["translation_attempts"][0]["truncated"])
                        self.assertFalse(debug["translation_attempts"][0]["accepted"])
                        self.assertNotIn("truncation_split", debug)

    def test_legacy_chunk_configuration_cannot_limit_or_split_a_large_entry(self):
        source = ("The old nord ruin hides a secret. " * 3200).strip()
        expected = "古老的诺德遗迹隐藏着一个秘密。" * 3200
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                config = _FakeConfig({
                    ("general", "long_text_chunking_enabled"): enabled,
                    ("general", "long_text_chunk_threshold_chars"): 10,
                    ("general", "long_text_chunk_target_chars"): 5,
                })
                llm = _ScriptedLLM([json.dumps({"translation": expected})])
                translator = _make_translator(llm, config=config)
                result = translator.translate_text(source, use_rag=False, max_retries=0)
                self.assertEqual(expected, result)
                self.assertEqual(1, llm.calls)
                self.assertIn(source, llm.messages_seen[0][1]["content"])

    def test_failed_batch_fallback_never_returns_the_source_as_a_translation(self):
        for debug_enabled in (False, True):
            with self.subTest(debug=debug_enabled):
                llm = _ScriptedLLM([RuntimeError("provider unavailable")])
                translator = _make_translator(llm)
                translator.can_batch_translate = lambda *args, **kwargs: False
                if debug_enabled:
                    results = translator.translate_batch_texts(
                        ["First line", "Second line"], use_rag=False,
                        max_retries=0, return_debug_info=True)
                    for translation, debug in results:
                        self.assertEqual("", translation)
                        self.assertEqual("failed", debug["result_status"])
                        self.assertIn("provider unavailable", debug["error"])
                else:
                    with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                        translator.translate_batch_texts(
                            ["First line", "Second line"], use_rag=False,
                            max_retries=0)
                self.assertEqual(0, translator._translation_cache.size())


class ScriptGateTests(unittest.TestCase):
    def setUp(self):
        self.checker = QualityChecker()

    def _errors(self, source, translation, target_lang):
        return [
            issue for issue in self.checker.check(
                source, translation, target_lang=target_lang)
            if issue.severity == "error"
        ]

    def test_russian_target_without_cyrillic_is_wrong_script(self):
        source = "The ancient gate is sealed by a powerful ward."
        errors = self._errors(source, "古老的石门被强大的结界封印。", "ru")
        self.assertTrue(any(i.rule_id == "wrong_script" for i in errors), errors)

    def test_russian_target_with_cyrillic_passes(self):
        source = "The ancient gate is sealed by a powerful ward."
        errors = self._errors(
            source, "Древние врата запечатаны мощной защитой.", "ru")
        self.assertFalse(any(i.rule_id == "wrong_script" for i in errors), errors)

    def test_latin_target_without_latin_is_wrong_script(self):
        source = "古老的石门被强大的结界封印。"
        errors = self._errors(source, "古老的石门被强大的结界封印着。", "fr")
        self.assertTrue(any(i.rule_id == "wrong_script" for i in errors), errors)

    def test_short_cjk_ui_label_does_not_trigger_wrong_script(self):
        errors = self._errors("古老的石门", "古门", "en")
        self.assertFalse(any(i.rule_id == "wrong_script" for i in errors), errors)

    def test_wrong_script_is_blocking_and_not_cacheable(self):
        translator = object.__new__(Translator)
        translator._text_analyzer = TextAnalyzer()
        issues = self.checker.check(
            "The ancient gate is sealed by a powerful ward.",
            "古老的石门被强大的结界封印。",
            target_lang="ru",
        )
        self.assertTrue(translator._has_untranslated_error(issues))
        self.assertFalse(translator._should_cache_translation(
            "The ancient gate is sealed by a powerful ward.",
            "古老的石门被强大的结界封印。",
            issues,
        ))


class PromptContextTests(unittest.TestCase):
    def setUp(self):
        self.builder = PromptBuilder(PromptManager(), _FakeConfig())

    def test_chunk_header_reports_index_and_total(self):
        _system, user = self.builder.build(
            "A long text slice.",
            {},
            chunk_index=2,
            chunk_total=3,
        )
        self.assertIn("第 2/3 段", user)
        self.assertIn("仅译本段", user)

    def test_single_chunk_has_no_chunk_header(self):
        _system, user = self.builder.build(
            "A long text slice.",
            {},
            chunk_index=1,
            chunk_total=1,
        )
        self.assertNotIn("仅译本段", user)

    def test_edge_whitespace_is_restored_from_source(self):
        llm = _ScriptedLLM(['{"translation":"开锁"}'])
        translator = _make_translator(llm)

        result = translator.translate_text(
            " Lockpicking ", use_rag=False, max_retries=0)

        self.assertEqual(" 开锁 ", result)

    def test_book_journal_edid_maps_to_journal_letter(self):
        profile = self.builder.resolve_style_profile(
            "default",
            {"record_type": "BOOK", "field_type": "TEXT",
             "entry_id": "Book2JournalOfTheNerevarine"},
        )
        self.assertEqual("journal_letter", profile.profile_id)
        self.assertTrue(any("日记、书信" in rule for rule in profile.rules))

    def test_book_without_journal_marker_stays_lore_book(self):
        profile = self.builder.resolve_style_profile(
            "default",
            {"record_type": "BOOK", "field_type": "TEXT",
             "entry_id": "Book3HistoryOfSkyrim"},
        )
        self.assertEqual("lore_book", profile.profile_id)

    def test_previous_source_is_injected_into_dialogue_user_message(self):
        _system, user = self.builder.build(
            "Hello, traveler.",
            {},
            context_hint={"text_kind": "dialogue"},
            previous_source="Who goes there?",
        )
        self.assertIn("上一句原文", user)
        self.assertIn("不要翻译它", user)
        self.assertIn("<<<PREVIOUS_SOURCE>>>", user)
        self.assertIn("Who goes there?", user)

    def test_previous_source_is_not_injected_for_documents(self):
        _system, user = self.builder.build(
            "A chronicle line.",
            {},
            context_hint={"text_kind": "document"},
            previous_source="Who goes there?",
        )
        self.assertNotIn("<<<PREVIOUS_SOURCE>>>", user)

    def test_style_header_has_no_profile_id(self):
        system, _user = self.builder.build(
            "Speak, traveler.",
            {},
            context_hint={"record_type": "DIAL"},
        )
        self.assertIn("文本类型与文体上下文（不与原文证据冲突时采用）", system)
        self.assertNotIn("（dialogue，", system)

    def test_system_prompt_has_q48_hard_constraints(self):
        prompt = "\n".join(
            PromptManager().get("translator.system_prompts.default", []))
        for token in (
            "≤8字", "≤10字", "×1.4", "全角标点", "省略号用……",
            "ASCII 双引号", "\\n", "反翻译腔", "示例：{",
        ):
            with self.subTest(token=token):
                self.assertIn(token, prompt)
        self.assertIn("中文表达", prompt)


class PreviousSourceWiringTests(unittest.TestCase):
    def setUp(self):
        self.llm = _ScriptedLLM(['{"translation":"你好，旅行者。"}'])
        self.translator = _make_translator(self.llm)

    def test_explicit_previous_source_reaches_prompt(self):
        self.translator.translate_text(
            "Hello, traveler.",
            use_rag=False,
            max_retries=0,
            context_hint={"text_kind": "dialogue"},
            previous_source="Who goes there?",
        )
        user_content = self.llm.messages_seen[0][-1]["content"]
        self.assertIn("Who goes there?", user_content)
        self.assertIn("<<<PREVIOUS_SOURCE>>>", user_content)

    def test_context_hint_previous_source_is_used_as_fallback(self):
        self.translator.translate_text(
            "Hello, traveler.",
            use_rag=False,
            max_retries=0,
            context_hint={
                "text_kind": "dialogue",
                "previous_source": "You there, halt!",
            },
        )
        user_content = self.llm.messages_seen[0][-1]["content"]
        self.assertIn("You there, halt!", user_content)

    def test_explicit_previous_source_wins_over_context_hint(self):
        self.translator.translate_text(
            "Hello, traveler.",
            use_rag=False,
            max_retries=0,
            context_hint={"text_kind": "dialogue",
                          "previous_source": "context line"},
            previous_source="argument line",
        )
        user_content = self.llm.messages_seen[0][-1]["content"]
        self.assertIn("argument line", user_content)
        self.assertNotIn("context line", user_content)

    def test_previous_source_changes_dialogue_cache_key(self):
        hint_a = {"text_kind": "dialogue", "previous_source": "line A"}
        hint_b = {"text_kind": "dialogue", "previous_source": "line B"}
        key_a = self.translator._translation_context_key(
            "Hello, traveler.", context_hint=hint_a, use_rag=False)
        key_b = self.translator._translation_context_key(
            "Hello, traveler.", context_hint=hint_b, use_rag=False)
        self.assertNotEqual(key_a, key_b)

    def test_explicit_previous_source_cannot_reuse_another_dialogue_cache(self):
        self.llm = _ScriptedLLM([
            '{"translation":"你好，旅行者。"}',
            '{"translation":"您好，旅行者。"}',
        ])
        self.translator = _make_translator(self.llm)
        for previous in ("Who goes there?", "Welcome, my lord."):
            self.translator.translate_text(
                "Hello, traveler.", use_rag=False, max_retries=0,
                context_hint={"text_kind": "dialogue"}, previous_source=previous)
        self.assertEqual(2, len(self.llm.messages_seen))
        self.assertIn("Welcome, my lord.", self.llm.messages_seen[1][-1]["content"])

    def test_document_previous_source_does_not_split_cache(self):
        keys = [self.translator._translation_context_key(
            "A chronicle line.",
            context_hint={"text_kind": "document", "previous_source": previous},
            use_rag=False,
        ) for previous in ("line A", "line B")]
        self.assertEqual(keys[0], keys[1])


class RichMetaTests(unittest.TestCase):
    SOURCE = "The Dragonborn returns."
    TERMS = {"Dragonborn": "龙裔"}

    def setUp(self):
        self.checker = QualityChecker()
        self.builder = PromptBuilder(PromptManager(), _FakeConfig())

    def test_forbidden_variant_is_error_and_blocking(self):
        decisions = self.builder.resolve_glossary(
            self.SOURCE, self.TERMS,
            rich_meta={"Dragonborn": {"domain": "npc", "forbidden": ["龙裔传人"]}},
        )
        issues = self.checker.check(
            self.SOURCE,
            "龙裔传人回来了。",
            glossary_decisions=decisions,
            target_lang="zh",
        )
        forbidden = [i for i in issues if i.rule_id == "forbidden_term"]
        self.assertTrue(forbidden, issues)
        self.assertEqual("error", forbidden[0].severity)
        self.assertTrue(self.checker.should_retry(issues))

        translator = object.__new__(Translator)
        translator._text_analyzer = TextAnalyzer()
        self.assertTrue(translator._has_untranslated_error(issues))

    def test_forbidden_variant_is_rendered_in_glossary_prompt(self):
        context = self.builder.build_glossary_context(
            self.SOURCE,
            self.TERMS,
            rich_meta={"Dragonborn": {
                "domain": "npc",
                "forbidden": ["龙裔传人", "龙裔者"],
                "variants": ["Dragon Born"],
            }},
        )
        self.assertIn("禁止使用以下译名：龙裔传人、龙裔者", context)
        self.assertIn("原文亦作：Dragon Born", context)
        self.assertIn("- Dragonborn -> 龙裔", context)

    def test_reference_does_not_render_or_enforce_forbidden_variants(self):
        meta = {"Dragonborn": {"forbidden": ["龙裔传人"], "variants": ["Dragon Born"]}}
        decisions = self.builder.resolve_glossary(self.SOURCE, self.TERMS, rich_meta=meta)
        context = self.builder.build_glossary_context(self.SOURCE, decisions=decisions)
        self.assertIn("背景参考", context)
        self.assertIn("原文亦作：Dragon Born", context)
        self.assertNotIn("龙裔传人", context)
        issues = self.checker.check(
            self.SOURCE, "龙裔传人回来了。", glossary_decisions=decisions)
        self.assertFalse(any(issue.rule_id == "forbidden_term" for issue in issues), issues)
        self.assertFalse(self.checker.should_retry(issues))

    def test_priority_only_orders_entries_without_changing_text(self):
        context = self.builder.build_glossary_context(
            "Alpha and Beta appear.",
            {"Alpha": "甲", "Beta": "乙"},
            rich_meta={"Alpha": {"priority": 1}, "Beta": {"priority": 9}},
        )
        self.assertLess(context.index("- Beta -> 乙"), context.index("- Alpha -> 甲"))
        self.assertIn("- Alpha -> 甲", context)
        self.assertIn("- Beta -> 乙", context)

    def test_advisory_glossary_mismatch_is_not_quality_issue(self):
        decisions = self.builder.resolve_glossary(self.SOURCE, self.TERMS)
        issues = self.checker.check(
            self.SOURCE,
            "归来者回来了。",
            glossary_decisions=decisions,
            target_lang="zh",
        )
        self.assertFalse(any(i.rule_id == "glossary_required_missing" for i in issues), issues)
        self.assertFalse(self.checker.should_retry(issues))

        translator = object.__new__(Translator)
        translator._text_analyzer = TextAnalyzer()
        self.assertTrue(translator._should_cache_translation(
            self.SOURCE, "归来者回来了。", issues))

    def test_natural_idiom_does_not_trigger_glossary_warning(self):
        source = (
            "Good. Come find me when you're ready. My doors are open to you "
            "now, and my household knows to keep its mouth shut."
        )
        translation = "很好。等你准备好了就来找我。我的大门现在为你敞开，我家里的人也知道要管住嘴。"
        issues = self.checker.check(
            source,
            translation,
            matched_terms={"Ready": "准备……", "Mouth": "嘴部"},
            target_lang="zh",
        )
        self.assertFalse(
            any(i.rule_id == "term_consistency" for i in issues), issues)
        self.assertFalse(any(i.severity == "error" for i in issues), issues)
        self.assertFalse(any(i.severity == "warning" for i in issues), issues)

    def test_rich_meta_falls_back_to_glossary_manager(self):
        class _Manager:
            def get_rich_meta(self, term):
                return {"forbidden": ["龙兽"]} if term == "Dragon" else {}

        class _RagWithManager:
            def __init__(self, config):
                self.config = config
                self._glossary_mgr = _Manager()

        config = _FakeConfig()
        translator = _make_translator(
            _ScriptedLLM(['{"translation":"x"}']),
            rag=_RagWithManager(config),
            config=config,
        )
        self.assertEqual({"forbidden": ["龙兽"]}, translator._get_rich_meta("Dragon"))
        self.assertEqual({}, translator._get_rich_meta("Dwarf"))

    def test_forbidden_variant_triggers_retry_and_then_succeeds(self):
        config = _FakeConfig()
        rag = _FakeRAG(
            config,
            glossary=self.TERMS,
            keywords=["Dragonborn"],
            terms=self.TERMS,
            rich_meta={"Dragonborn": {"domain": "npc", "forbidden": ["龙裔传人"]}},
        )
        llm = _ScriptedLLM([
            '{"translation":"龙裔传人回来了。"}',
            '{"translation":"龙裔回来了。"}',
        ])
        translator = _make_translator(llm, rag=rag, config=config)

        result = translator.translate_text(self.SOURCE, use_rag=True, max_retries=1)

        self.assertEqual("龙裔回来了。", result)
        self.assertEqual(2, llm.calls)
        self.assertIn("forbidden_term", llm.messages_seen[1][-1]["content"])


    def test_variants_join_glossary_matching_as_aliases(self):
        config = _FakeConfig()
        rag = _FakeRAG(
            config,
            glossary={"Dragonborn": "龙裔"},
            keywords=["Dragonborn"],
            terms={"Dragonborn": "龙裔"},
            rich_meta={"Dragonborn": {"variants": ["Dragon Born"]}},
        )
        translator = _make_translator(
            _ScriptedLLM(['{"translation":"龙裔归来。"}']), rag=rag)

        source = "The Dragon Born returns to Skyrim."
        result = translator._apply_glossary_policy_to_rag_result(
            source, translator._run_rag_phase(source))

        self.assertEqual({"Dragon Born": "龙裔"}, result["matched_terms"])
        self.assertIn("Dragon Born", result["glossary_context"])

    def test_direct_match_survives_full_term_source_filter(self):
        config = _FakeConfig()
        rag = _FakeRAG(
            config,
            glossary={"Thane of the Pale": "苍原武卫"},
            keywords=["Thane"],
            terms={"Thane of the Pale": "苍原武卫"},
            search_debug=[{
                "query": "Thane",
                "direct_match": "Thane of the Pale",
                "selected_terms": ["Thane of the Pale"],
            }],
        )
        translator = _make_translator(
            _ScriptedLLM(['{"translation":"我的护甲已经卸下了，我的武卫大人。"}']),
            rag=rag,
            config=config,
        )

        result = translator._run_rag_phase(
            "My armor is off, my Thane.", use_rag=True)

        self.assertEqual(
            {"Thane of the Pale": "苍原武卫"},
            result["matched_terms"],
        )
        self.assertEqual({}, result["reference_terms"])


    def test_thane_composite_examples_guide_exact_term_without_adding_scope(self):
        config = _FakeConfig()
        glossary = {
            "Thane": "武卫",
            "Thane of the Pale": "苍原武卫",
            "Thane of Falkreath": "佛克瑞斯武卫",
        }
        rag = _FakeRAG(
            config,
            glossary=glossary,
            keywords=["Thane"],
            terms={"Thane": "武卫"},
            search_debug=[{
                "query": "Thane",
                "direct_match": "Thane",
                "selected_terms": ["Thane"],
                "reference_candidates": [
                    "Thane of the Pale", "Thane of Falkreath",
                ],
            }],
        )
        translator = _make_translator(
            _ScriptedLLM(['{"translation":"听候您的差遣，武卫。"}']),
            rag=rag,
            config=config,
        )

        source = "At your service, Thane."
        result = translator._apply_glossary_policy_to_rag_result(
            source, translator._run_rag_phase(source))
        self.assertEqual({"Thane": "武卫"}, result["matched_terms"])
        self.assertEqual(
            {
                "Thane of the Pale": "苍原武卫",
                "Thane of Falkreath": "佛克瑞斯武卫",
            },
            result["reference_terms"],
        )
        self.assertIn("Thane of the Pale", result["glossary_context"])
        self.assertIn("Thane of Falkreath", result["glossary_context"])
        self.assertIn("原文片段：Thane", result["glossary_context"])
        self.assertIn("不得套用整条译名", result["glossary_context"])

        translation, debug = translator.translate_text(
            "At your service, Thane.", use_rag=True, max_retries=0,
            return_debug_info=True,
        )
        self.assertEqual("听候您的差遣，武卫。", translation)
        prompt_sent = translator.llm_client.messages_seen[-1][-1]["content"]
        self.assertIn("部分匹配参考", prompt_sent)
        self.assertIn("苍原武卫", prompt_sent)
        self.assertNotIn("共同译词线索：武卫", prompt_sent)
        self.assertEqual({"Thane": "武卫"}, debug["matched_terms"])
        self.assertIn("Thane of the Pale", debug["reference_terms"])

    def test_partial_examples_without_exact_term_stay_reference_only(self):
        config = _FakeConfig()
        rag = _FakeRAG(
            config,
            glossary={
                "Thane of the Pale": "苍原武卫",
                "Thane of Falkreath": "佛克瑞斯武卫",
            },
            keywords=["Thane"],
            terms={},
            search_debug=[{
                "query": "Thane",
                "reference_candidates": [
                    "Thane of the Pale", "Thane of Falkreath",
                ],
            }],
        )
        translator = _make_translator(
            _ScriptedLLM(['{"translation":"听候您的差遣，武卫。"}']),
            rag=rag,
            config=config,
        )

        translation, debug = translator.translate_text(
            "At your service, Thane.", use_rag=True, max_retries=0,
            return_debug_info=True,
        )

        self.assertEqual("听候您的差遣，武卫。", translation)
        prompt_sent = translator.llm_client.messages_seen[-1][-1]["content"]
        self.assertEqual({}, debug["matched_terms"])
        self.assertIn("Thane of the Pale", debug["reference_terms"])
        self.assertIn("部分匹配参考", prompt_sent)
        self.assertIn("原文片段：Thane", prompt_sent)
        self.assertIn("苍原武卫", prompt_sent)
        self.assertNotIn("共同译词线索：武卫", prompt_sent)
        self.assertIn("不得套用整条译名", prompt_sent)
        self.assertNotIn("苍原武卫", debug["matched_terms"].values())


class SentenceReferenceFlowTests(unittest.TestCase):
    def test_english_identity_cannot_override_chinese_references_in_translation_prompts(self):
        config = _FakeConfig()
        terms = {"Olfina": "奥菲娜", "Greybeards": "Greybeards"}
        examples = {"Speak to the Greybeards": "与灰胡子交谈",
                    "Get Greybeards' help in negotiating a truce": "在休战谈判中取得灰胡子的帮助"}
        scene = {"Whiterun Olfina Jon Scene 3": "Whiterun Olfina Jon Scene 3"}
        glossary = {**terms, **scene, **examples}
        source = ("Well Olfina, I heard the Greybeards were looking for someone "
                  "with a loud mouth. You should apply!")
        expected = "嘿，奥菲娜，我听说灰胡子在找个大嗓门的人。你该去试试！"
        for real_search in (False, True):
            with self.subTest(real_search=real_search):
                if real_search:
                    rag = _LocalExtractionRAG(config, glossary)
                    rag.keywords = list(terms)
                else:
                    rag = _FakeRAG(config, glossary=glossary, terms=terms, keywords=list(terms),
                                   search_debug=[
                                       {"query": "Olfina", "reference_candidates": list(scene)},
                                       {"query": "Greybeards", "reference_candidates": list(examples)},
                                   ])
                llm = _ScriptedLLM([json.dumps({"translation": expected}, ensure_ascii=False)])
                translator = _make_translator(llm, rag=rag, config=config)
                result, debug = translator.translate_text(
                    source, use_rag=True, return_debug_info=True, max_retries=0)
                self.assertEqual(expected, result)
                self.assertEqual({"Olfina": "奥菲娜"}, debug["matched_terms"])
                self.assertEqual(examples, debug["reference_terms"])
                self.assertEqual(1, llm.calls)
                prompt = llm.messages_seen[0][-1]["content"]
                self.assertIn("与灰胡子交谈", prompt)
                self.assertNotIn("Greybeards -> Greybeards", prompt)
                self.assertNotIn("Whiterun Olfina Jon Scene", prompt)
                _system, batch_prompt = translator._prompt_builder.build_batch([
                    {"id": 0, "text": source, "matched_terms": terms,
                     "reference_terms": {**scene, **examples}},
                ])
                self.assertIn("与灰胡子交谈", batch_prompt)
                self.assertNotIn("Greybeards -> Greybeards", batch_prompt)
                self.assertNotIn("Whiterun Olfina Jon Scene", batch_prompt)

    def test_sentence_examples_reach_actual_translate_call_and_batch_prompt(self):
        config = _FakeConfig()
        examples = {
            "What does a housecarl do?": "侍卫的职责是什么？",
            "Housecarl! No!": "侍卫！不！",
        }
        source = "As your Housecarl, I obey. But let's be discreet."
        rag = _FakeRAG(config, glossary=examples, keywords=["Housecarl"], terms={},
                       search_debug=[{"query": "Housecarl", "reference_candidates": list(examples)}])
        llm = _ScriptedLLM(['{"translation":"身为你的侍卫，我自当遵命。不过我们得低调些。"}'])
        translator = _make_translator(llm, rag=rag, config=config)
        _translation, debug = translator.translate_text(
            source, use_rag=True, return_debug_info=True, max_retries=0)
        self.assertEqual({}, debug["matched_terms"])
        self.assertEqual(examples, debug["reference_terms"])
        self.assertEqual(1, llm.calls)
        prompt = llm.messages_seen[-1][-1]["content"]
        self.assertIn("侍卫的职责是什么", prompt)
        self.assertIn("原文片段：Housecarl", prompt)
        self.assertIn("不照搬例句的参与者、动作或语气", prompt)
        _system, batch_prompt = translator._prompt_builder.build_batch([
            {"id": 0, "text": source, "matched_terms": {}, "reference_terms": examples},
        ])
        self.assertIn("侍卫的职责是什么", batch_prompt)

    def test_reference_examples_remain_complete_under_entry_cap(self):
        builder = PromptBuilder(PromptManager(), _FakeConfig({
            ("rag", "glossary_entry_max_chars"): 60,
        }))
        example = "The veteran followed the winding path beyond the northern gate before reporting to the Housecarl."
        translation = "老兵沿着蜿蜒的小路穿过北门，随后向侍卫报告。"
        context = builder.build_glossary_context(
            "The Housecarl will wait for me.", {}, reference_terms={example: translation})
        self.assertIn(example.rstrip("."), context)
        self.assertIn(translation, context)
        self.assertIn("原文片段：Housecarl", context)
        self.assertNotIn("原文片段：The", context)

    def test_trimmed_or_sentence_references_do_not_create_suffix_hints(self):
        refs = {"Northern Housecarl": "北侍卫", "Southern Housecarl": "南侍卫"}
        builder = PromptBuilder(PromptManager(), _FakeConfig())
        full = builder.build_glossary_context("Housecarl", {}, reference_terms=refs)
        builder.config = _FakeConfig({("rag", "glossary_context_max_chars"): len(full) - 1})
        trimmed = builder.build_glossary_context("Housecarl", {}, reference_terms=refs)
        self.assertNotIn("Southern Housecarl", trimmed)
        self.assertNotIn("共同译词线索", trimmed)
        sentences = {"The Housecarl waits.": "侍卫在这里等着。", "The Housecarl rests.": "侍卫在这里歇着。"}
        builder.config = _FakeConfig()
        context = builder.build_glossary_context("Housecarl", {}, reference_terms=sentences)
        self.assertNotIn("共同译词线索", context)


class LocalKeywordPathTests(unittest.TestCase):
    def test_short_text_skips_keyword_llm_and_searches_directly(self):
        config = _FakeConfig()
        rag = _FakeRAG(
            config,
            glossary={"Health": "生命值"},
            keywords=["SHOULD_NOT_BE_USED"],
            terms={"Health": "生命值"},
        )
        llm = _ScriptedLLM(['{"translation":"生命值"}'])
        translator = _make_translator(llm, rag=rag)

        result = translator.translate_text("Health", use_rag=True, max_retries=0)

        self.assertEqual("生命值", result)
        self.assertEqual(0, rag.extract_calls)
        self.assertEqual([["Health"]], rag.search_calls)

    def test_short_dialogue_extracts_embedded_title_and_reaches_real_prompt(self):
        entries = {"Thane of the Pale": "苍原武卫", "Thane of Falkreath": "佛克瑞斯武卫"}
        config = _FakeConfig()
        rag = _LocalExtractionRAG(config, entries)
        llm = _ScriptedLLM(['{"translation":"当心，武卫。"}'])
        translator = _make_translator(llm, rag=rag)
        source = "On guard, Thane."
        _translation, debug = translator.translate_text(
            source, use_rag=True, max_retries=0, return_debug_info=True)
        self.assertEqual(0, rag.extract_calls)
        self.assertEqual([source], rag.local_calls)
        self.assertEqual([["Thane"]], rag.search_calls)
        self.assertEqual(["Thane"], debug["keywords"])
        self.assertEqual("local_match", debug["keyword_extraction"]["retrieval_route"])
        self.assertTrue(debug["keyword_extraction"]["finalization_steps"])
        self.assertEqual(entries, debug["reference_terms"])
        self.assertEqual({}, debug["matched_terms"])
        self.assertIn("原文片段：Thane", llm.messages_seen[0][-1]["content"])
        self.assertNotIn("共同译词线索：武卫", llm.messages_seen[0][-1]["content"])
        self.assertEqual(1, llm.calls)

    def test_all_local_fallback_routes_share_keyword_extractor(self):
        for route in ("index", "circuit", "failure"):
            with self.subTest(route=route):
                config = _FakeConfig()
                rag = _LocalExtractionRAG(config, {"I am your Housecarl.": "我是你的侍卫。"})
                translator = _make_translator(_ScriptedLLM(['{"translation":"侍卫"}']), rag=rag)
                source = "As your Housecarl, I obey. But let us be discreet."
                if route == "index":
                    rag.get_vector_index_status = lambda: SimpleNamespace(is_ready=False)
                    source = "There is no exact entry for this sentence. " * 4
                    result = translator._run_rag_phase(source)
                    keywords, debug = result["keywords"], result["keyword_debug"]
                    self.assertEqual("index_unavailable_local", debug["result_source"])
                else:
                    if route == "circuit":
                        translator._keyword_circuit_open_until = time.time() + 60
                    else:
                        def fail(*_args, **_kwargs):
                            rag.extract_calls += 1
                            raise TimeoutError("keyword unavailable")
                        rag.extract_keywords = fail
                    keywords, debug = translator._extract_keywords_with_circuit(source)
                    expected = "keyword_circuit_local" if route == "circuit" else "keyword_failure_local"
                    self.assertEqual(expected, debug["result_source"])
                self.assertEqual([] if route == "index" else ["Housecarl"], keywords)
                self.assertEqual([source], rag.local_calls)
                self.assertEqual(1 if route == "failure" else 0, rag.extract_calls)
                self.assertTrue(debug["finalization_steps"])

    def test_short_text_switch_allows_semantic_fallback_only_on_local_miss(self):
        config = _FakeConfig({("rag", "short_text_local_keywords"): False})
        rag = _LocalExtractionRAG(config, {"Health": "生命值"})
        rag.keywords = ["Unknown"]
        translator = _make_translator(_ScriptedLLM(['{"translation":"生命值"}']), rag=rag)

        direct = translator._run_rag_phase("Health")
        self.assertEqual("local_match", direct["keyword_debug"]["retrieval_route"])
        self.assertEqual(0, rag.extract_calls)

        missed = translator._run_rag_phase("Unknown Label")
        self.assertEqual("semantic_fallback", missed["keyword_debug"]["retrieval_route"])
        self.assertEqual(1, rag.extract_calls)

    def test_dedicated_search_runs_on_short_local_miss_with_or_without_index(self):
        for index_ready, expected_route in (
            (True, "semantic_fallback"), (False, "keyword_lexical_fallback"),
        ):
            with self.subTest(index_ready=index_ready):
                config = _FakeConfig({("llm_search", "model"): "keyword-model"})
                rag = _LocalExtractionRAG(config, {"Health": "生命值"})
                rag.keywords = ["Health"]
                rag.get_vector_index_status = lambda: SimpleNamespace(is_ready=index_ready)
                translator = _make_translator(_ScriptedLLM([]), rag=rag)

                direct = translator._run_rag_phase("Health", local_only=True)
                self.assertEqual("local_match", direct["keyword_debug"]["retrieval_route"])
                translator._run_rag_phase("Unknown Label", local_only=True)
                self.assertEqual(0, rag.extract_calls)

                missed = translator._run_rag_phase("Unknown Label")
                self.assertEqual(expected_route, missed["keyword_debug"]["retrieval_route"])
                self.assertEqual(1, rag.extract_calls)
                self.assertEqual(["Health"], rag.search_calls[-1])

    def test_client_uses_different_models_for_short_rag_miss_and_translation(self):
        config = _FakeConfig({
            ("llm", "api_key"): "main-key",
            ("llm", "model"): "translation-model",
            ("llm_search", "model"): "keyword-model",
        })
        requests = []

        def complete(**kwargs):
            model = kwargs["model"]
            requests.append(model)
            content = ('["Health"]' if model == "keyword-model"
                       else '{"translation":"未知标签"}')
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
        with patch("src.llm.client._openai_class", return_value=lambda **kwargs: sdk):
            llm = LLMClient(config)
        rag = _LocalExtractionRAG(config, {"Health": "生命值"})
        rag._keyword_extractor.llm_client = llm
        rag.extract_keywords = rag._keyword_extractor.extract
        rag.get_vector_index_status = lambda: SimpleNamespace(is_ready=False)

        translated = _make_translator(llm, rag=rag).translate_text("Unknown Label", max_retries=0)

        self.assertEqual("未知标签", translated)
        self.assertEqual(["keyword-model", "translation-model"], requests)

    def test_configured_search_is_used_despite_local_reference_in_single_and_batch(self):
        config = _FakeConfig({
            ("llm", "api_key"): "main-key",
            ("llm", "model"): "translation-model",
            ("llm_search", "model"): "keyword-model",
        })
        for batched in (False, True):
            with self.subTest(batched=batched):
                requests = []

                def complete(**kwargs):
                    model = kwargs["model"]
                    requests.append(model)
                    if model == "keyword-model":
                        content = '["Thane"]'
                    elif batched:
                        content = '[{"id":0,"translation":"当心，武卫。"},{"id":1,"translation":"您好，武卫。"}]'
                    else:
                        content = '{"translation":"当心，武卫。"}'
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

                sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
                with patch("src.llm.client._openai_class", return_value=lambda **kwargs: sdk):
                    llm = LLMClient(config)
                entries = {"Thane of the Pale": "苍原武卫", "Thane of Falkreath": "佛克瑞斯武卫"}
                rag = _LocalExtractionRAG(config, entries)
                rag._keyword_extractor.llm_client = llm
                rag.extract_keywords = rag._keyword_extractor.extract
                rag.get_vector_index_status = lambda: SimpleNamespace(is_ready=False)
                translator = _make_translator(llm, rag=rag)

                if batched:
                    results = translator.translate_batch_texts(
                        ["On guard, Thane.", "Greetings, Thane."], return_debug_info=True)
                else:
                    results = [translator.translate_text(
                        "On guard, Thane.", max_retries=0, return_debug_info=True)]

                self.assertEqual(["keyword-model"] * len(results) + ["translation-model"], requests)
                for _text, debug in results:
                    self.assertEqual(entries, debug["reference_terms"])
                    self.assertEqual({}, debug["matched_terms"])

    def test_empty_model_keywords_translate_without_local_glossary_or_retry(self):
        source = "We passed Whiterun at dawn."
        expected = "我们黎明时经过雪漫。"
        terms = {"Whiterun": "雪漫城"}
        references = {"Whiterun Hold": "雪漫领"}
        search_debug = [{"query": "Whiterun", "selected_terms": list(terms),
                         "reference_candidates": list(references)}]
        for index_ready in (False, True):
            for result_source in ("primary_llm", "fallback_llm", "cache", "no_keywords"):
                with self.subTest(index_ready=index_ready, result_source=result_source):
                    config = _FakeConfig({("llm_search", "model"): "keyword-model"})
                    rag = _FakeRAG(
                        config, glossary={**terms, **references}, terms=terms,
                        rich_meta={"Whiterun": {"domain": "location"}},
                        search_debug=search_debug,
                    )
                    rag.get_vector_index_status = lambda: SimpleNamespace(is_ready=index_ready)
                    llm = _ScriptedLLM([json.dumps({"translation": expected})])
                    translator = _make_translator(llm, rag=rag)
                    with patch.object(rag, "extract_keywords", return_value=([], {
                            "result_source": result_source, "final_keywords": [],
                    })) as extract:
                        translation, debug = translator.translate_text(
                            source, max_retries=0, return_debug_info=True)
                    self.assertEqual(expected, translation)
                    extract.assert_called_once()
                    self.assertEqual(1, len(rag.search_calls))
                    self.assertEqual(1, llm.calls)
                    self.assertEqual([], debug["keywords"])
                    self.assertEqual(result_source, debug["keyword_extraction"]["result_source"])
                    self.assertEqual("no_keywords", debug["keyword_extraction"]["retrieval_route"])
                    self.assertEqual({}, debug["matched_terms"])
                    self.assertEqual({}, debug["reference_terms"])
                    self.assertEqual({}, debug["glossary_decisions"])
                    self.assertEqual({}, debug["required_terms"])
                    self.assertEqual("", debug["glossary_context"])
                    self.assertEqual(search_debug, debug["search_results"])
                    plain_system, plain_user = translator._prompt_builder.build(
                        source, {}, prebuilt_glossary_context="")
                    self.assertEqual(plain_system, llm.messages_seen[0][0]["content"])
                    self.assertEqual(plain_user, llm.messages_seen[0][-1]["content"])

    def test_empty_keyword_cache_keeps_debug_preview_without_glossary(self):
        config = _FakeConfig({("llm_search", "model"): "keyword-model"})
        entries = {"Thane of the Pale": "苍原武卫", "Thane of Falkreath": "佛克瑞斯武卫"}
        rag = _LocalExtractionRAG(config, entries)
        source = "On guard, Thane."
        rag._keyword_extractor._cache = LRUCache()
        rag.extract_keywords = rag._keyword_extractor.extract
        translator = _make_translator(_ScriptedLLM([]), rag=rag)
        with patch.object(rag._keyword_extractor, "llm_client") as client:
            client.chat_completion_search.return_value = "[]"
            first = translator.get_rag_debug_info(source)
            second = translator.get_rag_debug_info(source)
            client.chat_completion_search.assert_called_once()
        self.assertEqual("primary_llm", first["keyword_extraction"]["result_source"])
        self.assertEqual("cache", second["keyword_extraction"]["result_source"])
        self.assertTrue(second["keyword_extraction"]["cache_hit"])
        for debug in (first, second):
            self.assertEqual([], debug["keywords"])
            self.assertEqual("no_keywords", debug["keyword_extraction"]["retrieval_route"])
            self.assertEqual({}, debug["reference_terms"])
            self.assertEqual({}, debug["glossary_decisions"])
            self.assertEqual("", debug["glossary_context"])
            self.assertNotIn("<<<GLOSSARY_DATA>>>", debug["user_prompt"])
            self.assertNotIn("苍原武卫", debug["user_prompt"])
        self.assertEqual([["Thane"], ["Thane"]], rag.search_calls)
        self.assertEqual(first["user_prompt"], second["user_prompt"])

    def test_mixed_batch_and_fallback_keep_empty_keywords_per_item(self):
        sources = ["We passed Whiterun at dawn.", "We reached Windhelm at dusk."]
        translations = ["我们黎明时经过雪漫。", "我们黄昏时抵达风盔城。"]
        terms = {"Whiterun": "雪漫城", "Windhelm": "风盔城"}
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                config = _FakeConfig({("llm_search", "model"): "keyword-model"})
                rag = _LocalExtractionRAG(config, terms)
                responses = [json.dumps({"translations": [
                    {"id": 1, "translation": translations[1]},
                    *([] if fallback else [{"id": 0, "translation": translations[0]}]),
                ]})]
                if fallback:
                    responses.append(json.dumps({"translation": translations[0]}))
                llm = _ScriptedLLM(responses)
                translator = _make_translator(llm, rag=rag)

                def extract(text, **kwargs):
                    keywords = [] if text == sources[0] else ["Windhelm"]
                    return keywords, {"result_source": "primary_llm", "final_keywords": keywords}

                with patch.object(rag, "extract_keywords", side_effect=extract) as extract_mock:
                    results = translator.translate_batch_texts(
                        sources, max_retries=0, return_debug_info=True)
                self.assertEqual(translations, [item[0] for item in results])
                self.assertEqual(2, extract_mock.call_count)
                self.assertEqual(2 if fallback else 1, llm.calls)
                empty, matched = [item[1] for item in results]
                self.assertEqual("no_keywords", empty["keyword_extraction"]["retrieval_route"])
                self.assertEqual({}, empty["matched_terms"])
                self.assertEqual({}, empty["glossary_decisions"])
                self.assertEqual("", empty["glossary_context"])
                self.assertEqual({"Windhelm": "风盔城"}, matched["matched_terms"])
                self.assertIn("Windhelm -> 风盔城", matched["glossary_context"])
                batch_prompt = llm.messages_seen[0][-1]["content"]
                self.assertNotIn("Whiterun ->", batch_prompt)
                self.assertIn("Windhelm -> 风盔城", batch_prompt)
                if fallback:
                    fallback_prompt = llm.messages_seen[1][-1]["content"]
                    self.assertNotIn("<<<GLOSSARY_DATA>>>", fallback_prompt)
                    self.assertNotIn("雪漫城", fallback_prompt)

    def test_keyword_model_failure_preserves_local_glossary(self):
        for circuit_open in (False, True):
            with self.subTest(circuit_open=circuit_open):
                config = _FakeConfig({("llm_search", "model"): "keyword-model"})
                rag = _LocalExtractionRAG(config, {"Whiterun": "雪漫城"})
                translator = _make_translator(_ScriptedLLM([]), rag=rag)
                if circuit_open:
                    translator._keyword_circuit_open_until = time.time() + 60
                with patch.object(rag, "extract_keywords", side_effect=TimeoutError("unavailable")) as extract:
                    result = translator._run_rag_phase("We passed Whiterun at dawn.")
                self.assertEqual(0 if circuit_open else 1, extract.call_count)
                self.assertEqual({"Whiterun": "雪漫城"}, result["matched_terms"])
                self.assertEqual("keyword_circuit_local" if circuit_open else "keyword_failure_local",
                                 result["keyword_debug"]["retrieval_route"])

    def test_ready_index_preserves_required_terms_only_from_local_evidence(self):
        config = _FakeConfig({("llm_search", "model"): "keyword-model"})
        terms = {"Whiterun": "雪漫城", "Windhelm": "风盔城"}
        rag = _FakeRAG(config, glossary=terms, terms=terms, keywords=["Windhelm"],
                       rich_meta={term: {"domain": "location"} for term in terms})
        rag.search_local_terms = lambda *args, **kwargs: ({"Whiterun": "雪漫城"}, [])
        rag.get_vector_index_status = lambda: SimpleNamespace(is_ready=True)
        translator = _make_translator(_ScriptedLLM([]), rag=rag)
        source = "We left Whiterun and rode to Windhelm."

        result = translator._apply_glossary_policy_to_rag_result(source, translator._run_rag_phase(source))

        self.assertEqual(1, rag.extract_calls)
        self.assertEqual("required", result["glossary_decisions"]["Whiterun"].level)
        self.assertEqual("reference", result["glossary_decisions"]["Windhelm"].level)

    def test_empty_glossary_skips_rag_entirely(self):
        config = _FakeConfig()
        rag = _FakeRAG(config, glossary={}, keywords=["Health"], terms={})
        llm = _ScriptedLLM(['{"translation":"生命值"}'])
        translator = _make_translator(llm, rag=rag)

        result = translator.translate_text("Health", use_rag=True, max_retries=0)

        self.assertEqual("生命值", result)
        self.assertEqual(0, rag.extract_calls)
        self.assertEqual([], rag.search_calls)

    def test_keyword_failure_circuit_opens_after_three_errors(self):
        config = _FakeConfig()
        rag = _FakeRAG(config, glossary={"Health": "生命值"})

        def fail(*_args, **_kwargs):
            rag.extract_calls += 1
            raise TimeoutError("keyword timeout")

        rag.extract_keywords = fail
        translator = _make_translator(
            _ScriptedLLM(['{"translation":"x"}']), rag=rag)

        for _ in range(3):
            keywords, debug = translator._extract_keywords_with_circuit("Hello there")
            self.assertEqual([], keywords)
            self.assertEqual("keyword_failure_local", debug["result_source"])

        rag.extract_calls = 0
        keywords, debug = translator._extract_keywords_with_circuit("Hello there")
        self.assertEqual(0, rag.extract_calls)
        self.assertEqual("keyword_circuit_local", debug["result_source"])
        self.assertEqual([], keywords)


class CachePolicyTests(unittest.TestCase):
    def test_fingerprint_changes_with_new_config_keys(self):
        config = _FakeConfig()
        translator = _make_translator(
            _ScriptedLLM(['{"translation":"x"}']),
            rag=_FakeRAG(config),
            config=config,
        )
        changes = [
            (("rag", "glossary_entry_max_chars"), 300),
            (("rag", "batch_prompt_max_chars"), 13000),
            (("rag", "latin_ratio_threshold"), 2.5),
            (("rag", "short_text_local_keywords"), False),
        ]
        for key, value in changes:
            with self.subTest(key=key):
                baseline = translator._translation_policy_fingerprint(use_rag=True)
                config._values[key] = value
                try:
                    self.assertNotEqual(
                        baseline,
                        translator._translation_policy_fingerprint(use_rag=True),
                    )
                finally:
                    config._values.pop(key, None)

    def test_short_label_cache_key_ignores_entry_id(self):
        translator = _make_translator(_ScriptedLLM(['{"translation":"x"}']))
        base = {"text_kind": "ui", "entry_type": "option"}
        key_a = translator._translation_context_key(
            "Health", context_hint={**base, "entry_id": "A"}, use_rag=False)
        key_b = translator._translation_context_key(
            "Health", context_hint={**base, "entry_id": "B"}, use_rag=False)
        self.assertEqual(key_a, key_b)

        longer_a = translator._translation_context_key(
            "Health potion", context_hint={**base, "entry_id": "A"}, use_rag=False)
        longer_b = translator._translation_context_key(
            "Health potion", context_hint={**base, "entry_id": "B"}, use_rag=False)
        self.assertEqual(longer_a, longer_b)

    def test_cache_hit_runs_quality_check_once_with_debug_info(self):
        llm = _ScriptedLLM(['{"translation":"你好，朋友。"}'])
        translator = _make_translator(llm)
        translator.translate_text("Hello friend", use_rag=False, max_retries=0)

        original_check = translator._quality_checker.check
        calls = []

        def counting_check(*args, **kwargs):
            calls.append(1)
            return original_check(*args, **kwargs)

        translator._quality_checker.check = counting_check
        translation, debug = translator.translate_text(
            "Hello friend", use_rag=False, max_retries=0, return_debug_info=True)

        self.assertEqual("你好，朋友。", translation)
        self.assertEqual(1, len(calls))
        self.assertEqual("success", debug["result_status"])

    def test_identity_warning_is_not_cached_but_glossary_mismatch_is_cached(self):
        translator = object.__new__(Translator)
        translator._text_analyzer = TextAnalyzer()
        checker = QualityChecker()
        issues = checker.check("SKSE", "SKSE", target_lang="zh")
        self.assertFalse(translator._should_cache_translation("SKSE", "SKSE", issues))

        consistency = checker.check(
            "Dragonborn returns.", "归来者回来了。",
            matched_terms={"Dragonborn": "龙裔"}, target_lang="zh")
        self.assertFalse(any(i.rule_id == "term_consistency" for i in consistency))
        self.assertTrue(translator._should_cache_translation(
            "Dragonborn returns.", "归来者回来了。", consistency))

    def test_periodic_cache_save_is_throttled_by_time(self):
        translator = _make_translator(_ScriptedLLM(['{"translation":"x"}']))
        saves = []
        translator._translation_cache.save = lambda: saves.append(1)
        translator._last_cache_save_time = time.time() - 31

        translator._maybe_save_translation_cache()

        self.assertEqual(1, len(saves))


class PersistentCacheAndLocalRAGTests(unittest.TestCase):
    class Client(_ScriptedLLM):
        def __init__(self, translations=('{"translation":"龙裔归来了。"}',), keyword="Dragonborn"):
            super().__init__(translations)
            self.keyword = keyword
            self.keyword_calls = 0
            self.embedding_calls = 0

        def chat_completion_search(self, *args, **kwargs):
            self.keyword_calls += 1
            return json.dumps([self.keyword])

        def get_embedding(self, texts, **kwargs):
            self.embedding_calls += 1
            return [[1.0, 0.0] for _ in texts] if isinstance(texts, list) else [1.0, 0.0]

    def _config(self, root):
        path = Path(root) / "config.json"
        config = ConfigManager(str(path))
        config.config["cache"]["cache_persist_dir"] = "local-cache"
        config.config["paths"]["glossary_file"] = "terms.json"
        config.config["embedding"]["dimensions"] = 2
        Path(root, "terms.json").write_text(
            json.dumps({"Dragonborn": "龙裔", "Health": "生命值"}), encoding="utf-8")
        return config

    def _engine_with_ready_vector_index(self, config, llm):
        engine = RAGEngine(config, llm)
        engine.terms = sorted(engine.glossary)
        engine.vectors = np.ones((len(engine.terms), 2), dtype=np.float32)
        engine._vector_store.get_index_status = lambda: SimpleNamespace(is_ready=True, is_stale=False)
        return engine

    @staticmethod
    def _seed_cache(translator, source, value, context=None):
        context = translator._with_resolved_whitespace_policy(source, context)
        translator._translation_cache.put(
            source, "default", "zh", value,
            context_key=translator._translation_context_key(source, context))

    def test_gui_save_entrypoint_persists_both_caches_relative_to_config(self):
        with tempfile.TemporaryDirectory() as root:
            config = self._config(root)
            llm = self.Client()
            engine = RAGEngine(config, llm)
            translator = Translator(llm, engine)
            source = "Dragonborn returns."
            self.assertEqual(["Dragonborn"], engine.extract_keywords(source))
            self.assertEqual("龙裔归来了。", translator.translate_text(source))
            translator.save_translation_cache()

            directory = Path(root, "local-cache")
            self.assertTrue((directory / TranslationCache.FILENAME).is_file())
            self.assertTrue((directory / KeywordExtractor.CACHE_FILENAME).is_file())
            restarted = self.Client()
            config.config["llm_search"]["api_key"] = "rotated-unit-test-key"
            reloaded_engine = RAGEngine(config, restarted)
            keywords, debug = reloaded_engine.extract_keywords(source, return_debug=True)
            self.assertEqual(["Dragonborn"], keywords)
            self.assertTrue(debug["cache_hit"])
            self.assertEqual("龙裔归来了。", Translator(restarted, reloaded_engine).translate_text(source))
            self.assertEqual((0, 0, 0), (restarted.calls, restarted.keyword_calls, restarted.embedding_calls))

            for changed in ("model", "prompt", "glossary", "api_mode"):
                with self.subTest(changed=changed):
                    config = self._config(root)
                    if changed == "model":
                        config.config["llm_search"]["model"] = "different-search-model"
                    if changed == "api_mode":
                        config.config["llm_search"]["api_mode"] = "responses"
                    if changed == "glossary":
                        Path(root, "terms.json").write_text(
                            json.dumps({"Dragonborn": "龙之裔"}), encoding="utf-8")
                    trial = RAGEngine(config, restarted)
                    if changed == "prompt":
                        trial.prompt_manager.prompts["rag"]["keywords"] = "仅生成 JSON 数组。原文：{text}"
                    _, debug = trial.extract_keywords(source, return_debug=True)
                    self.assertFalse(debug["cache_hit"])
            self.assertEqual(4, restarted.keyword_calls)

    def test_ready_index_skips_network_on_local_match_or_short_text(self):
        with tempfile.TemporaryDirectory() as root:
            config = self._config(root)
            llm = self.Client(keyword="MysteryName")
            translator = Translator(llm, self._engine_with_ready_vector_index(config, llm))
            long_hit = "Dragonborn " + "travelled far and wide across the mountains. " * 5
            short_miss = "MysteryName " + "the " * 14
            cases = (
                (long_hit, "local_match", {"Dragonborn": "龙裔"}),
                (short_miss, "short_text_local", {}),
                ("MysteryName " + "z" * 108, "short_text_local", {}),
            )
            for source, route, terms in cases:
                result = translator._run_rag_phase(source)
                self.assertEqual(route, result["keyword_debug"]["retrieval_route"])
                self.assertEqual(terms, result["matched_terms"])
            self.assertEqual((0, 0), (llm.keyword_calls, llm.embedding_calls))

            for source in (short_miss + "the", "MysteryName " + "z" * 109):
                result = translator._run_rag_phase(source)
                self.assertEqual("semantic_fallback", result["keyword_debug"]["retrieval_route"])
            self.assertEqual((2, 1), (llm.keyword_calls, llm.embedding_calls))  # Same keyword/vector cache.

    def test_cache_hit_does_not_run_semantic_fallback_even_for_long_local_miss(self):
        with tempfile.TemporaryDirectory() as root:
            llm = self.Client(keyword="MysteryName")
            translator = Translator(llm, self._engine_with_ready_vector_index(self._config(root), llm))
            source = "The MysteryName was clearly visible from the old bridge because the sky was so bright."
            expected = "天空十分明亮，从老桥上就能清楚地看到那个无名来客。"
            self._seed_cache(translator, source, expected)
            self.assertEqual(expected, translator.translate_text(source, max_retries=0))
            self.assertEqual((0, 0, 0), (llm.calls, llm.keyword_calls, llm.embedding_calls))

    def test_single_and_batch_cache_guards_use_current_rich_meta_and_domain(self):
        with tempfile.TemporaryDirectory() as root:
            config = self._config(root)
            old = self.Client()
            engine = RAGEngine(config, old)
            engine._glossary_mgr.set_rich_meta_batch({
                "Dragonborn": {"domain": "npc", "forbidden": ["龙裔传人"]},
                "Health": {"domain": "word_of_power", "forbidden": ["体力值"]},
            })
            translator = Translator(old, engine)
            source = "The Dragonborn returns."
            self._seed_cache(translator, source, "龙裔传人归来了。")
            ui = {"text_kind": "ui"}
            self._seed_cache(translator, "Health", "体力值", ui)
            translator.save_translation_cache()

            for batch in (False, True):
                with self.subTest(batch=batch):
                    response = ('{"translations":[{"id":0,"translation":"龙裔归来了。"}]}'
                                if batch else '{"translation":"龙裔归来了。"}')
                    llm = self.Client([response])
                    reloaded = Translator(llm, self._engine_with_ready_vector_index(config, llm))
                    if batch:
                        results = reloaded.translate_batch_texts(
                            [source, "Health"], context_hints=[None, ui], max_retries=0)
                    else:
                        results = [reloaded.translate_text(source, max_retries=0),
                                   reloaded.translate_text("Health", context_hint=ui, max_retries=0)]
                    self.assertEqual(["龙裔归来了。", "体力值"], results)
                    self.assertEqual((1, 0, 0), (llm.calls, llm.keyword_calls, llm.embedding_calls))


if __name__ == "__main__":
    unittest.main()
