"""Lock in the small-model prompt budget and NSFW calibration."""

import unittest

from src.prompt.prompt_manager import PromptManager
from src.translation.prompt_builder import PromptBuilder


class _Config:
    def get(self, section, key, default=None):
        return default


class PromptBudgetTests(unittest.TestCase):
    def setUp(self):
        self.prompts = PromptManager()

    def test_translator_sends_every_batch_item_across_budget_splits(self):
        import json
        import re
        from collections import Counter
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.translation.translator import Translator

        class Config(_Config):
            def get(self, section, key, default=None):
                return 2000 if (section, key) == ("rag", "batch_prompt_max_chars") else default

        seen = []
        translations = ["铁剑", "长弓", "战斧"]

        def complete(messages, **kwargs):
            ids = [int(value) for value in re.findall(r"^\[(\d+)\]$", messages[-1]["content"], re.M)]
            self.assertTrue(ids, "budget overflow fell back to a single-item request")
            seen.append(ids)
            return json.dumps({"translations": [
                {"id": index, "translation": translations[index]} for index in ids
            ]})

        translator = Translator(SimpleNamespace(chat_completion=complete), SimpleNamespace(config=Config()))
        counters = Counter()

        def count(name, amount=1):
            counters[name] += amount

        with patch.object(translator._prompt_builder, "build_glossary_context", return_value="术语" * 600) as build, \
                patch.object(translator, "_increment_runtime_counter", side_effect=count):
            actual = translator.translate_batch_texts(["Iron sword", "Long bow", "War axe"], use_rag=False)
        self.assertEqual(actual, translations)
        self.assertEqual(seen, [[0], [1], [2]])
        self.assertEqual(build.call_count, 3)
        self.assertEqual(counters["batch_items_attempted"], 3)
        self.assertEqual(counters["batch_fallback_items"], 0)

    def test_system_prompts_stay_within_small_model_budget(self):
        limits = {"default": 1200, "nsfw": 1400}
        for style, limit in limits.items():
            with self.subTest(style=style):
                text = "\n".join(self.prompts.get(
                    f"translator.system_prompts.{style}", []))
                self.assertGreater(len(text), 200)
                self.assertLessEqual(len(text), limit, f"{style}={len(text)}")

    def test_output_anchor_is_the_last_paragraph(self):
        for style in ("default", "nsfw"):
            with self.subTest(style=style):
                lines = self.prompts.get(
                    f"translator.system_prompts.{style}", [])
                self.assertTrue(lines[-1].startswith("格式锚点"))
                self.assertIn("JSON", lines[-1])

    def test_system_prompts_translate_discussed_terms_without_added_commentary(self):
        for style in ("default", "nsfw"):
            paragraphs = self.prompts.get(
                f"translator.system_prompts.{style}", [])
            text = "\n".join(paragraphs)
            for token in (
                "定义、命名、比较、讨论中的普通词也用自然中文进入正文",
                "不保留英文再加括注",
                "不在中文后附英文原词",
                "不添译者注、词义说明、双语对照或备选",
                "不把正文改成词典",
                "保留原文已有的说明、括注、歧义、缩写和标记信息，不借此删减",
            ):
                with self.subTest(style=style, token=token):
                    self.assertIn(token, text)
            with self.subTest(style=style, anchor=True):
                self.assertIn("translation 字段只含目标语言正文", paragraphs[-1])

    def test_commentary_retry_preserves_source_explanations_and_format(self):
        text = self.prompts.get("translator.retry.commentary", "")
        for token in (
            "英文原词加括注",
            "中文后附英文原词",
            "自加译者说明",
            "定义、命名、比较、讨论中的普通词自然译入中文正文",
            "只去掉自加的译者注、词义说明、双语对照和备选",
            "不把正文改成词典",
            "保留源文原有解释、括注、歧义、缩写和标记信息",
            "保持事实、语气和格式",
            "不机械删括号",
            "translation 字段只含目标语言正文",
            '仅输出 JSON：{"translation":"..."}',
        ):
            with self.subTest(token=token):
                self.assertIn(token, text)
        self.assertNotIn(" → ", text)

    def test_related_retries_do_not_replace_residue_with_added_explanations(self):
        for kind in ("generic", "untranslated", "fragment_retention"):
            text = self.prompts.get(f"translator.retry.{kind}", "")
            for token in (
                "普通词直接译入正文",
                "不保留英文再加括注或在中文后附英文原词",
                "不添译者说明",
                "保留源文原有解释、括注、歧义、缩写和标记信息",
                "不机械删括号",
            ):
                with self.subTest(kind=kind, token=token):
                    self.assertIn(token, text)

    def test_prompts_do_not_embed_bilingual_translation_examples(self):
        # The user removed the 原文 → 译文 example paragraphs: the rules are
        # already operational and the examples were redundant prompt weight.
        for style in ("default", "nsfw"):
            with self.subTest(style=style):
                text = "\n".join(self.prompts.get(
                    f"translator.system_prompts.{style}", []))
                self.assertNotIn("例子（原文 → 译文）", text)
                self.assertNotIn(" → ", text)

    def test_default_prompt_has_operational_comprehension_steps(self):
        text = "\n".join(self.prompts.get(
            "translator.system_prompts.default", []))
        for token in (
            "谁对谁做了什么",
            "修饰语",
            "代词",
            "省略",
            "否定",
            "数量",
            "原文含糊",
            "不补性别",
            "自检",
        ):
            with self.subTest(token=token):
                self.assertIn(token, text)

    def test_nsfw_prompt_forces_source_level_explicitness(self):
        text = "\n".join(self.prompts.get(
            "translator.system_prompts.nsfw", []))
        for token in (
            "成人尺度",
            "绝不变软",
            "不用“那里、下面、私密、结合、云雨、亲密”",
            "原文露骨就用中文成人文本里真实会用的说法",
            "乳房写“奶子、乳肉、乳头、奶头、乳晕”",
            "男性生殖器写“鸡巴、肉棒、肉屌、龟头、睾丸、卵蛋”",
            "女性生殖器写“屄、骚屄、小穴、阴唇、阴蒂”",
            "性交写“肏、爆肏、抽插、插入、打桩”",
            "“肏”不写成“操”",
            "不淡出",
            "不概括",
            "保留喘息、呻吟、气息、体液",
            "不得把未拒绝推断为同意",
        ):
            with self.subTest(token=token):
                self.assertIn(token, text)

    def test_nsfw_prompt_drops_clinical_penis_word(self):
        text = "\n".join(self.prompts.get(
            "translator.system_prompts.nsfw", []))
        self.assertNotIn("阴茎", text)

    def test_nsfw_prompt_borrows_oily_style_vocabulary(self):
        text = "\n".join(self.prompts.get(
            "translator.system_prompts.nsfw", []))
        for token in (
            "把玩、揉捏、抠挖、软糯、黏腻、油亮",
            "拟声词（噗嗤、啪啪、啾噜、咕嘟）照写",
            "贬低、畜化、物化称呼（母猪、雌畜、肉便器之类）只在源文有对应说法时使用",
        ):
            with self.subTest(token=token):
                self.assertIn(token, text)

    def test_nsfw_prompt_keeps_insult_terms_as_address(self):
        text = "\n".join(self.prompts.get(
            "translator.system_prompts.nsfw", []))
        for token in (
            "cunt、bitch 等用作骂语称呼而非指器官时",
            "不加源文没有的“肏”",
            "filthy、dirty 按本义译",
        ):
            with self.subTest(token=token):
                self.assertIn(token, text)

    def test_nsfw_prompt_is_conditional_and_does_not_sexualize_benign_text(self):
        text = "\n".join(self.prompts.get(
            "translator.system_prompts.nsfw", []))
        self.assertIn("仅当源文确有成人内容时才进入成人尺度", text)
        self.assertIn("普通、任务或界面文本保持普通，不性化", text)

    def test_built_prompt_keeps_format_anchor_last_after_style_rules(self):
        builder = PromptBuilder(self.prompts, _Config())
        for style in ("default", "nsfw"):
            with self.subTest(style=style):
                system, _user = builder.build(
                    "Wait here.", {}, prompt_style=style,
                    context_hint={"text_kind": "dialogue"},
                )
                self.assertEqual(
                    "格式锚点",
                    system.rstrip().splitlines()[-1][:4],
                )

    def test_batch_system_keeps_batch_anchor_last(self):
        builder = PromptBuilder(self.prompts, _Config())
        system, _user = builder.build_batch(
            [{"id": 0, "text": "Health", "context_hint": {"text_kind": "ui"}}],
            prompt_style="default",
        )
        self.assertIn("批量输出锚点", system.rstrip().splitlines()[-1])

    def test_missing_prompt_files_preserve_configured_target_language(self):
        class MissingPrompts:
            def get(self, key, default=None):
                return default

        class TargetConfig:
            def __init__(self, target):
                self.target = target

            def get(self, section, key, default=None):
                if (section, key) == ("general", "target_language"):
                    return self.target
                return default

        for code, name in (("zh-Hant", "Traditional Chinese"), ("fr", "French")):
            with self.subTest(code=code):
                builder = PromptBuilder(MissingPrompts(), TargetConfig(code))
                for system, user in (
                    builder.build("Open the door.", {}),
                    builder.build_batch([{"id": 0, "text": "Open the door."}]),
                ):
                    self.assertIn(name, system)
                    self.assertIn(name, user)
                    self.assertNotIn("简体中文", system)
                    self.assertNotIn("译成中文", user)
                    self.assertNotIn("{target_language}", system + user)

    def test_built_short_ui_prompt_stays_bounded(self):
        builder = PromptBuilder(self.prompts, _Config())
        for style, limit in (("default", 1600), ("nsfw", 2000)):
            with self.subTest(style=style):
                system, user = builder.build(
                    "Health", {}, prompt_style=style,
                    context_hint={"text_kind": "ui"},
                )
                self.assertLessEqual(len(system) + len(user), limit)

    def test_tiny_glossary_budget_keeps_required_terms_in_single_and_batch(self):
        class TinyGlossaryBudget(_Config):
            def get(self, section, key, default=None):
                if (section, key) == ("rag", "glossary_context_max_chars"):
                    return 1
                return default

        builder = PromptBuilder(self.prompts, TinyGlossaryBudget())
        source = "Go to Whiterun and find the watch."
        terms = {"Whiterun": "白漫城", "Watch": "腕表"}
        meta = {"Whiterun": {"domain": "location"}}
        prompts = (
            builder.build(source, terms, rich_meta=meta),
            builder.build_batch([{"id": 0, "text": source, "matched_terms": terms,
                                  "rich_meta": meta}]),
        )
        for mode, (_, user) in zip(("single", "batch"), prompts):
            with self.subTest(mode=mode):
                packet = user.split("<<<GLOSSARY_DATA>>>", 1)[1].split("<<<END_GLOSSARY_DATA>>>", 1)[0]
                self.assertIn("必用术语", packet)
                self.assertIn("Whiterun -> 白漫城", packet)
                self.assertNotIn("Watch -> 腕表", packet)


if __name__ == "__main__":
    unittest.main()
