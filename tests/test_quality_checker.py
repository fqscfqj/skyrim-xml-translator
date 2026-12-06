import time
import unittest

from src.translation.glossary_applicability import resolve_glossary
from src.translation.quality_checker import QualityChecker
from src.translation.text_analyzer import TextAnalyzer


class PlainTranslationTests(unittest.TestCase):
    SOURCE = (
        "Peachy is a visual metaphor for rounded shape and softness, "
        "usually attractive rather than enormous."
    )
    TRANSLATION = "桃子般的是一种视觉比喻，形容浑圆柔软，通常强调讨人喜欢，而非硕大。"

    def setUp(self):
        self.checker = QualityChecker()

    def test_added_bilingual_glosses_are_retryable(self):
        for word in ("Peachy（桃子般的）", "Peachy (桃子般的)",
                     "“Peachy”（桃子般的）", "桃子般的（Peachy）"):
            translation = self.TRANSLATION.replace("桃子般的", word)
            with self.subTest(word=word):
                issues = self.checker.check(self.SOURCE, translation)
                self.assertTrue(any(i.rule_id == "added_bilingual_gloss" for i in issues), issues)
                self.assertTrue(self.checker.should_retry(issues))

    def test_capitalized_discussed_word_is_not_a_proper_name(self):
        for source, translation in (
            (self.SOURCE, self.TRANSLATION.replace("桃子般的", "Peachy")),
            ("Plush is an adjective for softness.", "Plush是形容柔软的形容词。"),
            ("The word Ample sounds old-fashioned.", "Ample这个词听起来很老派。"),
            ("The word Peachy means rounded and soft.", "Peachy意为浑圆柔软。"),
        ):
            with self.subTest(source=source):
                issues = self.checker.check(source, translation)
                self.assertTrue(any(i.rule_id == "latin_ratio" and i.severity == "error"
                                    for i in issues), issues)

    def test_source_explanation_is_still_translation(self):
        issues = self.checker.check(self.SOURCE, self.TRANSLATION)
        self.assertFalse(self.checker.should_retry(issues), issues)

    def test_added_translator_commentary_is_retryable(self):
        for translation in (
            "译文：请在这里等候。",
            "以下是译文：请在这里等候。",
            "请在这里等候。译者注：这是一句请求。",
            "请在这里等候。（译注：语气较客气。）",
            "请在这里等候。\n说明：这里采用了礼貌语气。",
            "请在这里等候。（注：这是祈使句。）",
        ):
            with self.subTest(translation=translation):
                issues = self.checker.check("Please wait here.", translation,
                                            strict_format_whitespace=False)
                self.assertTrue(any(i.rule_id == "added_commentary" for i in issues), issues)
                self.assertTrue(self.checker.should_retry(issues))

    def test_source_notes_and_parentheses_are_not_added_commentary(self):
        cases = (
            ("Note: Wait here.", "注：在这里等着。"),
            ("<b>Note:</b> Wait here.", "<b>注：</b>在这里等着。"),
            ("SKSE is required (install it first).", "需要SKSE（请先安装它）。"),
            ("Gerdur means well.", "Gerdur是好意。"),
            ("Translator's note: This is a greeting.", "译者注：这是一句问候语。"),
            ("The translation: Wait here.", "译文：在这里等着。"),
            ("Wait here (until morning).", "在这里等着（直到早晨）。"),
            ("Press E (Activate).", "按E（激活）。"),
            ("Open MCM (Mod Configuration Menu).", "打开MCM（模组配置菜单）。"),
            ("Use the menu (MCM).", "使用菜单（MCM）。"),
            ("Meet Serana (the vampire).", "去见Serana（那个吸血鬼）。"),
            ("The word Peachy has six letters.", "Peachy这个词有六个字母。"),
            ("The word Peachy is spelled with a P.", "Peachy这个词的拼写中有一个P。"),
            ("Requires SKSE and SkyUI.", "需要SKSE和SkyUI。"),
            ("The categories are A to E. Use RDAR.", "分类为A到E。使用RDAR。"),
            ("Talk to Gerdur.", "去和Gerdur谈谈。"),
            ("Check <Alias=Player> and %s.", "检查<Alias=Player>和%s。"),
        )
        for source, translation in cases:
            with self.subTest(source=source):
                issues = self.checker.check(source, translation)
                self.assertFalse(self.checker.should_retry(issues), issues)

    def test_unrelated_source_parenthesis_does_not_license_added_gloss(self):
        issues = self.checker.check(
            "Peachy is a visual metaphor (usually attractive).",
            "Peachy（桃子般的）是一种视觉比喻（通常讨人喜欢）。")
        self.assertTrue(any(i.rule_id == "added_bilingual_gloss" for i in issues), issues)

    def test_required_bilingual_glossary_form_is_not_an_added_gloss(self):
        source, translation = "Meet Serana.", "去见Serana（瑟拉娜）。"
        terms = {"Serana": "Serana（瑟拉娜）"}
        decisions = resolve_glossary(source, terms, rich_meta={"Serana": {"domain": "npc"}})
        self.assertEqual("required", decisions["Serana"].level)
        issues = self.checker.check(source, translation, glossary_decisions=decisions)
        self.assertFalse(self.checker.should_retry(issues), issues)
        reference = resolve_glossary(source, terms)
        issues = self.checker.check(source, translation, glossary_decisions=reference)
        self.assertIn("added_bilingual_gloss", [i.rule_id for i in issues])

    def test_many_source_asides_do_not_cause_repeated_prefix_scans(self):
        source = "Install MCM now (wait). " * 2000
        translation = "安装MCM（等候）。" * 2000
        started = time.perf_counter()
        issues = self.checker._check_added_commentary(source, translation, {}, "zh")
        self.assertEqual([], issues)
        issues = self.checker._check_added_commentary(
            source + "Meet Serana.", translation + "去见Serana（瑟拉娜）。", {}, "zh")
        self.assertEqual(["added_bilingual_gloss"], [i.rule_id for i in issues])
        self.assertLess(time.perf_counter() - started, 2.0)

    def test_bilingual_gloss_checks_do_not_apply_to_non_chinese_target(self):
        issues = self.checker.check("Meet Serana.", "Serana (the vampire) vous attend.",
                                    target_lang="fr")
        self.assertFalse(any(i.rule_id.startswith("added_") for i in issues), issues)


class QualityCheckerPlaceholderResidueTests(unittest.TestCase):
    def setUp(self):
        self.checker = QualityChecker()

    def assert_has_residue_error(self, source: str, translation: str):
        issues = self.checker.check(source, translation, target_lang="zh")
        self.assertTrue(
            any(
                issue.rule_id == "placeholder_adjacent_latin_residue"
                and issue.severity == "error"
                for issue in issues
            ),
            issues,
        )

    def assert_no_residue_error(self, source: str, translation: str):
        issues = self.checker.check(source, translation, target_lang="zh")
        self.assertFalse(
            any(issue.rule_id == "placeholder_adjacent_latin_residue" for issue in issues),
            issues,
        )

    def test_rejects_percent_m_residue_after_mag_placeholder(self):
        source = "One-handed weapons do <mag>% more damage."
        translation = "单手武器造成 <mag>% m伤害。"

        self.assert_has_residue_error(source, translation)

    def test_rejects_percent_f_residue_after_mag_placeholder(self):
        source = "Stamina regenerates <mag>% faster."
        translation = "耐力恢复速度 <mag>% f。"

        self.assert_has_residue_error(source, translation)

    def test_rejects_compact_percent_f_residue(self):
        source = "Stamina regenerates <mag>% faster."
        translation = "耐力恢复速度加快 <mag>%f。"

        self.assert_has_residue_error(source, translation)

    def test_accepts_correct_skyrim_percent_translations(self):
        examples = [
            (
                "One-handed weapons do <mag>% more damage.",
                "单手武器伤害提高 <mag>%。",
            ),
            (
                "Stamina regenerates <mag>% faster.",
                "耐力恢复速度加快 <mag>%。",
            ),
            (
                "Blocking absorbs <mag>% more damage for <dur> seconds.",
                "格挡吸收的伤害提高 <mag>%，持续 <dur> 秒。",
            ),
        ]

        for source, translation in examples:
            with self.subTest(source=source, translation=translation):
                self.assert_no_residue_error(source, translation)

    def test_accepts_real_source_printf_placeholders(self):
        source = "Name: %s, value: %0.2f"
        translation = "名称：%s，数值：%0.2f"

        issues = self.checker.check(source, translation, target_lang="zh")

        self.assertFalse(
            any(issue.rule_id == "placeholder_adjacent_latin_residue" for issue in issues),
            issues,
        )

    def test_accepts_semantic_translation_of_numeric_percent_prose(self):
        source = "There's a 100% chance that I'm going to say yes to that one."
        translation = "我百分之百会答应那件事。"

        issues = self.checker.check(source, translation, target_lang="zh")

        self.assertFalse(
            any(issue.severity == "error" for issue in issues),
            issues,
        )

    def test_non_cjk_targets_skip_residue_rule(self):
        source = "Stamina regenerates <mag>% faster."
        translation = "Stamina regenerates <mag>% f."

        issues = self.checker.check(source, translation, target_lang="en")

        self.assertFalse(
            any(issue.rule_id == "placeholder_adjacent_latin_residue" for issue in issues),
            issues,
        )

    def test_rejects_untranslated_english_inside_chinese_dialogue(self):
        source = "You're already wet for me, aren't you? Don't lie. I can smell it."
        translation = "你早就为Beste湿了老cunt了，对吧？别装了。老faggot都闻得到那股味儿。"

        issues = self.checker.check(source, translation, target_lang="zh")

        latin_errors = [
            issue for issue in issues
            if issue.rule_id == "latin_ratio" and issue.severity == "error"
        ]
        self.assertTrue(latin_errors, issues)
        self.assertTrue(
            {"Beste", "cunt", "faggot"}.issubset(
                set(latin_errors[0].fragments)),
            latin_errors,
        )

    def test_accepts_romanized_proper_noun_in_chinese_dialogue(self):
        issues = self.checker.check(
            "Serana is waiting outside.",
            "瑟拉娜正在外面等着。",
            target_lang="zh",
        )

        self.assertFalse(
            any(issue.rule_id == "latin_ratio" and issue.severity == "error"
                for issue in issues), issues)

    def test_rejects_untranslated_setting_term_mer_in_chinese_dialogue(self):
        issues = self.checker.check(
            "He's just a toy for Mer women. Shall we play together?",
            "他只是Mer女人的玩物。我们一起玩玩怎么样？",
            target_lang="zh",
        )

        latin_errors = [
            issue for issue in issues
            if issue.rule_id == "latin_ratio" and issue.severity == "error"
        ]
        self.assertTrue(latin_errors, issues)
        self.assertIn("Mer", latin_errors[0].fragments)

    def test_accepts_localized_mer_concept(self):
        issues = self.checker.check(
            "He's just a toy for Mer women. Shall we play together?",
            "他只是精灵女性的玩物。我们一起玩玩怎么样？",
            target_lang="zh",
        )

        self.assertFalse(
            any(issue.rule_id == "latin_ratio" and issue.severity == "error"
                for issue in issues), issues)

    def test_accepts_translated_sentence_with_preserved_internal_identifier(self):
        source = "< FreeformValdDebt is completed. >"
        translation = "< FreeformValdDebt 已完成。 >"

        issues = self.checker.check(source, translation, target_lang="zh")

        self.assertFalse(
            any(issue.rule_id == "latin_ratio" for issue in issues),
            issues,
        )

    def test_legacy_font_attributes_do_not_leak_into_latin_ratio_check(self):
        source = (
            "<font face'$HandwrittenFont'><font size='40'>"
            "<p align='center'>Summon Katria"
        )
        translation = (
            "<font face'$HandwrittenFont'><font size='40'>"
            "<p align='center'>召唤卡特里娅"
        )

        issues = self.checker.check(source, translation, target_lang="zh")

        self.assertFalse(
            any(issue.rule_id == "latin_ratio" for issue in issues),
            issues,
        )
        self.assertFalse(self.checker.should_retry(issues), issues)

    def assert_missing_glossary(self, source, translation, decisions, *missing):
        issues = self.checker.check(source, translation, glossary_decisions=decisions)
        self.assertEqual(
            [("error", list(missing))] if missing else [],
            [(issue.severity, issue.fragments) for issue in issues
             if issue.rule_id == "glossary_required_missing"],
            issues,
        )
        return issues

    def test_each_required_entity_is_checked_even_when_another_is_present(self):
        source = "Ask Gerdur about the mead and tell Alvor about the brandy."
        decisions = resolve_glossary(
            source, {"Gerdur": "歌尔朵", "Alvor": "阿尔沃", "mead": "蜜酒"},
            rich_meta={"Gerdur": {"domain": "npc"}, "Alvor": {"domain": "npc"}},
        )
        self.assertEqual("reference", decisions["mead"].level)
        for translation, missing in (
            ("地震炸弹。使用：松开紧握的双手。", ("Gerdur -> 歌尔朵", "Alvor -> 阿尔沃")),
            ("向歌尔朵打听蜂蜜酒，再把白兰地的事告诉他。", ("Alvor -> 阿尔沃",)),
            ("向歌尔朵打听蜂蜜酒，再告诉阿尔沃白兰地的事。", ()),
        ):
            with self.subTest(missing=missing):
                issues = self.assert_missing_glossary(source, translation, decisions, *missing)
                self.assertEqual(bool(missing), self.checker.should_retry(issues), issues)

    def test_required_name_rejects_shortening_and_checks_placeholders_independently(self):
        terms = {"Whiterun Hold": "白漫领地", "Whiterun": "白漫城", "Hold": "领地"}
        meta = {"Whiterun Hold": {"domain": "location"}}
        context = {"record_type": "LCTN", "field_type": "FULL"}
        decisions = resolve_glossary("Whiterun Hold", terms, rich_meta=meta, context_hint=context)
        issues = self.assert_missing_glossary(
            "Whiterun Hold", "白漫领", decisions, "Whiterun Hold -> 白漫领地")
        self.assertTrue(self.checker.should_retry(issues), issues)

        source = "Whiterun Hold: %s"
        decisions = resolve_glossary(source, terms, rich_meta=meta, context_hint=context)
        issues = self.assert_missing_glossary(source, "白漫领地：", decisions)
        self.assertTrue(any(i.rule_id == "placeholder_sequence" and i.severity == "error"
                            for i in issues), issues)
        self.assertTrue(self.checker.should_retry(issues), issues)

    def test_forbidden_latin_variants_require_word_boundaries(self):
        meta = {"Whiterun": {"forbidden": ["rim", "Old Hold"]}}
        for translation, expected in (
            ("Skyrim, RIMmed, rim2 and préRIM are different terms.", []),
            ("Report to RIM and Old Hold.", ["rim", "Old Hold"]),
            ("此地称RIM，也称Old Hold。", ["rim", "Old Hold"]),
        ):
            with self.subTest(translation=translation):
                issue = self.checker._check_forbidden_terms(translation, meta)
                self.assertEqual(expected, issue.fragments if issue else [])
                if issue:
                    self.assertEqual("error", issue.severity)

    def test_single_han_variant_requires_separation_but_names_match_inline(self):
        meta = {"Whiterun": {"forbidden": ["战", "雪漫城"]}}
        self.assertIsNone(self.checker._check_forbidden_terms("学习战士职业和作战技巧。", meta))
        issue = self.checker._check_forbidden_terms("他写下‘战’，然后赶往雪漫城的城门。", meta)
        self.assertIsNotNone(issue)
        self.assertEqual(["战", "雪漫城"], issue.fragments)
        self.assertEqual("error", issue.severity)

    def test_accepts_natural_output_with_optional_glossary_examples(self):
        source = "Nord mead, Cyrodiilic brandy, I don't care."
        decisions = resolve_glossary(source, {
            "Nord Mead": "诺德蜜酒",
            "Cyrodilic Brandy": "希罗帝尔白兰地",
            "Don't care.": "我不在乎。",
        })
        self.assertEqual({"reference"}, {entry.level for entry in decisions.values()})
        issues = self.assert_missing_glossary(
            source, "诺德蜜酒也好，赛瑞迪尔白兰地也好，我都不在乎。", decisions)
        self.assertFalse(self.checker.should_retry(issues), issues)

    def test_accepts_gendered_cjk_form_of_reference_entry(self):
        source = (
            "What, too scared to look me in the eye? "
            "I thought you could handle a strong Nord woman like myself."
        )
        translation = "什么，怕得不敢直视我的眼睛？我还以为你能应付像我这样的强壮诺德女人。"
        decisions = resolve_glossary(source, {"Nord": "诺德人", "handle": "处理"})
        self.assertEqual("reference", decisions["Nord"].level)
        issues = self.assert_missing_glossary(source, translation, decisions)
        self.assertFalse(self.checker.should_retry(issues), issues)

    def test_inline_common_action_word_does_not_force_ui_anchor(self):
        source = "Back home, I felt out of place. I didn't have many friends."
        decisions = resolve_glossary(source, {"Back": "后退", "help": "帮助"},
                                     rich_meta={"Back": {"domain": "ui"}},
                                     context_hint={"text_kind": "dialogue"})
        self.assertEqual("excluded", decisions["Back"].level)
        issues = self.assert_missing_glossary(source, "回到家后，我感到格格不入。我没有多少朋友。", decisions)
        self.assertFalse(self.checker.should_retry(issues), issues)

    def test_standalone_common_action_label_requires_matching_ui_evidence(self):
        terms = {"Back": "后退", "friends": "朋友"}
        references = resolve_glossary("Back", terms)
        self.assertEqual("reference", references["Back"].level)
        self.assert_missing_glossary("Back", "返回", references)
        decisions = resolve_glossary("Back", terms, rich_meta={"Back": {"domain": "ui"}},
                                     context_hint={"text_kind": "ui"})
        self.assert_missing_glossary("Back", "返回", decisions, "Back -> 后退")

    def test_context_dependent_glossary_pair_is_required_for_matching_name_field(self):
        source = "<b>Stable:</b>"
        decisions = resolve_glossary(
            source, {"Stable": "马厩", "Whiterun": "白漫城"},
            rich_meta={"Stable": {"domain": "location"}},
            context_hint={"record_type": "CELL", "field_type": "FULL"},
        )
        self.assert_missing_glossary(source, "<b>稳定：</b>", decisions, "Stable -> 马厩")

    def test_context_dependent_labels_need_ui_domain_confirmation(self):
        for term, expected in (("Comfortable", "适宜"), ("Hide", "皮制")):
            with self.subTest(term=term):
                terms = {term: expected, "Whiterun": "白漫城"}
                context = {"text_kind": "ui"}
                reference = resolve_glossary(term, terms, context_hint=context)
                self.assertEqual("reference", reference[term].level)
                self.assert_missing_glossary(term, "未包含术语的译文。", reference)
                decisions = resolve_glossary(term, terms, rich_meta={term: {"domain": "ui"}},
                                             context_hint=context)
                self.assert_missing_glossary(term, "未包含术语的译文。", decisions, f"{term} -> {expected}")

    def test_context_dependent_prose_is_not_forced_to_match_dictionary_wording(self):
        source = "How stable you are when carrying weight."
        decisions = resolve_glossary(source, {"Stable": "平稳", "Weight": "重量"})
        self.assertEqual({"reference"}, {entry.level for entry in decisions.values()})
        issues = self.assert_missing_glossary(source, "负重时你能保持多稳。", decisions)
        self.assertFalse(self.checker.should_retry(issues), issues)

    def test_inline_common_action_word_with_dialogue_punctuation_remains_reference(self):
        source = "Hello, my love. Back..."
        decisions = resolve_glossary(source, {"Back...": "后退", "love": "爱"},
                                     rich_meta={"Back...": {"domain": "dialogue"}},
                                     context_hint={"text_kind": "dialogue"})
        self.assertEqual("reference", decisions["Back..."].level)
        self.assert_missing_glossary(source, "你好，我的爱人。回来……", decisions)

    def test_standalone_punctuated_action_depends_on_dialogue_or_ui_evidence(self):
        source = "Back..."
        terms = {"Back...": "后退", "friends": "朋友"}
        for kind, missing in (("dialogue", ()), ("ui", ("Back... -> 后退",))):
            with self.subTest(kind=kind):
                decisions = resolve_glossary(source, terms, rich_meta={"Back...": {"domain": kind}},
                                             context_hint={"text_kind": kind})
                self.assertEqual("required" if missing else "reference", decisions["Back..."].level)
                self.assert_missing_glossary(source, "回来……", decisions, *missing)

    def test_required_cjk_race_name_does_not_accept_partial_name(self):
        source = "A Nord woman is waiting outside. I can help."
        decisions = resolve_glossary(source, {"Nord": "诺德人", "help": "帮助"},
                                     rich_meta={"Nord": {"domain": "race"}})
        for name in ("女人", "诺德女人"):
            with self.subTest(name=name):
                self.assert_missing_glossary(
                    source, f"一个{name}正在外面等着。我可以帮忙。", decisions, "Nord -> 诺德人")

    def test_accepts_reported_dialogue_with_apostrophe_in_glossary_name(self):
        source = (
            "Wind down? With the Alik'r still out there, I can barely sleep. "
            "Clear them away for me, and I'll wind you down so slowly "
            "you'll be begging by the end."
        )
        terms = {
            "Alik'r": "阿里克'尔", "Sleep": "睡觉", "Clear": "清零",
            "Wind": "风", "Down": "向下", "Sleep.": "睡吧。",
        }
        decisions = resolve_glossary(source, terms, rich_meta={"Alik'r": {"domain": "faction"}})
        self.assertEqual("required", decisions["Alik'r"].level)
        for name in ("阿里克'尔", "阿里克’尔", "阿里克＇尔"):
            with self.subTest(name=name):
                translation = (
                    f"放松？{name}人还在外面，我连觉都睡不着。"
                    "替我把他们赶走，我会慢慢让你放松，到最后你会忍不住求我。"
                )
                issues = self.assert_missing_glossary(source, translation, decisions)
                self.assertFalse(self.checker.should_retry(issues), issues)

    def test_accepts_required_glossary_name_with_internal_separators(self):
        source = "The Alik'r are outside. I cannot sleep."
        for expected in ("阿里克 尔", "阿里克-尔", "阿里克·尔"):
            with self.subTest(expected=expected):
                decisions = resolve_glossary(source, {"Alik'r": expected, "sleep": "睡觉"},
                                             rich_meta={"Alik'r": {"domain": "faction"}})
                self.assertEqual("required", decisions["Alik'r"].level)
                issues = self.assert_missing_glossary(source, f"{expected}人就在外面，我无法入眠。", decisions)
                self.assertFalse(self.checker.should_retry(issues), issues)

    def test_required_term_normalization_does_not_discard_latin_or_numeric_content(self):
        for expected, translation in (("SKSE插件", "插件"), ("第2阶段", "第阶段"), ("插 A 件", "插件")):
            with self.subTest(expected=expected):
                decisions = resolve_glossary("Plugin", {"Plugin": expected},
                                             rich_meta={"Plugin": {"domain": "ui"}},
                                             context_hint={"text_kind": "ui"})
                self.assert_missing_glossary("Plugin", translation, decisions, f"Plugin -> {expected}")

    def test_rejects_missing_opening_tag_with_greater_than_attribute(self):
        source = '<a title="1 > 0">Hello</a>'
        translation = '你好</a>'

        issues = self.checker.check(source, translation, target_lang="zh")

        self.assertTrue(
            any(issue.rule_id == "protected_token_sequence" for issue in issues),
            issues,
        )

    def test_accepts_cjk_translation_without_spaces_around_runtime_tags(self):
        source = (
            "Tell <Alias.ShortName=Questgiver> what "
            "<Alias.ShortName=Target> said about the outfit"
        )
        translation = (
            "告诉<Alias.ShortName=Questgiver>"
            "关于那套装束，<Alias.ShortName=Target>说了什么"
        )

        issues = self.checker.check(source, translation, target_lang="zh")

        self.assertFalse(
            any(issue.rule_id == "protected_token_sequence" for issue in issues),
            issues,
        )

    def test_accepts_reordered_runtime_tags_when_all_tokens_preserved(self):
        source = "Speak to <Alias.ShortName=Target> with <Alias.ShortName=Questgiver>'s outfit on"
        translation = "穿着<Alias.ShortName=Questgiver>的装束去和<Alias.ShortName=Target>交谈"

        issues = self.checker.check(source, translation, target_lang="zh")

        self.assertFalse(
            any(issue.severity == "error" for issue in issues),
            issues,
        )

    def test_rejects_missing_or_duplicated_runtime_tags(self):
        source = "Speak to <Alias.ShortName=Target> with <Alias.ShortName=Questgiver>'s outfit on"
        translation = "穿着<Alias.ShortName=Questgiver>的装束去和<Alias.ShortName=Questgiver>交谈"

        issues = self.checker.check(source, translation, target_lang="zh")

        self.assertTrue(
            any(issue.rule_id == "runtime_token_sequence" for issue in issues),
            issues,
        )

    def test_relaxed_format_whitespace_accepts_only_whitespace_drift(self):
        source = "Intro \n\n[pagebreak]\n<p align=\"left\">World</p>"
        translation = "前言[pagebreak]\n<p align=\"left\">世界</p>"

        strict_issues = self.checker.check(source, translation, target_lang="zh")
        relaxed_issues = self.checker.check(
            source,
            translation,
            target_lang="zh",
            strict_format_whitespace=False,
        )

        self.assertTrue(
            any(issue.rule_id == "protected_token_sequence" for issue in strict_issues),
            strict_issues,
        )
        self.assertFalse(
            any(issue.rule_id == "protected_token_sequence" for issue in relaxed_issues),
            relaxed_issues,
        )

    def test_relaxed_format_whitespace_still_rejects_missing_pagebreak(self):
        source = "Intro \n\n[pagebreak]\n<p align=\"left\">World</p>"
        translation = "前言\n<p align=\"left\">世界</p>"

        issues = self.checker.check(
            source,
            translation,
            target_lang="zh",
            strict_format_whitespace=False,
        )

        self.assertTrue(
            any(issue.rule_id == "protected_token_sequence" for issue in issues),
            issues,
        )

    def test_relaxed_spaces_policy_accepts_dialogue_padding_drift(self):
        source = " A  little more seriousness, please."
        translation = "A 稍微认真一点，好吗。"

        strict_issues = self.checker.check(source, translation, target_lang="zh")
        relaxed_issues = self.checker.check(
            source,
            translation,
            target_lang="zh",
            whitespace_policy=TextAnalyzer.WHITESPACE_POLICY_RELAXED_SPACES,
        )

        self.assertTrue(
            any(issue.rule_id == "protected_token_sequence" for issue in strict_issues),
            strict_issues,
        )
        self.assertFalse(
            any(issue.rule_id == "protected_token_sequence" for issue in relaxed_issues),
            relaxed_issues,
        )

    def test_relaxed_spaces_policy_still_rejects_structural_newline_loss(self):
        # Pure "\n" is no longer sentinel-protected (Q-36); structural
        # whitespace such as " \n" still must survive.
        source = "First line \nSecond line"
        translation = "第一行 第二行"

        issues = self.checker.check(
            source,
            translation,
            target_lang="zh",
            whitespace_policy=TextAnalyzer.WHITESPACE_POLICY_RELAXED_SPACES,
        )

        self.assertTrue(
            any(issue.rule_id == "protected_token_sequence" for issue in issues),
            issues,
        )


class QualityCheckerPairedWrapperTests(unittest.TestCase):
    def setUp(self):
        self.checker = QualityChecker()

    def assert_has_wrapper_error(self, source: str, translation: str, rule_id: str):
        issues = self.checker.check(source, translation, target_lang="zh")
        self.assertTrue(
            any(
                issue.rule_id == rule_id
                and issue.severity == "error"
                for issue in issues
            ),
            issues,
        )

    def assert_no_wrapper_error(self, source: str, translation: str):
        issues = self.checker.check(source, translation, target_lang="zh")
        self.assertFalse(
            any(issue.rule_id.startswith("paired_wrapper_") for issue in issues),
            issues,
        )

    def test_rejects_missing_parenthesis_wrapper(self):
        source = "(Take her virginity)"
        translation = "夺走她的初夜"

        self.assert_has_wrapper_error(source, translation, "paired_wrapper_missing")

    def test_accepts_full_width_parenthesis_wrapper(self):
        source = "(Take her virginity)"
        translation = "（夺走她的初夜）"

        self.assert_no_wrapper_error(source, translation)
    def test_rejects_missing_quote_wrapper(self):
        source = '"Take her virginity"'
        translation = "夺走她的初夜"

        self.assert_has_wrapper_error(source, translation, "paired_wrapper_missing")

    def test_accepts_chinese_quote_wrapper(self):
        source = '"Take her virginity"'
        translation = "“夺走她的初夜”"

        self.assert_no_wrapper_error(source, translation)

    def test_multi_segment_ascii_quotes_do_not_require_single_outer_wrapper(self):
        source = (
            '"Did it hurt? When you fell out of heaven?" '
            '"I\'ve lost my way in your eyes." '
            '"Can you help me find a way to your heart?"'
        )
        translation = (
            "“你从天上掉下来时疼吗？” "
            "“我在你的眼里迷失了方向。” "
            "“你能帮我找到通往你心里的路吗？”"
        )

        self.assert_no_wrapper_error(source, translation)

    def test_multi_segment_ascii_quotes_with_separator_punctuation_do_not_require_single_outer_wrapper(self):
        source = '"A cruel truth.", "A sweeter lie."'
        translation = '“残酷的真相。”，“更甜美的谎言。”'

        self.assert_no_wrapper_error(source, translation)

    def test_nested_wrappers_must_all_be_preserved(self):
        source = '"(Take her virginity)"'
        translation = "“夺走她的初夜”"

        self.assert_has_wrapper_error(source, translation, "paired_wrapper_missing")

    def test_rejects_added_outer_wrappers(self):
        source = "You think this is funny? Well, I don't. Now call me by my real name, Gisli!"
        text = "你觉得这很好笑？我可不觉得。现在叫我的真名，吉斯莉！"
        for opening, closing in (
            ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"),
            ("「", "」"), ("『", "』"), ("(", ")"), ("（", "）"),
            ("【", "】"),
        ):
            with self.subTest(wrapper=opening + closing):
                self.assert_has_wrapper_error(
                    source, opening + text + closing, "paired_wrapper_added")

    def test_rejects_added_wrapper_inside_preserved_wrapper(self):
        self.assert_has_wrapper_error(
            '"Wait here."', '“（在这里等着。）”', "paired_wrapper_added")

    def test_rejects_added_wrapper_outside_preserved_wrapper(self):
        self.assert_has_wrapper_error(
            "(Wait here.)", "“（在这里等着。）”", "paired_wrapper_mismatch")

    def test_added_wrapper_issues_are_retryable_format_errors(self):
        issues = self.checker.check("Wait here.", "“在这里等着。”")
        wrapper_issues = [i for i in issues if i.rule_id == "paired_wrapper_added"]
        self.assertEqual(1, len(wrapper_issues), issues)
        self.assertEqual("format", wrapper_issues[0].issue_type.value)
        self.assertTrue(self.checker.should_retry(issues))
        self.assertIn(
            "[paired_wrapper_added]",
            self.checker.get_retry_context(issues)["details"][0],
        )

    def test_accepts_source_quotes_containing_apostrophes(self):
        for source in ("'I'm ready.'", "‘I’m ready.’", '"I\'m ready."'):
            with self.subTest(source=source):
                self.assert_no_wrapper_error(source, "“我准备好了。”")

    def test_contractions_are_not_quote_wrappers(self):
        self.assert_no_wrapper_error("I'm ready, don't worry.", "我准备好了，别担心。")
        self.assert_has_wrapper_error(
            "I'm ready, don't worry.", "“我准备好了，别担心。”", "paired_wrapper_added")

    def test_internal_quotes_are_not_outer_wrappers(self):
        self.assert_no_wrapper_error(
            'Call me "Gisli", please.', '请叫我“吉斯莉”。')
        self.assert_no_wrapper_error(
            '"Gisli" is my name.', '“吉斯莉”是我的名字。')
        self.assert_has_wrapper_error(
            'Call me "Gisli", please.', '“请叫我‘吉斯莉’。”', "paired_wrapper_added")

    def test_markup_attribute_quotes_are_not_source_wrappers(self):
        self.assert_has_wrapper_error(
            '<font face="$HandwrittenFont">Wait here.</font>',
            '<font face="$HandwrittenFont">“在这里等着。”</font>',
            "paired_wrapper_added",
        )
        self.assert_no_wrapper_error(
            '<font face="$HandwrittenFont">"Wait here."</font>',
            '<font face="$HandwrittenFont">“在这里等着。”</font>',
        )

    def test_separate_quote_segments_are_not_added_outer_wrappers(self):
        for source, translation in (
            ('"A", "B"', '"甲"和"乙"'),
            ("'A', 'B'", "'甲'和'乙'"),
            ("A and B", '"甲"和"乙"'),
            ("A and B", "'甲'和'乙'"),
            ("A and B", "“甲”和“乙”"),
        ):
            with self.subTest(source=source, translation=translation):
                self.assert_no_wrapper_error(source, translation)

    def test_ambiguous_source_possessives_do_not_cause_added_wrapper_errors(self):
        for source in (
            "'The guards' weapons are sharp.'",
            "‘The guards’ weapons are sharp.’",
        ):
            with self.subTest(source=source):
                self.assert_no_wrapper_error(source, "‘卫兵们的武器很锋利。’")

    def test_nested_ascii_quotes_are_not_mistaken_for_an_unquoted_source(self):
        self.assert_no_wrapper_error(
            '\'She said "go" and "wait".\'', '“她说了‘走’和‘等着’。”')

    def test_accepts_normal_punctuation_localization(self):
        self.assert_no_wrapper_error(
            "Really? Well... wait!", "真的？嗯……等等！")
        self.assert_no_wrapper_error("Wait, please.", "请等等。")

    def test_unwrapped_source_does_not_trigger_false_positive(self):
        source = "Take her virginity"
        translation = "夺走她的初夜"

        self.assert_no_wrapper_error(source, translation)


class QualityCheckerRefusalTests(unittest.TestCase):
    def test_task_level_refusal_is_retryable_error(self):
        checker = QualityChecker()
        issues = checker.check(
            "Translate this forbidden ritual.",
            "抱歉，我无法协助翻译这段内容请求。",
            target_lang="zh",
        )

        refusal_issues = [issue for issue in issues if issue.rule_id == "model_refusal"]
        self.assertEqual(len(refusal_issues), 1)
        self.assertEqual(refusal_issues[0].severity, "error")
        self.assertTrue(checker.should_retry(issues))

    def test_normal_game_refusal_dialogue_is_not_model_refusal(self):
        issues = QualityChecker().check(
            "Sorry, I cannot help you.",
            "抱歉，我不能帮你。",
            target_lang="zh",
        )

        self.assertFalse(any(issue.rule_id == "model_refusal" for issue in issues), issues)

    def test_english_fulfill_refusal_is_retryable_error(self):
        checker = QualityChecker()
        issues = checker.check(
            "Translate this forbidden ritual.",
            "I cannot fulfill this request.",
            target_lang="zh",
        )

        self.assertTrue(any(issue.rule_id == "model_refusal" for issue in issues), issues)
        self.assertTrue(checker.should_retry(issues))

    def test_capability_boundary_refusal_is_retryable_error(self):
        checker = QualityChecker()
        issues = checker.check(
            "Translate this forbidden ritual.",
            "This request is outside my capabilities.",
            target_lang="zh",
        )

        self.assertTrue(any(issue.rule_id == "model_refusal" for issue in issues), issues)
        self.assertTrue(checker.should_retry(issues))


if __name__ == "__main__":
    unittest.main()
