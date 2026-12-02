import os
import re
from typing import Any, Callable, Optional

from src.config.manager import ConfigManager
from src.logging_helper import emit as log_emit
from src.safe_xml import (
    SaveConflictError,
    StaleNodeError,
    XmlDocumentLayout,
    assert_node_current,
    capture_loaded_xml_layout,
    etree,
    parse_xml_file,
    save_xml_document,
)
from src.xml_content import (
    get_node_inner_content,
    insert_child_like_siblings,
    node_has_child_elements,
    node_uses_escaped_markup,
    normalize_escaped_markup_dest,
    preserve_outer_markup,
    set_node_inner_content,
    set_node_text_content,
)

_INLINE_MARKUP_TAGS = frozenset({"b", "i", "u", "em", "strong", "font", "br", "span", "sub", "sup", "small", "big", "a"})  # 译文含白名单标签才走混合内容
_TAG_NAME_RE = re.compile(r"</?\s*([A-Za-z_][\w:.-]*)[^<>]*?/?>", re.DOTALL)


def _local_name(tag: Any) -> str:
    if not isinstance(tag, str):  # 注释/PI的tag非str，直接过滤
        return ""
    if "}" in tag:  # 剥离{uri}命名空间
        tag = tag.rsplit("}", 1)[-1]
    if ":" in tag:  # 剥离前缀兼容带前缀标签
        tag = tag.rsplit(":", 1)[-1]
    return tag


def _iter_by_localname(root: Any, name: str):  # type: ignore[no-untyped-def]
    # 大小写+命名空间不敏感遍历
    want = str(name or "").strip().lower()
    for node in root.iter():
        if _local_name(getattr(node, "tag", "")).lower() == want:
            yield node


def _find_child(parent: Any, *names: str) -> Optional[Any]:
    # 大小写+命名空间不敏感查找首个子元素
    if parent is None:
        return None
    wants = {str(n or "").strip().lower() for n in names}
    for child in parent:
        if not isinstance(getattr(child, "tag", None), str):  # 注释/PI过滤
            continue
        if _local_name(child.tag).lower() in wants:
            return child
    return None


def _decode_translation_text(value: Any) -> str:
    if value is None:  # None归一化后再判
        return ""
    if isinstance(value, bytes):  # bytes译文先decode
        try:
            return value.decode("utf-8")
        except Exception:
            return value.decode("utf-8", errors="replace")
    return str(value)


def _has_whitelisted_markup(text: str) -> bool:
    # 以译文是否含白名单标签为准，而非源形状
    if not text or "<" not in text:
        return False
    for m in _TAG_NAME_RE.finditer(text):
        if (m.group(1) or "").rsplit(":", 1)[-1].lower() in _INLINE_MARKUP_TAGS:
            return True
    return False


def _config_manager():
    try:
        return ConfigManager()
    except Exception:
        return None


class ESPXMLProcessor:
    """ESP-ESM Translator XML (``<ESP><ORIGINAL/><TRADUIT/></ESP>``) processor.

    Byte fidelity (X-01) matches :class:`src.xml_processor.XMLProcessor`:
    ``load_file`` records sha256/declaration/BOM/newline/trailing/encoding, an
    unchanged document is never rewritten unless it has legacy element
    destinations paired with escaped source markup; a modified document keeps
    those byte-level traits. CDATA ``<TRADUIT>`` keeps text semantics (X-05), new
    ``<TRADUIT>`` nodes follow sibling indentation (X-06), a node from a
    previous load raises ``StaleNodeError`` (X-11), and load failures report the
    real reason through ``load_failed`` (X-10).
    """

    def __init__(self, load_failed: Optional[Callable[[str], None]] = None):
        self.tree: Optional[Any] = None
        self.root: Optional[Any] = None
        self.file_path: Optional[str] = None
        self.layout: Optional[XmlDocumentLayout] = None
        self.original_sha256: str = ""
        self.last_load_error: str = ""
        self.last_save_error: str = ""
        self.last_save_conflict = False
        self.last_save_warnings: list[str] = []  # X-01 编码回退等提示，供GUI展示
        self._dirty = False
        self.load_failed = load_failed  # X-10 失败原因回调

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    def load_file(
        self, file_path: str, load_failed: Optional[Callable[[str], None]] = None, *, parsed_tree: Optional[Any] = None
    ) -> bool:
        """Record the byte layout and optionally reuse a tree from ``parse_xml_file``."""
        cleaned = str(file_path or "").strip()  # 路径strip
        self.tree = None  # 先清空防旧状态污染
        self.root = None
        self.file_path = None
        self.layout = None
        self.original_sha256 = ""
        self.last_load_error = ""
        self._dirty = False
        callback = load_failed if load_failed is not None else self.load_failed
        try:
            tree = parse_xml_file(cleaned) if parsed_tree is None else parsed_tree
            layout = capture_loaded_xml_layout(cleaned, tree)
            root = tree.getroot()
        except Exception as e:
            message = str(e).strip() or e.__class__.__name__
            self.last_load_error = message
            log_emit(None, _config_manager(), "ERROR", f"Error loading ESP-ESM Translator XML: {message}", exc=e,
                     module="esp_xml_processor", func="load_file")
            if callback is not None:
                try:
                    callback(message)  # X-10 传可读原因而非只说False
                except Exception:
                    pass
            return False
        self.tree = tree
        self.root = root
        self.file_path = cleaned
        self.layout = layout  # X-01 记录原始字节特征
        self.original_sha256 = layout.sha256
        return True

    def get_strings(self):
        if self.root is None or self.tree is None:  # 未加载抛错而非空生成器
            raise RuntimeError("ESP XML file not loaded")
        return self._iter_strings()

    def _iter_strings(self):
        missing_original = 0  # 缺ORIGINAL计数
        for esp_node in _iter_by_localname(self.root, "ESP"):
            if self._should_skip_entry(esp_node):
                continue

            original_node = _find_child(esp_node, "ORIGINAL")
            if original_node is None:
                missing_original += 1
                continue

            source_text = get_node_inner_content(original_node, etree)
            traduit_node = _find_child(esp_node, "TRADUIT")
            dest_text = get_node_inner_content(traduit_node, etree) if traduit_node is not None else ""
            yield esp_node, self._build_id_text(esp_node), source_text, dest_text
        if missing_original:  # 缺ORIGINAL记WARNING
            log_emit(None, _config_manager(), "WARNING", f"Skipped {missing_original} <ESP> without <ORIGINAL>", module="esp_xml_processor", func="get_strings")

    def update_dest(self, esp_node, translation: str, overwrite: bool = False) -> bool:
        """Write *translation* into ``<TRADUIT>``; return True if changed.

        X-05 CDATA text semantics, X-06 sibling indentation / no node for empty
        translations and X-11 stale-node rejection all behave like
        :meth:`XMLProcessor.update_dest`.
        """
        assert_node_current(esp_node, self.root)  # X-11 旧树节点拒绝
        traduit_node = _find_child(esp_node, "TRADUIT")
        safe_translation = _decode_translation_text(translation)
        created = False
        if traduit_node is None:
            if not safe_translation.strip():
                return False  # X-06 空译文不建节点
            traduit_node = insert_child_like_siblings(esp_node, "TRADUIT", etree)
            created = True

        existing_content = get_node_inner_content(traduit_node, etree)
        existing_has_children = node_has_child_elements(traduit_node)
        original_node = _find_child(esp_node, "ORIGINAL")
        original_content = (
            get_node_inner_content(original_node, etree)
            if original_node is not None else ""
        )
        source_markup_tags = set(_INLINE_MARKUP_TAGS)
        if original_node is not None:
            source_markup_tags.update(
                _local_name(getattr(child, "tag", "")).lower()
                for child in original_node.iter()
                if isinstance(getattr(child, "tag", None), str)
            )
        safe_translation = preserve_outer_markup(
            original_content,
            safe_translation,
            etree,
            allowed_tags=source_markup_tags,
        )
        if not (overwrite or not str(existing_content or "").strip()):  # 空白统一视为空
            return False
        try:
            # Source text markup takes precedence over legacy child destinations.
            if node_uses_escaped_markup(original_node, etree):
                set_node_inner_content(traduit_node, safe_translation, etree, text_only=True)
            elif (
                node_has_child_elements(original_node)
                or existing_has_children
                or _has_whitelisted_markup(safe_translation)
            ):
                set_node_inner_content(traduit_node, safe_translation, etree)
            else:
                set_node_text_content(traduit_node, safe_translation, etree)
        except Exception:
            if created:  # 新建的TRADUIT写入失败时回滚，避免留下空节点
                try:
                    esp_node.remove(traduit_node)
                except Exception:
                    pass
            raise  # P0-04 向上抛错，由调用方标记该行失败

        changed = (
            created
            or get_node_inner_content(traduit_node, etree) != existing_content
            or node_has_child_elements(traduit_node) != existing_has_children
        )
        if changed:
            self._dirty = True
        return changed

    def set_dest(self, esp_node, translation: str) -> bool:
        """M-09 alias with explicit overwrite semantics: always replace."""
        return self.update_dest(esp_node, translation, overwrite=True)

    def mark_dirty(self) -> None:
        """Flag the tree as modified when it was edited outside ``update_dest``."""
        self._dirty = True

    def save_file(self, output_path=None, *, force: bool = False) -> bool:
        """Save with byte fidelity; only ``force`` may overwrite an external edit."""
        self.last_save_conflict = False
        self.last_save_error = ""
        self.last_save_warnings = []
        if self.tree is None or self.layout is None or not self.file_path:
            self.last_save_error = "没有已加载的 ESP XML 文件可保存。"
            return False
        try:
            target = str(self.file_path if output_path is None else output_path).strip()
            if not target:
                self.last_save_error = "未指定 ESP XML 保存路径。"
                return False
            for esp_node in _iter_by_localname(self.root, "ESP"):
                if normalize_escaped_markup_dest(
                    _find_child(esp_node, "ORIGINAL"), _find_child(esp_node, "TRADUIT"), etree
                ):
                    self._dirty = True
            new_layout, warnings = save_xml_document(
                target, self.file_path, self.tree, self.layout, dirty=self._dirty, force=force
            )
        except SaveConflictError as exc:
            self.last_save_conflict = True
            self.last_save_error = str(exc)
            return False
        except Exception as exc:
            self.last_save_error = f"保存 ESP XML 文件失败：{exc}"
            log_emit(None, _config_manager(), "ERROR", self.last_save_error, exc=exc,
                     module="esp_xml_processor", func="save_file")
            return False
        self.file_path = target
        self.layout = new_layout
        self.original_sha256 = new_layout.sha256
        self._dirty = False
        self.last_save_warnings = warnings
        for message in warnings:
            log_emit(None, _config_manager(), "WARNING", message, module="esp_xml_processor", func="save_file")
        return True

    @staticmethod
    def _node_text(parent, tag_name: str) -> str:
        child = _find_child(parent, tag_name)  # 大小写+命名空间不敏感
        if child is None or child.text is None:
            return ""
        return str(child.text).strip()  # ID strip

    def _build_id_text(self, esp_node) -> str:
        parts = []
        edid = self._node_text(esp_node, "EDID")
        record_id = self._node_text(esp_node, "ID")
        group = self._node_text(esp_node, "GRUP")
        field_name = self._node_text(esp_node, "CHAMP")

        if edid:
            parts.append(edid)
        elif record_id:
            parts.append(record_id)

        if field_name:
            parts.append(field_name)
        if not edid and group:
            parts.append(group)
        elif group and group not in parts:
            parts.append(group)
        if record_id and record_id not in parts:
            parts.append(record_id)

        return " | ".join(part for part in parts if part)

    def get_entry_context(self, esp_node) -> dict[str, str]:
        """Return structured metadata that can guide translation style and caching."""
        context = {
            "file_type": "esp_xml",
            "editor_id": self._node_text(esp_node, "EDID"),
            "form_id": self._node_text(esp_node, "ID"),
            "record_type": self._node_text(esp_node, "GRUP").upper(),
            "field_type": self._node_text(esp_node, "CHAMP").upper(),
        }
        if self.file_path:
            context["source_file"] = os.path.basename(self.file_path)
        return {key: value for key, value in context.items() if value}

    def _should_skip_entry(self, esp_node) -> bool:
        group = self._node_text(esp_node, "GRUP").upper()
        record_id = self._node_text(esp_node, "ID")
        if group == "TES4" and record_id == "00000000":
            return True
        return False
