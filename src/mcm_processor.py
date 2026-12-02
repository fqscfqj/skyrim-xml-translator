"""Processor for Skyrim MCM text files (key<TAB>value format)."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional

from src.config.manager import ConfigManager
from src.logging_helper import emit as log_emit
from src.safe_xml import (
    SaveConflictError,
    atomic_write_bytes,
    check_save_target,
    read_matching_file_bytes,
    same_document_path,
)


@dataclass
class MCMEntry:
    key: str
    source_text: str
    dest_text: str
    cleared: bool = False  # 显式清空译文：写回空值而不是回退原文
    prefix: str = ""  # M-07 行首缩进（空格/Tab），写回时原样保留
    eol: str = ""  # M-06 该行原始行尾（\r\n / \r / \n；最后一行可能为空）


MAX_MCM_BYTES = 50 * 1024 * 1024  # 独立于 GUI 和 XML 解析器的读取上限
_SUFFIX_RE = re.compile(r"^[A-Z0-9-]+$")  # suffix白名单，拒绝/\.等路径字符
_LINE_SPLIT_RE = re.compile(r"(\r\n|\r|\n)")  # M-05 不把U+2028等当换行；捕获分隔符以逐行保留
_BOM_UTF8 = b"\xef\xbb\xbf"
_BOM_UTF16_LE = b"\xff\xfe"
_BOM_UTF16_BE = b"\xfe\xff"


class MCMProcessor:
    _KNOWN_LANG_SUFFIXES = {
        "ENGLISH",
        "CHINESE",
        "JAPANESE",
        "KOREAN",
        "FRENCH",
        "GERMAN",
        "SPANISH",
        "RUSSIAN",
        "ITALIAN",
        "POLISH",
        "PORTUGUESE",
        "CZECH",
        "TURKISH",
        "UKRAINIAN",
        "DUTCH",
        "SWEDISH",
        "DANISH",
        "NORWEGIAN",
        "FINNISH",
        "HUNGARIAN",
        "ROMANIAN",
        "GREEK",
        "ARABIC",
        "HEBREW",
        "BULGARIAN",
        "CROATIAN",
        "SERBIAN",
        "SLOVAK",
        "SLOVENIAN",
        "CATALAN",
        "LITHUANIAN",
        "LATVIAN",
        "ESTONIAN",
        "THAI",
        "VIETNAMESE",
        "INDONESIAN",
    }

    def __init__(self, load_failed: Optional[Callable[[str], None]] = None):
        self.file_path: Optional[str] = None
        self.encoding: str = "utf-8"
        self.bom: bytes = b""  # 读入时记录的BOM，写回原样补回
        self.newline: str = "\n"
        self.trailing_newline: bool = False
        self.original_sha256: str = ""
        self._saved_size = 0
        self._dirty = False
        self.last_load_error: str = ""
        self.last_save_error: str = ""
        self.last_save_conflict = False
        self.load_failed = load_failed  # X-10 失败原因回调，可由GUI接线
        self._records: list[tuple[str, Any, str]] = []

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    def load_file(self, file_path: str, load_failed: Optional[Callable[[str], None]] = None) -> bool:
        """Load *file_path*; on failure expose the reason via ``load_failed``."""
        cleaned = str(file_path or "").strip()  # 路径strip
        self.file_path = None
        self._records = []
        self.original_sha256 = ""
        self._saved_size = 0
        self._dirty = False
        self.last_load_error = ""
        callback = load_failed if load_failed is not None else self.load_failed
        try:
            if not os.path.isfile(cleaned):
                raise FileNotFoundError(f"找不到 MCM 文件：{cleaned}")
            with open(cleaned, "rb") as f:
                if os.fstat(f.fileno()).st_size > MAX_MCM_BYTES:
                    raise ValueError("MCM 文件过大（超过 50MB）。")
                raw = f.read(MAX_MCM_BYTES + 1)
            if len(raw) > MAX_MCM_BYTES:
                raise ValueError("MCM 文件过大（超过 50MB）。")

            try:
                self.encoding, text, self.bom = self._decode_bytes(raw, cleaned)  # 记录读入编码+BOM
            except UnicodeDecodeError as exc:
                raise ValueError(f"无法按 {exc.encoding} 解码 MCM 文件，请先转为 UTF-8。") from exc
            has_crlf = "\r\n" in text
            tmp = text.replace("\r\n", "")
            has_lone_lf = "\n" in tmp  # 混合换行检测
            has_lone_cr = "\r" in tmp
            if has_crlf and (has_lone_lf or has_lone_cr):
                try:
                    cfg = ConfigManager()
                except Exception:
                    cfg = None
                log_emit(None, cfg, "WARNING", "MCM file has mixed line endings", module="mcm_processor", func="load_file")  # 混合换行警告
            self.newline = self._detect_newline(text)  # M-06 保留原EOL风格
            self.trailing_newline = text.endswith(("\n", "\r"))
            self._records = []

            parts = _LINE_SPLIT_RE.split(text)  # M-05 只按CR/LF族分行（捕获分隔符）
            if self.trailing_newline and parts and parts[-1] == "":
                parts.pop()  # 末尾换行由上一行的eol表示，不额外造空行

            missing_tab = 0  # \t缺失计数
            for index in range(0, len(parts), 2):
                line = parts[index]
                eol = parts[index + 1] if index + 1 < len(parts) else ""  # M-06 逐行保留原行尾
                if line.strip() == "" or line.lstrip().startswith(";"):
                    self._records.append(("raw", line, eol))  # 空行/注释原样保留
                    continue
                parsed = self._parse_entry_line(line)
                if parsed is None:
                    if "\t" not in line:
                        missing_tab += 1
                    self._records.append(("raw", line, eol))
                    continue
                prefix, key, value = parsed
                entry = MCMEntry(key=key, source_text=value, dest_text=value,
                                 prefix=prefix, eol=eol)
                self._records.append(("entry", entry, eol))
            try:
                cfg = ConfigManager()
            except Exception:
                cfg = None
            if missing_tab:  # \t缺失警告
                log_emit(None, cfg, "WARNING", f"MCM skipped {missing_tab} lines without TAB", module="mcm_processor", func="load_file")
            entry_count = sum(1 for record in self._records if record[0] == "entry")
            if entry_count == 0:  # 0条WARNING
                log_emit(None, cfg, "WARNING", "MCM file has 0 entries", module="mcm_processor", func="load_file")
            self.original_sha256 = hashlib.sha256(raw).hexdigest()
            self._saved_size = len(raw)
            self.file_path = cleaned
            return True
        except Exception as e:
            try:
                cfg = ConfigManager()
            except Exception:
                cfg = None
            message = str(e).strip() or e.__class__.__name__
            self.last_load_error = message
            log_emit(None, cfg, "ERROR", f"Error loading MCM text: {message}", exc=e,
                     module="mcm_processor", func="load_file")
            self.file_path = None
            self._records = []
            if callback is not None:  # X-10 失败原因交给上层展示
                try:
                    callback(message)
                except Exception:
                    pass
            return False

    def get_strings(self):
        for record_type, payload, _eol in self._records:
            if record_type != "entry":
                continue
            entry: MCMEntry = payload
            yield entry, entry.key, entry.source_text, entry.dest_text

    def update_dest(self, entry: MCMEntry, translation: str, overwrite: bool = False) -> bool:
        """Set the entry's translation and return whether it changed."""
        if entry is None:
            return False
        existing = "" if entry.dest_text is None else str(entry.dest_text)
        if existing.strip() and not overwrite:
            return False  # 不覆盖已有译文
        if isinstance(translation, bytes):
            translation = translation.decode("utf-8")
        safe_translation = "" if translation is None else str(translation)
        if safe_translation == existing:
            return False
        entry.dest_text = safe_translation
        entry.cleared = not safe_translation.strip()  # M-08 空译文视为显式清空
        self._dirty = True
        return True

    def set_dest(self, entry: MCMEntry, translation: str, overwrite: bool = True) -> bool:
        """M-09 explicit API: replace by default instead of only filling empties."""
        return self.update_dest(entry, translation, overwrite=overwrite)

    def build_output_path(self, language_suffix: str = "source") -> str:
        if not self.file_path:
            return ""
        if not language_suffix or str(language_suffix).strip().lower() == "source":
            return self.file_path

        force_suffix = str(language_suffix).strip().upper()
        if not force_suffix or force_suffix == "SOURCE":
            return self.file_path
        if not _SUFFIX_RE.match(force_suffix):  # 白名单拒绝/\.等非法后缀
            try:
                cfg = ConfigManager()
            except Exception:
                cfg = None
            log_emit(None, cfg, "WARNING", f"Rejected unsafe MCM suffix: {force_suffix}", module="mcm_processor", func="build_output_path")
            return ""  # M-04 非法后缀交由上层报错，不回退覆盖源文件

        directory, filename = os.path.split(self.file_path)
        stem, ext = os.path.splitext(filename)
        base_stem = stem
        while True:  # M-03 反复剥离尾部已知语言后缀：MyMod_italian_CHINESE -> MyMod
            head, sep, tail = base_stem.rpartition("_")
            if not sep or not head or tail.upper() not in self._KNOWN_LANG_SUFFIXES:
                break
            base_stem = head
        return os.path.join(directory, f"{base_stem}_{force_suffix}{ext}")

    def save_file(self, output_path: Optional[str] = None, *, update_path: bool = True, force: bool = False) -> bool:
        """Save in place or save as; use ``update_path=False`` for a copy."""
        self.last_save_conflict = False
        self.last_save_error = ""
        if not self.file_path:
            self.last_save_error = "没有已加载的 MCM 文件可保存。"
            return False
        try:
            target = str(self.file_path if output_path is None else output_path).strip()
            if not target:
                self.last_save_error = "未指定 MCM 保存路径。"
                return False
            same_target = same_document_path(target, self.file_path)
            check_target = partial(check_save_target, target, self.original_sha256, self._saved_size)
            if same_target and not self._dirty:
                try:
                    check_target()
                except SaveConflictError:
                    if not force:
                        raise
                else:
                    if update_path:
                        self.file_path = target
                    return True

            data = None if self._dirty or same_target else read_matching_file_bytes(
                self.file_path, self.original_sha256, self._saved_size
            )
            digest, newline, trailing_newline = self.original_sha256, self.newline, self.trailing_newline
            if data is None:
                content = self._build_content()
                data = self.bom + content.encode(self.encoding)
                digest = hashlib.sha256(data).hexdigest()
                newline = self._detect_newline(content)
                trailing_newline = content.endswith(("\n", "\r"))
            atomic_write_bytes(target, data, before_replace=check_target if same_target and not force else None)
        except SaveConflictError as exc:
            self.last_save_conflict = True
            self.last_save_error = str(exc)
            return False
        except Exception as exc:
            if isinstance(exc, UnicodeEncodeError):
                self.last_save_error = f"无法用 {self.encoding} 编码保存 MCM 文件：{exc}"
            else:
                self.last_save_error = f"保存 MCM 文件失败：{exc}"
            try:
                cfg = ConfigManager()
            except Exception:
                cfg = None
            log_emit(None, cfg, "ERROR", self.last_save_error, exc=exc, module="mcm_processor", func="save_file")
            return False
        if update_path:
            self.file_path = target
        # Replacing a different symlink may leave the loaded path unchanged.
        if update_path or (same_target and same_document_path(target, self.file_path)):
            self.original_sha256 = digest
            self._saved_size = len(data)
            self.newline = newline
            self.trailing_newline = trailing_newline
            self._dirty = False
        return True

    def _build_content(self) -> str:
        chunks: list[str] = []
        for record_type, payload, eol in self._records:
            if record_type == "raw":
                chunks.append(str(payload) + eol)
                continue
            entry: MCMEntry = payload
            dest = "" if entry.dest_text is None else str(entry.dest_text)
            src = "" if entry.source_text is None else str(entry.source_text)
            if getattr(entry, "cleared", False):
                final_text = ""  # M-08 显式清空：写空值而非回退原文
            else:
                final_text = dest if dest.strip() else src  # 空白语义统一
            prefix = getattr(entry, "prefix", "") or ""  # M-07 保留行首缩进
            chunks.append(f"{prefix}{entry.key}\t{final_text}{eol}")  # M-06 逐行原样行尾

        return "".join(chunks)

    @staticmethod
    def _parse_entry_line(line: str) -> Optional[tuple[str, str, str]]:
        """Split an entry line into ``(prefix, key, value)``.

        M-07: the whitespace before the key (spaces/tabs) is part of the line
        layout used by some MCM formatting and is kept in *prefix*.
        """
        if not line or not line.strip():  # 空白行非条目
            return None
        if line.lstrip().startswith(";"):  # ;开头为注释
            return None
        stripped_line = line.lstrip(" \t")  # 行首Tab也是缩进而非分隔符
        if "\t" not in stripped_line:  # 缺TAB非条目
            return None
        key_part, value = stripped_line.split("\t", 1)
        key = key_part.strip()
        if not key:
            return None
        prefix = line[:len(line) - len(stripped_line)]  # 行首缩进
        return prefix, key, value  # value原样保留，空白由调用方统一判

    @classmethod
    def _decode_bytes(cls, raw: bytes, path_for_log: str = "") -> tuple[str, str, bytes]:
        # BOM优先并区分BE/LE；剥离BOM并单独返回，写回时原样补回
        if raw.startswith(_BOM_UTF8):
            return "utf-8", raw[len(_BOM_UTF8):].decode("utf-8"), _BOM_UTF8
        if raw.startswith(_BOM_UTF16_LE):
            return "utf-16-le", raw[2:].decode("utf-16-le"), _BOM_UTF16_LE  # LE/BE区分
        if raw.startswith(_BOM_UTF16_BE):
            return "utf-16-be", raw[2:].decode("utf-16-be"), _BOM_UTF16_BE
        if not raw:
            return "utf-8", "", b""
        if b"\x00" in raw:  # 含NUL大概率无BOM的UTF-16
            for enc in ("utf-16-le", "utf-16-be"):
                try:
                    text = raw.decode(enc)
                    if "\t" in text or "\n" in text:  # 含制表/换行才可信
                        return enc, text, b""  # 原本无BOM则写回不补BOM
                except UnicodeDecodeError:
                    continue
        try:  # 先试utf-8严格解码
            return "utf-8", raw.decode("utf-8"), b""
        except UnicodeDecodeError:
            pass
        try:
            cfg = ConfigManager()
        except Exception:
            cfg = None
        try:  # GBK 优先但需可信的 CJK 比例，避免误解读 cp1252 西文
            gbk_text = raw.decode("gbk")
        except UnicodeDecodeError:
            gbk_text = None
        encoding = "gbk"
        if gbk_text is not None and cls._looks_like_cjk_text(gbk_text):
            text = gbk_text
        else:
            try:
                text = raw.decode("cp1252")
                encoding = "cp1252"
            except UnicodeDecodeError as exc:
                if gbk_text is None:
                    raise ValueError("无法按 UTF-8、GBK 或 Windows-1252 解码 MCM 文件，请先转为 UTF-8。") from exc
                text = gbk_text
        log_emit(None, cfg, "WARNING",
                 f"MCM {path_for_log} not UTF-8, fallback to {encoding}",
                 module="mcm_processor", func="_decode_bytes")
        return encoding, text, b""

    @staticmethod
    def _looks_like_cjk_text(text: str) -> bool:
        # GBK严格解码成功不代表真是GBK（cp1252高字节常碰巧成对），用CJK占比判定
        cjk = 0
        non_ws = 0
        for ch in text:
            if ch.isspace():
                continue
            non_ws += 1
            if "\u4e00" <= ch <= "\u9fff":
                cjk += 1
        if cjk >= 4:
            return True
        return cjk >= 2 and non_ws > 0 and (cjk / non_ws) >= 0.2

    @classmethod
    def _decode_raw(cls, raw: bytes, path_for_log: str = "") -> tuple[str, str]:
        # 兼容旧调用：只返回编码与文本
        encoding, text, _bom = cls._decode_bytes(raw, path_for_log)
        return encoding, text

    @staticmethod
    def _detect_newline(text: str) -> str:
        # M-06 纯CR/CRLF/LF分别保留，混合时取占比最高者
        if not text:
            return "\n"
        crlf = text.count("\r\n")
        cr = text.count("\r") - crlf
        lf = text.count("\n") - crlf
        if crlf and crlf >= cr and crlf >= lf:
            return "\r\n"
        if cr and cr >= lf:
            return "\r"
        return "\n"

    @staticmethod
    def _detect_encoding(raw: bytes) -> str:
        if raw.startswith(_BOM_UTF16_LE):
            return "utf-16-le"  # LE/BE区分
        if raw.startswith(_BOM_UTF16_BE):
            return "utf-16-be"
        if raw.startswith(_BOM_UTF8):
            return "utf-8-sig"
        return "utf-8"
