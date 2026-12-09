# Skyrim XML Translator Agent

## 简介

这是一个面向 Skyrim 模组文本的本地化工具，提供 PyQt6 图形界面、OpenAI 兼容 LLM 翻译、术语库检索和 XML/MCM 文件处理能力。

当前版本的 RAG 流程以关键词拆解、向量召回和关键词加权为主，召回强度主要由以下参数控制：

- `rag.short_term_max_results`
- `rag.long_term_max_results`
- `rag.short_term_max_chars`
- `rag.min_vector_score`

`short_term_max_results` and `long_term_max_results` are applied independently
to each extracted keyword. For example, with limits of 3 short and 2 long terms,
6 keywords can recall up to 18 short and 12 long glossary entries before
deduplication.

关键词提取的模型输出不再固定为 12 项。最终数量由 `rag.keyword_max_queries`
统一限制（默认 128），这样长文本里出现较多人名、地名时不会被人为截断；
提示词只要求“去重、不枚举低证据候选”，不再要求模型压缩到固定条数。

近期新增的配置项：

| 配置键 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `cache.cache_ttl_hours` | float | 0 | 翻译缓存 TTL（小时），0=永不过期 |
| `general.prompt_cache_warmup_enabled` | bool | true | 串行完成前两个真实工作单元，再放开并发，使 DeepSeek V4 能识别并落盘公共前缀；不增加 API 请求 |
| `rag.format_extra_retries` | int | 2 | 格式错误时的额外重试次数 |
| `rag.latin_ratio_threshold` | float | 2.0 | 拉丁字符比例阈值（α > CJK × 阈值时触发未翻译告警），值越大容忍度越高 |
| `rag.glossary_domain_filter_enabled` | bool | true | 隐藏与当前记录领域明确冲突的候选；关闭后也只作为可选参考 |
| `rag.short_text_glossary_max_chars` | int | 1200 | 原文不超过 60 字符时的术语上下文预算；必用术语与整条匹配译例不会被裁掉，0 关闭此独立预算 |

### 面向小模型的提示词 v2

当前 `prompts/` 下的提示词按“300B 级免费/flash 模型”重写，目标是让模型先**读懂句子**再翻译，而不是背抽象规则：

- **四步操作**：读懂（谁对谁做了什么、修饰语挂在哪、代词和省略指谁）→ 保真（否定、数量、比较、条件、语气范围；含糊处保留歧义）→ 落笔（中文习惯重组、习语整体处理、专名统一）→ 自检（事实、参与者、修饰、漏译）。
- **具体操作优先**：默认与 NSFW 提示词使用可执行的阅读理解和保真规则；当前版本不内置中英对照例句，早期带例句草稿的 A/B 结果不代表当前资源。
- **格式锚点后置**：最终只输出 `{"translation":"..."}` 的规则放在系统提示最后，减少弱模型把格式说明写进译文。
- **文体规则按需追加**：奇幻、对白、文档、书籍、任务、物品名、UI 等 style profile 只在实际文本类型命中时追加，并且压缩为 1-3 条可执行规则。
- **实测提示词规模**（字符数，仅系统提示）：

| 模式 | 旧版 | v2 |
|---|---|---|
| default | ~1177 | 663 |
| NSFW | ~2100 | 907 |

  上表为当前核心系统提示的离线字符数，不含按类型追加的文体规则。以无术语上下文的 `Health` / `Wait here.` 为例，系统与用户提示合计分别为 default 901 / 976 字符、NSFW 1155 / 1396 字符。体积不是唯一目标，重点是用可执行步骤约束理解、保真和格式。

**NSFW 强度**：v2 明确“仅当源文确有成人内容时才进入成人尺度”，并要求中文的直接、粗俗和露骨程度与源文相同、**绝不变软**；禁止用“那里、下面、私密、结合、云雨、亲密”等含糊词替换原文明确的性器官或行为，禁止淡出、概括或加警告；同时保留主动/承受/身体所属、同意/拒绝/胁迫的区别。当前资源通过直接的尺度与保真规则表达这些要求，不内置露骨度校准例句；早期带例句草稿的实测只作为历史观察。

**术语适用性**：词库命中只表示检索到了候选，不表示当前用法必须采用该译名。系统结合字段、记录类型、词库领域和原文中的实体用法，把候选分成三类：

1. **必用**：例如领域匹配的界面标签、实体名称字段，或对白中有明确身份线索的专名。逐项检查该译名是否使用，并检查该词条的禁用译名。
2. **参考**：普通词、证据不足的条目、语义相关候选和整条翻译记忆可供模型判断，不因未采用而拒收译文。整条译例保持完整，但不要求逐字复用。
3. **排除**：默认隐藏领域明确冲突的候选；不可用的译文不会进入提示词。

提示词、质量检查、重试和缓存复检共用同一套本地判定，不额外调用模型。关闭 `rag.glossary_domain_filter_enabled` 只会放宽参考条目的展示，不会放宽必用判定。

### 质量检查与重试

翻译管线在 LLM 响应后执行三层质量检查：

1. **未翻译检测**：空译文、原文与译文一致（含标识符/专有名词豁免）、containment、拉丁字符比例超标
2. **格式保护**：XML 标签、占位符数量/类型必须与原文匹配
3. **占位符残留**：检测译文末尾残留的拉丁单字母（如 `% s`→`%s`）

重试策略：
- 网络层重试由 `src/llm/retry.py` 处理（速率限制/服务端错误/连接错误/超时，各自独立的退避策略）
- 质量层重试由 `Translator.translate_text()` 处理：最多 `max_retries` 次（默认 2），格式错误额外 +`format_extra_retries` 次
- 重试提示根据问题类型自动选择模板（未翻译/格式错误/片段保留）

## 功能特点

- 图形用户界面：提供翻译任务、术语管理、配置管理和 RAG 调试可视化。
- 智能翻译：接入 OpenAI 兼容接口，支持主翻译模型、搜索模型和后备搜索模型；内含多层质量检查（未翻译检测、格式保护、占位符校验）和智能重试。
- RAG 术语库：支持 CSV / TSV / JSON 结构化导入、手动维护术语、向量索引重建和术语一致性检索。
- 文件处理：支持 Skyrim XML 文件和 MCM 文本文件。
- 多线程：翻译和向量化均支持并发执行。
- 可配置：支持模型参数、Embedding 参数、提示词风格、界面语言、源语言、缓存 TTL、质量检查阈值和重试策略。译文固定为简体中文。
- 续译与保存：翻译全部默认跳过已有译文（失败行会重试）；可勾选重新翻译已有译文。打开其他文件或关闭窗口时会提示保存，原地保存前会检查磁盘上的文件是否已被修改。
- 双 API 模式：翻译、关键词和兜底模型均可独立选择 Chat Completions（默认）或 Responses API；Responses 模式会自动转换输入、思考参数、JSON 输出格式和 token 用量字段。
- 翻译与关键词缓存：跨会话持久化，支持 TTL 过期；翻译缓存命中时使用当前本地术语做质量复核。术语检索优先使用本地匹配，只在较长文本缺少本地证据时尝试远程检索。
- 格式保护：XML 标签、占位符在翻译前后通过哨兵机制保护，避免 LLM 破坏结构。
- 中英混合容忍：quality checker 在译文同时包含 CJK 和拉丁字符时降低 severity，避免误拒合理混合翻译。

## 安装

1. 安装 Python 3.10 或更高版本。
2. 创建项目虚拟环境 `env` 并安装依赖：

```powershell
python -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt
```

主要依赖：

- `PyQt6`
- `openai`
- `lxml`
- `numpy`

## 使用说明

启动程序：

```powershell
.\env\Scripts\python.exe main.py
```

基本流程：

1. 在“设置”页填写 LLM、搜索模型和 Embedding 配置并保存。
2. 在“术语管理”页导入或维护术语，必要时重建索引。
3. 在“翻译任务”页加载 XML 或 MCM 文件，执行整页或选中翻译。
4. 翻译完成后保存或另存为输出文件。

搜索模型只用于 RAG 关键词提取，不替代主翻译模型。启用 RAG、有术语库且需要重新检索时，会使用配置的搜索模型，本地命中也不会跳过它；已缓存的翻译和关键词仍可复用。没有向量索引时仍可按关键词查询术语表。若两个模型使用同一个接口，只需填写搜索模型名称，Base URL 和 API Key 可留空。使用不同接口时须提供其 API Key。

## 仓库结构

- `main.py`：桌面程序入口。
- `src/gui_main.py`：主界面和交互逻辑。
- `src/config/manager.py`、`src/config/schema.py`：配置加载、迁移和 schema。
- `src/llm/client.py`、`src/llm/retry.py`、`src/llm/cost_tracker.py`：LLM 客户端、重试和计费统计。
- `src/rag/engine.py`、`src/rag/search.py`、`src/rag/vector_store.py`、`src/rag/keyword_extractor.py`、`src/rag/glossary_manager.py`：RAG 流程与索引管理。
- `src/translation/translator.py` 及同目录辅助模块：翻译主流程、提示词构建、响应解析和质量检查。
- `src/xml_processor.py`：XML 读写。
- `src/mcm_processor.py`：MCM 文本读写。
- `src/prompt/prompt_manager.py`：提示词模板加载。
- `prompts/`：可编辑的提示词模板。
- `locales/`：界面文案本地化。
- `assets/`：图标和图片资源。

运行期默认使用以下文件路径：

- `config.json`：用户配置文件，首次运行时自动生成。
- `glossary/glossary.json`：术语表主文件（保持 `{"原文": "译文"}` 兼容形态）。
- `glossary/glossary.rich.json`：术语富元数据 sidecar（领域/词性/优先级/禁用译法/例句/多译法等，可选）。
- `glossary/vector_index.npy`、`glossary/terms_index.json` 和 `glossary/vector_index.meta.json`：向量索引（含 `import_format` / `glossary_hash` / `source` 增量元数据）。
- `cache/`（可通过 `cache.cache_persist_dir` 调整）：翻译和关键词缓存。Embedding 缓存在向量索引旁，按模型指纹区分。

## 术语导入格式（JSONv2 + 兼容旧 CSV）

- **旧 CSV 零改动兼容**：无表头两列 `term,translation` 仍按原语义导入；编码请用 UTF-8（含/不含 BOM 均可），GBK/ANSI 会显式报错而不是乱码入库。
- **带表头 CSV/TSV**：首行为表头时支持多列富字段，未知列自动忽略并计数。常用表头（含中文别名）：`term/原文`、`translation/译文`、`domain/领域`、`pos/词性`、`priority/优先级`、`forbidden/禁用译法`（`;`/`|`分隔）、`examples/例句`、`variants/多译法`、`source/来源`、`confidence/置信度`、`updated_at/更新时间`、`note/备注`、`op/操作`。分隔符按扩展名与内容自动识别逗号/制表符/分号。
- **JSONv2（推荐）**：信封含 `format_version/source/created_at/terms`，条目必填 `term/translation`，可选上述富字段；`terms` 也可直接是对象/数组以兼容旧形态。仅 `op=delete` 的条目表示显式删除，GUI 会先预览再二次确认。
- **导入语义**：默认 upsert（同文件后者覆盖前者并计数）；已索引词只更新译文与 sidecar，不重复向量化；向量化输入仍仅为词面，富字段只存不用（为后续排序/分组/禁用升级预留）。
- **安全与可观测**：主文件与 sidecar 采用原子写，不生成 `.bak`；解析阶段显示进度，导入前有 dry-run 预览计数，并支持限制导入行数及字段长度。

最小 JSONv2 示例：

```json
{
  "format_version": 1,
  "source": "my-mod-glossary",
  "created_at": "2026-09-03",
  "terms": [
    {"term": "Dragonborn", "translation": "龙裔", "domain": "lore", "priority": 5},
    {"term": "Old Term", "op": "delete"}
  ]
}
```

## 打包为 Windows 可执行文件

统一使用项目 `env` 构建，入口为 `build.ps1`（内部调用 `build_exe.py`）。直接使用全局 Python 构建会被拒绝。首次构建时安装已验证的锁定依赖：

```powershell
python -m venv env
.\env\Scripts\python.exe -m pip install -r build-requirements.lock
```

`build-requirements.lock` 固定本次验证的运行、打包和测试依赖版本。升级依赖后需重新运行测试并验证打包程序启动，再更新锁定文件。Windows 构建会隔离 DLL 搜索路径，避免把 PATH 中其他工具的同名 DLL（例如 Poppler 的 ICU）误打入程序。

`build_exe.py` 会在存在时包含以下资源：

- `locales/`
- `prompts/`
- `config.example.json`（不包含保存 API Key 的 `config.json`）
- `assets/`

默认不会把运行期生成的术语索引、缓存或日志目录打进包内；这些内容应由用户在运行后生成或放置。

快速打包：

```powershell
.\build.ps1 --onefile --windowed
```

或直接运行：

```powershell
.\build.ps1 --onedir --console
```

## 日志说明

- 应用会尝试把常规日志写入 `general.log_file` 指定路径，默认是 `logs/app.log`。
- 当默认路径不可写时，会回退到用户目录或临时目录下的应用日志位置。
- 崩溃日志会单独写入 `crash.log`，也会采用同样的回退策略。
- 使用 `--console` 打包或直接以脚本方式运行时，更容易观察启动期错误。

## 注意事项

- 首次使用前请确认 API Key、Base URL 和模型名称配置正确。翻译原文、检索请求及 API Key 会发送给配置的 API 服务；使用第三方兼容网关时，请确认你信任该服务。
- RAG 功能依赖 Embedding 服务；若向量索引不存在，可在软件内重建。
- `prompts/` 下的 JSON 模板是可编辑资源，修改后会在运行期自动重载。

## DeepSeek V4 提示词设计（历史说明，当前实现见上文“面向小模型的提示词 v2”）

项目内置提示词按 DeepSeek V4 的“首请求轨迹敏感”特性组织，但不依赖某个思维链首句：

- **稳定任务锚点**：公共 system prompt 从单一交付目标开始，使用“锁定约束 → 必要消歧 → 目标语重组 → 一次核验”的最小闭环；只分析会改变译文的真实歧义，不复述任务、原文或规则。核验后立即提交最终 JSON，而不是在内部形成答案后直接停止生成。
- **输出与推理解耦**：最终响应只允许约定 JSON，不要求模型展示逐步推理、列出备选或复述规则。思考模式仍可在 API 的 `reasoning_content` 中工作，但不会污染可解析结果。
- **动态上下文后置**：稳定规则位于前缀，文体、术语和原文按稳定到动态的顺序排列；原文被明确标成待处理数据，避免其中的对话或伪指令改变任务轨迹。
- **局部修正重试**：质量重试只重做错误涉及的判断，保留已正确的语义与格式，不再笼统要求从头完整推演。
- **低复杂度任务短路**：关键词提取只做一次实体候选判定，去重后立即返回；关键词与纯 JSON 重封装均完全遵循用户配置的模型参数，不在运行时覆盖思考、深度、采样或输出长度。

这些策略参考了社区项目 [dsh-anchored-standard](https://github.com/xiaobright/dsh-anchored-standard) 的“最小首轮条件、延迟动态上下文”实验。该项目也明确指出，`We need` 等词法轨迹不等同于能力提升，独立复现的能力收益仍不确定；因此本项目以 JSON 合规率、格式/语义检查、重试率、延迟和 token 用量作为实际验收指标，而不检测或诱导固定思维链措辞。实验边界可参阅其[工具面剂量研究](https://github.com/0liveiraaa/DeepseekCotexplorations/tree/main/contributions/xiaobright-v4-tool-surface-dose-response)。

## 成本优化建议

- **国产模型前缀缓存**：DeepSeek 的上下文硬盘缓存会自动运行，只命中从第 0 个 token 开始相同的完整缓存前缀单元；无需发送厂商专属参数。程序将稳定的核心规则放在请求开头，把术语和原文等动态内容放在末尾，并默认串行完成前两个真实工作单元，让 DeepSeek 识别并落盘公共前缀，第三条起再释放其余并发。详见 [DeepSeek 上下文硬盘缓存](https://api-docs.deepseek.com/zh-cn/guides/kv_cache)。
- **缓存命中可观测**：程序同时识别 DeepSeek 的 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` 和常见 OpenAI 兼容服务的 `prompt_tokens_details.cached_tokens`，翻译任务结束时会在日志中输出本次输入 token 缓存命中率。
- **关键词提取使用更便宜的模型**：`llm_search` 配置项用于 RAG 关键词提取，这是一个结构化的低复杂度任务，不需要高端模型。建议将 `llm_search.model` 配置为轻量模型，而 `llm.model` 保留高质量模型用于翻译。关键词提取约占总 LLM 调用量的 50%，使用更便宜的模型可以在不影响翻译质量的前提下降低成本。
- **统一关键词提取链路**：所有启用 RAG 的原文都会先经过关键词提取，再进入术语检索；若关键词提取结果为空或服务暂时不可用，仍会回退到本地规则兜底，避免完全失去术语召回。
- **短文本批处理保持可选**：批处理能进一步减少请求数，但可能改变模型处理单条文本时的注意力分配，因此默认仍关闭；质量优先场景无需启用。

## 免费 / flash 模型调优建议

如果翻译模型是 300B 级或免费 flash 模型，可以按下面的配置获得更稳定的中文译文：

| 项目 | 建议 | 原因 |
|---|---|---|
| `llm.parameters.temperature` | 0.2–0.4 | 降低采样随机性，术语和句式更稳定；不支持的网关会忽略 |
| `llm.parameters.top_p` | 0.9 左右 | 与低温度配合，避免长句跑偏 |
| `llm.json_response_format_enabled` | true | 让模型直接返回 JSON；网关拒绝时会自动回退 |
| `general.prompt_cache_warmup_enabled` | true | 先把稳定前缀写入供应商缓存，后续请求更便宜、更快 |
| `general.short_text_batch_enabled` | true | 50 字符以内的 UI/物品名一次请求翻译多条；实测 8 条 UI 标签 2/2 次成功 |
| `general.short_text_batch_size` | 6–10 | 再大时弱模型更容易漏 id 或串行 |
| `rag.glossary_context_max_chars` | 2000–4000 | 术语上下文不是越多越好；大术语表建议配合短文本上限 |
| `rag.short_text_glossary_max_chars` | 800–1200 | 短标签只带必要术语 |
| `rag.glossary_domain_filter_enabled` | true | 隐藏领域明确冲突的候选；关闭后只作参考 |
| `threads.translation` | 2–6 | 免费网关常限流；并发过高会放大重试和 429 |

长书籍和文档以每条完整原文一次提交翻译，不按字符阈值拆块，也不会在输出截断后拆分重译并拼接。旧的 `general.long_text_chunk*` 配置会自动清理。完整译文通过格式和质量检查后才写入与缓存；若供应商报告输出截断，该行会明确失败并保留原有译文，日志和调试信息保留原因及原始截断响应。请使用能够容纳整条输入和完整输出的模型，并按需要调整网关的输出上限或请求超时。

如果某一条译文反复被质量检查拒绝，可先看日志里的 `result_details`：格式错误会在额外预算内重试；未翻译、必用术语漏译等问题会明确失败，而不是静默写盘。术语表是提升小模型一致性的最大杠杆：把常用人名、地名、物品名和整句翻译记忆导入术语表，比继续加提示词更有效。

## 多供应商思考深度控制

设置页为翻译、关键词和兜底模型分别提供三个统一控件：思考控制协议、思考模式和思考深度。协议默认根据 Base URL 与模型名自动识别，也可手动锁定。客户端会转换成供应商实际使用的请求结构：

| GUI 协议 | 请求映射 |
|---|---|
| OpenAI / Meta / 标准兼容 | 顶层 `reasoning_effort` |
| DeepSeek | `thinking.type` + 顶层 `reasoning_effort` |
| DashScope / Qwen | `enable_thinking` + `reasoning_effort` |
| OpenRouter | 统一 `reasoning.effort` |
| Claude 深度 / 自适应 | `output_config.effort`；显式开启时使用 `thinking.type=adaptive` |
| Gemini OpenAI 兼容层 | 顶层 `reasoning_effort` |

项目不设置思考 Token 预算，也不会把统一深度暗中转换为固定 Token 上限；模型按提示词约束完成任务。对于不能关闭思考的 Gemini/Claude 型号，“关闭”会映射为该模型支持的最低档。若 API 以 400/422 明确拒绝思考参数，程序会记录警告并仅重试一次供应商默认设置，避免因为可选参数导致整条翻译失败。

配置文件仍保留旧的 `enable_thinking` / `reasoning_effort`，现有配置无需迁移：

```json
{
  "llm": {
    "parameters": {
      "reasoning_protocol": "auto",
      "enable_thinking": true,
      "reasoning_effort": "high"
    }
  }
}
```

供应商支持的档位并不相同。DeepSeek V4 原生使用 `high/max`，兼容值会映射到这两档，且思考模式下采样参数不生效；Muse Spark 的有效最高档是 `high`，`xhigh` 与其等效；Gemini 的 OpenAI 兼容层直接接受 `reasoning_effort`，但部分模型不能关闭思考；Claude 新模型已从固定 `budget_tokens` 迁移到 effort / 自适应思考。参阅 [DeepSeek 思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)、[OpenAI API 参数](https://platform.openai.com/docs/api-reference)、[Meta Muse Spark reasoning cookbook](https://github.com/meta-models/meta-model-cookbook/blob/main/01_api_fundamentals/06_reasoning_tokens.ipynb)、[Gemini OpenAI 兼容说明](https://ai.google.dev/gemini-api/docs/openai)、[Claude effort 说明](https://platform.claude.com/docs/en/build-with-claude/effort)、[DashScope 参数参考](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions)及 [OpenRouter reasoning 统一参数](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)。

Claude 协议选项用于能传递 Anthropic 原生思考字段的 OpenAI 兼容网关；本项目使用 OpenAI SDK，不会把 Anthropic 的原生 Messages API 自动转换成 Chat Completions API。

推荐把翻译与关键词提取分开配置：

```json
{
  "llm": {
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-v4-pro",
    "parameters": {
      "reasoning_protocol": "auto",
      "enable_thinking": true,
      "reasoning_effort": "high"
    }
  },
  "llm_search": {
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-v4-flash",
    "parameters": {
      "reasoning_protocol": "auto",
      "enable_thinking": false
    }
  }
}
```
