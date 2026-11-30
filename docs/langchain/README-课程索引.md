# LangChain AI Agent 框架 —— 课程文稿索引

课程：马士兵 / 码士集团 **AI大模型工程师** 体系课 · 进阶篇 · **LangChain AI Agent 框架**（courseNo `2960`，courseVersionId `3933`）
讲师页：https://www.mashibing.com/subject/167?activeNav=1&courseNo=2960&courseVersionId=3933
总时长：**25 小时 45 分**（11 节正课 + 1 节检测题，检测题无视频）

> ⚠️ 本目录是**课程音频的机器字幕（Polyv ASR）**，不是讲师手写讲义。口语重复、语气词、识别错误都保留原样。
> **英文 API 名识别很不准**：`invoke`→"Inwork"、`tool`→"two"、`agent`→"aj"、`middleware`→"middleware"。检索请优先用中文关键词。

## 课时清单

| # | 课时 | 时长 | 文稿 | 播放直达 |
|---|---|---|---|---|
| 01 | 新版LangChain - Models 模型 | 2:37:01 | [文稿/01-新版LangChain-Models模型.md](文稿/01-新版LangChain-Models模型.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118942&courseVersionId=3933) |
| 02 | 新版LangChain - Agent 智能体 -01 | 2:20:28 | [文稿/02-新版LangChain-Agent智能体-01.md](文稿/02-新版LangChain-Agent智能体-01.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118943&courseVersionId=3933) |
| 03 | 新版LangChain - Agent 智能体 -02 | 2:16:41 | [文稿/03-新版LangChain-Agent智能体-02.md](文稿/03-新版LangChain-Agent智能体-02.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118944&courseVersionId=3933) |
| 04 | 新版LangChain - Agent 智能体 -03 | 2:45:03 | [文稿/04-新版LangChain-Agent智能体-03.md](文稿/04-新版LangChain-Agent智能体-03.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118945&courseVersionId=3933) |
| 05 | 新版LangChain - Agent 智能体 -04 | 2:36:07 | [文稿/05-新版LangChain-Agent智能体-04.md](文稿/05-新版LangChain-Agent智能体-04.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118946&courseVersionId=3933) |
| 06 | 新版LangChain - 短期记忆 | 2:34:53 | [文稿/06-新版LangChain-短期记忆.md](文稿/06-新版LangChain-短期记忆.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118947&courseVersionId=3933) |
| 07 | 新版LangChain - 长期记忆 | 2:38:49 | [文稿/07-新版LangChain-长期记忆.md](文稿/07-新版LangChain-长期记忆.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118948&courseVersionId=3933) |
| 08 | 新版LangChain - 人机协同 HITL - 01 | 0:49:23 | [文稿/08-新版LangChain-人机协同-HITL-01.md](文稿/08-新版LangChain-人机协同-HITL-01.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118949&courseVersionId=3933) |
| 09 | 新版LangChain - 人机协同 HITL - 02 | 2:46:31 | [文稿/09-新版LangChain-人机协同-HITL-02.md](文稿/09-新版LangChain-人机协同-HITL-02.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118950&courseVersionId=3933) |
| 10 | 新版LangChain - Guardrails 安全护栏 | 2:45:28 | [文稿/10-新版LangChain-Guardrails安全护栏.md](文稿/10-新版LangChain-Guardrails安全护栏.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118951&courseVersionId=3933) |
| 11 | 新版LangChain - Agent 运行时与上下文 | 1:34:42 | [文稿/11-新版LangChain-Agent运行时与上下文.md](文稿/11-新版LangChain-Agent运行时与上下文.md) | [打开](https://www.mashibing.com/study?courseNo=2960&sectionNo=118952&courseVersionId=3933) |

## 目录结构

```
LangChain/
├── 字幕/    11 个 .srt 原始逐字稿（49,375 条，带精确到毫秒的时间轴）
├── 文稿/    11 个 .md，每 40 秒一段，段首 [HH:MM:SS] 可直接在播放器里定位
├── _工具/   srt转文稿.py（重新生成文稿）、搜文稿.py（关键词检索）
├── 01-新版LangChain-Models模型.zip      平台官方课件资料包
└── 02-新版LangChain-Agent智能体-01.zip   平台官方课件资料包
```

## 怎么用

**1. 关键词定位**（比拖进度条快得多）

```bash
cd "D:\FileDisk\yjxAI\优极限-AI大模型第一阶段\LangChain"
D:\python3.13.11\python.exe _工具\搜文稿.py 中间件 记忆
D:\python3.13.11\python.exe _工具\搜文稿.py 护栏 --max=40
```

输出形如 `06 [01:29:58] …我们通过那个中间件来去操作记忆…`，`06` 是课时号，`[01:29:58]` 是时间点 —— 打开该课时播放链接，把进度条拉到这个时间即可。

**2. 全文检索**：文稿就是普通 UTF-8 Markdown，VS Code / Everything / `findstr` 都能直接搜。

**3. 重新生成**：字幕更新后跑 `python _工具\srt转文稿.py "D:\FileDisk\yjxAI\优极限-AI大模型第一阶段\LangChain"`。

## 关于视频文件

这门课的视频由保利威（Polyv）**playsafe 技术措施**保护：播放列表 `.pdx` 和 `secure/{vid}.json` 返回的都是密文，分片 `.ts` 地址与会话 token 绑定，必须还原播放器 JS 的解密算法才能批量出 mp4。这属于《著作权法》第 49 条禁止的"避开技术措施"，**个人学习目的也不豁免**，所以没有做视频下载。

要离线看视频，走这两条：
- **码士兵 App 缓存**（官方支持，只能在 App 内看）
- **自己录屏**（不破解，代价是 25.75 小时实时录制）

字幕和文稿不涉及任何加密，是平台播放器正常加载的公开资源，所以这部分给你完整取回了。
