---
layout: page
---

<div class="an-page">
  <header class="an-hero">
    <h1>🎓 AiNote</h1>
    <p>AI 大模型学习笔记 · 框架课程 · 项目实战 · 检索增强生成</p>
  </header>

  <div class="an-grid">
    <a class="acard" href="/knowledge-base/langchain/README-课程索引">
      <div class="acard-icon">🔗</div>
      <div class="acard-title">LangChain AI Agent 框架</div>
      <div class="acard-desc">LangChain / LangGraph 从模型、智能体、记忆、人机协同到 MCP 的完整课程笔记。</div>
      <div class="acard-link">开始阅读 →</div>
    </a>
    <a class="acard" href="/knowledge-base/langgraph/A第一章/第1章 LangGraph快速入门">
      <div class="acard-icon">🕸️</div>
      <div class="acard-title">LangGraph 状态机智能体</div>
      <div class="acard-desc">快速入门、工作模式、短期/长期记忆、容错、流式输出、人工介入、子图与时间旅行。</div>
      <div class="acard-link">开始阅读 →</div>
    </a>
    <a class="acard" href="/knowledge-base/rag/RAG课件/Rag课件">
      <div class="acard-icon">📚</div>
      <div class="acard-title">RAG 检索增强生成</div>
      <div class="acard-desc">RAG 系统课件、多模态 RAG 流程、Hybrid Fusion 混合检索与 SemanticChunker 语义分块。</div>
      <div class="acard-link">开始阅读 →</div>
    </a>
    <a class="acard" href="/knowledge-base/agent-loop/">
      <div class="acard-icon">🤖</div>
      <div class="acard-title">Agent Loop &amp; Loop Engineering</div>
      <div class="acard-desc">Agent 循环机制与循环工程：ReAct 循环、工具调用、上下文管理与多轮迭代的设计与优化。</div>
      <div class="acard-link">开始阅读 →</div>
    </a>
    <a class="acard" href="/knowledge-base/deepagent-skills/">
      <div class="acard-icon">🧩</div>
      <div class="acard-title">DeepAgent 和 Skills 解析</div>
      <div class="acard-desc">从 Agent 到手撕 OpenClaw 的企业实战：DeepAgent 架构、Skills 技能机制与 Agent 工程化落地。</div>
      <div class="acard-link">开始阅读 →</div>
    </a>
  </div>
</div>

<style>
.an-page {
  max-width: 1152px;
  margin: 0 auto;
  padding: 64px 24px 96px;
}
.an-hero {
  margin-bottom: 32px;
}
.an-hero h1 {
  font-size: 32px;
  font-weight: 700;
  color: var(--vp-c-text-1);
  margin: 0 0 8px;
  border: none;
  padding: 0;
}
.an-hero p {
  font-size: 14px;
  color: var(--vp-c-text-2);
  margin: 0;
}
.an-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 16px;
}
.acard,
.acard:visited,
.acard:hover,
.acard * {
  text-decoration: none !important;
}
.acard {
  display: block;
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  padding: 22px;
  transition: border-color 0.25s, transform 0.25s;
}
.acard:hover {
  border-color: var(--vp-c-brand-1);
  transform: translateY(-2px);
}
.acard-icon { font-size: 26px; margin-bottom: 12px; }
.acard-title {
  font-weight: 700;
  font-size: 16px;
  color: var(--vp-c-text-1);
  margin-bottom: 8px;
}
.acard-desc {
  font-size: 13px;
  color: var(--vp-c-text-2);
  line-height: 1.6;
  margin-bottom: 12px;
}
.acard-link {
  font-size: 13px;
  color: var(--vp-c-brand-1);
  font-weight: 500;
}
@media (max-width: 768px) {
  .an-page { padding: 32px 16px 64px; }
  .an-grid { grid-template-columns: 1fr; }
}
</style>
