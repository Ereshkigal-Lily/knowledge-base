---
layout: home

hero:
  name: 知识库笔记
  text: 个人学习笔记
  actions:
    - theme: brand
      text: LangChain 笔记
      link: /langchain/README-课程索引
---

<div class="ainote-wrap">
  <div class="ainote-parent">
    <div class="ainote-header">
      <span class="ainote-icon">🎓</span>
      <div>
        <div class="ainote-title">AiNote</div>
        <div class="ainote-desc">AI 大模型学习笔记 · 框架课程 · 项目实战 · 检索增强生成</div>
      </div>
    </div>

    <div class="ainote-grid">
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
    </div>
  </div>
</div>

<style>
.ainote-wrap {
  max-width: 1152px;
  margin: 0 auto;
  padding: 0 24px 64px;
}
.ainote-parent {
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  padding: 20px;
}
.ainote-header {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 4px 4px 16px;
}
.ainote-icon { font-size: 28px; }
.ainote-title { font-size: 20px; font-weight: 700; color: var(--vp-c-text-1); }
.ainote-desc { font-size: 13px; color: var(--vp-c-text-2); margin-top: 2px; }
.ainote-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 14px;
}
.acard,
.acard:visited,
.acard:hover,
.acard * {
  text-decoration: none !important;
}
.acard {
  display: block;
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  padding: 18px;
  transition: border-color 0.25s, transform 0.25s;
}
.acard:hover {
  border-color: var(--vp-c-brand-1);
  transform: translateY(-2px);
}
.acard-icon { font-size: 24px; margin-bottom: 10px; }
.acard-title { font-weight: 700; color: var(--vp-c-text-1); margin-bottom: 8px; }
.acard-desc { font-size: 13px; color: var(--vp-c-text-2); line-height: 1.6; margin-bottom: 10px; }
.acard-link { font-size: 13px; color: var(--vp-c-brand-1); font-weight: 500; }
@media (max-width: 768px) {
  .ainote-grid { grid-template-columns: 1fr; }
}
</style>
