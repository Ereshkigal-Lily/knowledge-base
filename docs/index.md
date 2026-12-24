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
  <a class="ainote-parent" href="/knowledge-base/ainote/">
    <span class="ainote-icon">🎓</span>
    <div class="ainote-body">
      <div class="ainote-title">AiNote</div>
      <div class="ainote-desc">AI 大模型学习笔记 · 框架课程 · 项目实战 · 检索增强生成</div>
    </div>
    <span class="ainote-arrow">→</span>
  </a>
</div>

<style>
.ainote-wrap {
  max-width: 760px;
  margin: 0 auto;
  padding: 0 24px 80px;
}
.ainote-parent,
.ainote-parent:hover,
.ainote-parent:visited,
.ainote-parent * {
  text-decoration: none !important;
}
.ainote-parent {
  display: flex;
  align-items: center;
  gap: 16px;
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  padding: 24px 26px;
  transition: border-color 0.25s, transform 0.25s;
}
.ainote-parent:hover {
  border-color: var(--vp-c-brand-1);
  transform: translateY(-2px);
}
.ainote-icon { font-size: 32px; }
.ainote-body { flex: 1; }
.ainote-title {
  font-size: 21px;
  font-weight: 700;
  color: var(--vp-c-text-1);
}
.ainote-desc {
  font-size: 13px;
  color: var(--vp-c-text-2);
  margin-top: 4px;
}
.ainote-arrow {
  font-size: 18px;
  color: var(--vp-c-brand-1);
  font-weight: 600;
}
</style>
