import { defineConfig } from 'vitepress'

export default defineConfig({
  // 部署到 GitHub Pages 项目站点时需改为 '/<仓库名>/'
  base: '/knowledge-base/',
  lang: 'zh-CN',
  title: '知识库笔记',
  description: '个人知识库：AI 大模型、LangChain 等学习笔记',
  ignoreDeadLinks: true,
  cleanUrls: true,

  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      {
        text: 'AiNote',
        items: [
          { text: 'LangChain', link: '/langchain/README-课程索引' },
          { text: 'LangGraph', link: '/langgraph/A第一章/第1章 LangGraph快速入门' },
          { text: 'RAG', link: '/rag/RAG课件/Rag课件' },
          { text: 'Agent Loop & Loop Engineering', link: '/agent-loop/' },
          { text: 'DeepAgent 和 Skills 解析', link: '/deepagent-skills/' }
        ]
      }
    ],

    sidebar: {
      '/langchain/': [
        {
          text: '课程索引',
          link: '/langchain/README-课程索引'
        },
        {
          text: 'LangChain 教程',
          items: [
            { text: '第1章 LangChain介绍', link: '/langchain/A第一章/第1章 LangChain介绍' },
            { text: '第2章 Models 模型', link: '/langchain/B第二章/第2章 Models 模型' },
            { text: '第3章 Agent 智能体', link: '/langchain/C第三章/第3章 Agent智能体' },
            { text: '第4~5章 Agent 短期记忆和长期记忆', link: '/langchain/D第四-五章/第4~5章 - Agent 短期记忆和Agent长期记忆' },
            { text: '第6章 人机协同 Human-in-the-loop', link: '/langchain/E第六章/第6章 人机协同-Human-in-the-loop' },
            { text: '第7章 Guardrails 安全护栏', link: '/langchain/F第七章/第7章 Guardrails 安全护栏' },
            { text: '第8章 Runtime 运行时与Agent上下文', link: '/langchain/G第八章/第8章 Runtime运行时与Agent上下文' },
            { text: '第9章 Model Context Protocol（MCP）', link: '/langchain/H第九章/第9章 Model Context Protocol（MCP）- 模型上下文协议' }
          ]
        }
      ],
      '/langgraph/': [
        {
          text: 'LangGraph 教程',
          items: [
            { text: '第1章 LangGraph快速入门', link: '/langgraph/A第一章/第1章 LangGraph快速入门' },
            { text: '第2章 工作模式与运行', link: '/langgraph/B第二章/第2章 LangGraph工作模式与运行' },
            { text: '第3章 Checkpointer 短期记忆', link: '/langgraph/C第三章/第3章 Checkpointer短期记忆' },
            { text: '第4章 Store 长期记忆', link: '/langgraph/D第四章/第4章节 Store长期记忆' },
            { text: '第5章 容错（Fault Tolerance）', link: '/langgraph/E第五章/第5章 LangGraph 容错（Fault Tolerance）' },
            { text: '第6章 流相关', link: '/langgraph/F第六章/第6章 LangGraph 流相关' },
            { text: '第7章 人工介入', link: '/langgraph/G第七章/第7章 LangGraph 人工介入' },
            { text: '第8章 子图', link: '/langgraph/H第八章/第8章 LangGraph子图' },
            { text: '第9章 时间旅行', link: '/langgraph/I第九章/第9章 LangGraph时间旅行' }
          ]
        },
        {
          text: '项目实战',
          items: [
            { text: 'Langchain + LangGraph + MCP 智能体和工作流开发', link: '/langgraph/J项目实战/新版Langchain + LangGraph +MCP 的智能体和工作流开发/新版Langchain + LangGraph +MCP 的智能体和工作流开发' },
            { text: 'GraphRAG + 多模态RAG + Ragas 项目开发', link: '/langgraph/K多模态RAG与RAGAS实战/GraphRAG+多模态RAG+Ragas的项目开发' },
            { text: 'RAG + LangGraph + Milvus 企业知识库', link: '/langgraph/L项目实战-RAG企业知识库/RAG+LangGraph+Milvus' },
            { text: '携程 AI 智能助手项目', link: '/langgraph/M项目实战-携程AI智能助手' }
          ]
        }
      ],
      '/deepagent-skills/': [
        {
          text: 'DeepAgent 和 Skills 解析',
          items: [
            { text: '从Agent到手撕OpenClaw的企业实战', link: '/deepagent-skills/' },
            { text: '基于Harness Engineering架构的企业实战项目', link: '/deepagent-skills/harness/' }
          ]
        }
      ],
      '/rag/': [
        {
          text: 'RAG 课件',
          items: [
            { text: 'RAG 课件', link: '/rag/RAG课件/Rag课件' }
          ]
        },
        {
          text: '专题笔记',
          items: [
            { text: '多模态 RAG 的流程', link: '/rag/专题笔记/多模态RAG的流程' },
            { text: 'Hybrid Fusion', link: '/rag/专题笔记/Hybrid Fusion' },
            { text: 'SemanticChunker 的理解', link: '/rag/专题笔记/SemanticChunker的理解' }
          ]
        }
      ]
    },

    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索', buttonAriaLabel: '搜索' },
          modal: {
            noResultsText: '没有结果',
            resetButtonTitle: '清除查询',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
          }
        }
      }
    },

    outline: { level: [2, 3], label: '本页目录' },
    docFooter: { prev: '上一篇', next: '下一篇' },
    darkModeSwitchLabel: '外观',
    sidebarMenuLabel: '菜单',
    returnToTopLabel: '返回顶部'
  }
})
