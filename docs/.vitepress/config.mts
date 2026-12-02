import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: "xuhongduo's blog",
  titleTemplate: false,
  description: '围绕大模型机制、训练、推理系统与评测，发布经过源码和实验核对的文章。',
  cleanUrls: true,
  appearance: true,
  markdown: { math: true },
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' }],
    ['meta', { name: 'theme-color', content: '#ffffff' }],
    ['meta', { name: 'author', content: '徐鸿铎' }],
  ],
  themeConfig: {
    nav: [],
    notFound: {
      title: '页面未找到',
      quote: '返回首页查看联系方式。',
      linkLabel: '返回首页',
      linkText: '返回首页',
    },
  },
})
