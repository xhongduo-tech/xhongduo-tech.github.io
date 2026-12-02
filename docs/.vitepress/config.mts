import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: '徐鸿铎',
  titleTemplate: false,
  description: '徐鸿铎的 GitHub、邮箱和电话联系方式。',
  cleanUrls: true,
  appearance: true,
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
