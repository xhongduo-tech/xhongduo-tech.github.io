<script setup lang="ts">
import { ref } from 'vue'

const questions = [
  {
    question: '自回归语言模型训练时，输入 token xᵢ 的标准预测目标是什么？',
    options: ['同一个 xᵢ', '下一个 token xᵢ₊₁', '整个序列的平均值'],
    answer: 1,
  },
  {
    question: '增量解码中的 KV Cache 主要保存什么？',
    options: ['历史各层的 Key 和 Value', '所有参数的梯度', '最终答案的文本副本'],
    answer: 0,
  },
  {
    question: 'FlashAttention 的核心收益是什么？',
    options: ['改变注意力输出定义', '减少显存读写和中间矩阵物化', '取消位置编码'],
    answer: 1,
  },
  {
    question: 'DPO 相比经典 RLHF 路径的一个关键区别是什么？',
    options: ['必须训练独立价值网络', '完全不需要偏好数据', '直接利用偏好对优化策略，无需在线 RL rollout'],
    answer: 2,
  },
  {
    question: 'RLVR 中验证器的主要职责是什么？',
    options: ['提供可检查的结果或过程奖励', '替代 tokenizer', '决定 GPU 的显存分配'],
    answer: 0,
  },
  {
    question: 'top-p 采样如何确定候选集合？',
    options: ['固定保留概率最高的 p 个 token', '按概率从高到低加入，直到累计概率达到 p', '只保留概率等于 p 的 token'],
    answer: 1,
  },
]
const dialog = ref<HTMLDialogElement | null>(null)
const current = ref(questions[0])
const unlocked = ref(false)
const feedback = ref('')

function open() {
  current.value = questions[Math.floor(Math.random() * questions.length)]
  feedback.value = ''
  dialog.value?.showModal()
}
function answer(index: number) {
  if (index === current.value.answer) {
    unlocked.value = true
    dialog.value?.close()
  } else {
    feedback.value = '回答不正确，再试一次。'
  }
}
function close() {
  dialog.value?.close()
}
</script>

<template>
  <address v-if="unlocked" class="site-contact" aria-label="联系方式">
    <a href="https://github.com/xhongduo-tech" target="_blank" rel="noopener noreferrer">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.87c-2.78.6-3.37-1.18-3.37-1.18-.45-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.9 1.53 2.34 1.09 2.91.83.09-.65.35-1.09.64-1.34-2.22-.25-4.56-1.11-4.56-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02A9.56 9.56 0 0 1 12 6.82c.85 0 1.71.12 2.51.34 1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.68-4.57 4.93.36.31.68.92.68 1.85v2.73c0 .27.18.58.69.48A10 10 0 0 0 12 2Z" /></svg>
      <span>GitHub</span>
    </a>
    <a href="mailto:xuhongduo_1999@qq.com">
      <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2" /><path d="m4 7 8 6 8-6" /></svg>
      <span>xuhongduo_1999@qq.com</span>
    </a>
    <a href="tel:+8615510602710">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8.4 3.5 5.8 4.6c-1 .5-1.4 1.6-1 2.6 2.3 6.1 5.9 9.8 12 12.1 1 .4 2.1 0 2.6-1l1.1-2.6-4.5-2-1.5 1.8c-2.9-1.5-4.8-3.4-6.3-6.3l1.8-1.5-1.6-4.2Z" /></svg>
      <span>+86 15510602710</span>
    </a>
  </address>
  <div v-else class="site-contact contact-locked" aria-label="联系方式：答题后查看">
    <button type="button" aria-label="回答专业问题后查看 GitHub" @click="open">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.87c-2.78.6-3.37-1.18-3.37-1.18-.45-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.9 1.53 2.34 1.09 2.91.83.09-.65.35-1.09.64-1.34-2.22-.25-4.56-1.11-4.56-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02A9.56 9.56 0 0 1 12 6.82c.85 0 1.71.12 2.51.34 1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.68-4.57 4.93.36.31.68.92.68 1.85v2.73c0 .27.18.58.69.48A10 10 0 0 0 12 2Z" /></svg>
      GitHub
    </button>
    <button type="button" aria-label="回答专业问题后查看邮箱" @click="open">
      <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2" /><path d="m4 7 8 6 8-6" /></svg>
      邮箱
    </button>
    <button type="button" aria-label="回答专业问题后查看电话" @click="open">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8.4 3.5 5.8 4.6c-1 .5-1.4 1.6-1 2.6 2.3 6.1 5.9 9.8 12 12.1 1 .4 2.1 0 2.6-1l1.1-2.6-4.5-2-1.5 1.8c-2.9-1.5-4.8-3.4-6.3-6.3l1.8-1.5-1.6-4.2Z" /></svg>
      电话
    </button>
  </div>

  <dialog ref="dialog" class="contact-quiz" aria-labelledby="quiz-title" @click.self="close">
    <div class="quiz-content">
      <h2 id="quiz-title">回答一个大模型问题</h2>
      <p class="quiz-question">{{ current.question }}</p>
      <div class="quiz-options">
        <button v-for="(option, index) in current.options" :key="option" type="button" @click="answer(index)">{{ option }}</button>
      </div>
      <p class="quiz-feedback" aria-live="polite">{{ feedback }}</p>
      <button type="button" class="quiz-close" @click="close">取消</button>
    </div>
  </dialog>
</template>
