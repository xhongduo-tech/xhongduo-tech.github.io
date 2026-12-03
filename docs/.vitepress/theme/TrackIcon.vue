<script setup lang="ts">
withDefaults(defineProps<{ name: string; size?: number }>(), { size: 21 })
</script>

<template>
  <svg class="track-icon" :width="size" :height="size" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <template v-if="name === 'model-mechanics'">
      <circle cx="5" cy="12" r="2.2" /><circle cx="19" cy="5" r="2.2" /><circle cx="19" cy="19" r="2.2" /><circle cx="12" cy="12" r="2.2" />
      <path d="m7 11 3-4.5M14 10l3-3.5M14 14l3 3.5M7 13l3 4.5" />
    </template>
    <template v-else-if="name === 'training-systems'">
      <rect x="7" y="7" width="10" height="10" rx="1.5" /><path d="M9 1.8v3M15 1.8v3M9 19.2v3M15 19.2v3M1.8 9h3M1.8 15h3M19.2 9h3M19.2 15h3" /><path d="M10 10h4v4h-4z" />
    </template>
    <template v-else-if="name === 'training-post-training'">
      <path d="M4 6h16M4 12h16M4 18h16" /><circle cx="9" cy="6" r="2" fill="var(--vp-c-bg)" /><circle cx="15" cy="12" r="2" fill="var(--vp-c-bg)" /><circle cx="11" cy="18" r="2" fill="var(--vp-c-bg)" />
    </template>
    <template v-else-if="name === 'inference-systems'">
      <path d="M3 17h13M3 13h9M3 9h5" /><path d="m14 4 7 7-7 7M3 21h18" />
    </template>
    <template v-else-if="name === 'reasoning-agents'">
      <circle cx="5" cy="5" r="2" /><circle cx="19" cy="5" r="2" /><circle cx="12" cy="19" r="2" /><path d="M5 7v4c0 2 2 3 4 3h6c2 0 4-1 4-3V7M12 14v3" />
    </template>
    <template v-else-if="name === 'application-engineering'">
      <ellipse cx="9" cy="5" rx="6" ry="2.5" /><path d="M3 5v6c0 1.4 2.7 2.5 6 2.5M3 11v6c0 1.4 2.7 2.5 6 2.5 1.2 0 2.3-.1 3.2-.4" /><circle cx="17" cy="16" r="3.5" /><path d="m20 19 2 2" />
    </template>
    <template v-else-if="name === 'evaluation-evidence'">
      <path d="M4 3h16v18H4zM8 16v-3M12 16V9M16 16V6" /><path d="m8 6 1.5 1.5L12 5" />
    </template>
    <template v-else-if="name === 'foundation'">
      <path d="M4 4h12a2 2 0 0 1 2 2v14H6a2 2 0 0 1-2-2V4Z" /><path d="M6 4a2 2 0 0 0-2 2v14M8 8h6M8 12h6M8 16h4" />
    </template>
    <template v-else-if="name === 'research'">
      <circle cx="12" cy="12" r="2" /><ellipse cx="12" cy="12" rx="9" ry="4" /><ellipse cx="12" cy="12" rx="9" ry="4" transform="rotate(60 12 12)" /><ellipse cx="12" cy="12" rx="9" ry="4" transform="rotate(120 12 12)" />
    </template>
    <template v-else-if="name === 'papers'">
      <path d="M6 3h9l3 3v15H6z" /><path d="M15 3v4h4M9 11h6M9 15h6M9 19h4" />
    </template>
    <template v-else>
      <path d="M12 3 20 6v5c0 5-3.5 8.2-8 10-4.5-1.8-8-5-8-10V6l8-3Z" /><path d="m8.5 12 2.2 2.2 4.8-5" />
    </template>
  </svg>
</template>
