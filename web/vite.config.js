import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { redact } from '@tanstack/redact/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    redact({ preset: 'nano', features: { forwardRef: true } }),
  ],
  resolve: {
    // Vite replaces (not merges) resolve.conditions, so keep the client defaults.
    // The extra `onnxruntime-web-use-extern-wasm` condition selects onnxruntime-web's
    // extern-wasm build (ort.min.mjs). The default "bundle" build inlines a
    // `new URL('...wasm', import.meta.url)` which makes Vite emit a ~28 MB .wasm
    // into dist/assets. The extern build instead loads the .mjs glue + .wasm from
    // `ort.env.wasm.wasmPaths` at runtime (see src/worker.js), so nothing is bundled.
    conditions: ['module', 'browser', 'development|production', 'onnxruntime-web-use-extern-wasm'],
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  server: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
})
