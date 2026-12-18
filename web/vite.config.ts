/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173, // forwarded by .devcontainer/devcontainer.json; listed in CORS_ORIGINS
    strictPort: true,
  },
  test: {
    environment: 'node',
  },
})
