import { defineConfig } from "vite";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const rootDir = fileURLToPath(new URL(".", import.meta.url));

export default defineConfig({
  server: {
    host: "0.0.0.0",
    port: 5173,
    allowedHosts: true
  },
  build: {
    rollupOptions: {
      input: {
        microduck: resolve(rootDir, "microduck.html")
      }
    }
  }
});