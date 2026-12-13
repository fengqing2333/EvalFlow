import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";
export default defineConfig(({ mode }) => ({
  plugins: mode === "offline" ? [viteSingleFile()] : [],
  build: {
    outDir: mode === "offline" ? "../artifacts/v2/public" : "dist",
    sourcemap: false,
  },
}));
