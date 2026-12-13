import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";
export default defineConfig(({ mode }) => ({
  plugins: ["public","offline"].includes(mode) ? [viteSingleFile()] : [],
  build: {
    outDir:
      mode === "public"
        ? "../artifacts/v3/public"
        : mode === "offline"
          ? "../artifacts/v2/public"
          : "dist",
    sourcemap: false,
  },
}));
