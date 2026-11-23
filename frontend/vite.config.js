import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Frontend dev server runs on 5174, NOT 5173.
// 5173 is used by the TilawatQari frontend on the user's PC,
// so this project uses its own port to avoid that clash.
// Backend (FastAPI) stays separate on port 8000.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5174,
  },
});
