import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react(), {
    name: "monaco-highlight-cancellation",
    enforce: "pre",
    transform(source, id) {
      if (!id.endsWith("/monaco-editor/esm/vs/editor/contrib/wordHighlighter/browser/wordHighlighter.js")) return;
      // Monaco disposes the pending cursor/focus query when a source tab changes.
      // Its error handler treats cancellation as expected and reports other failures.
      const code = source.replaceAll(
        /(this\.runDelayer\.trigger\(\(\) => \{ [^\n]+ \}\));/g,
        "$1.catch(onUnexpectedError);",
      );
      return code === source ? null : { code, map: null };
    },
  }, {
    name: "browser-compiler-preload",
    apply: "build",
    transformIndexHtml: {
      order: "post",
      handler(_html, { bundle }) {
        if (process.env.VITE_PULSE_RUNTIME !== "browser" || !bundle) return;
        const monaco = Object.values(bundle).find(chunk => chunk.type === "chunk" && chunk.name === "vendor-monaco");
        if (!monaco) return;
        // Start fetching the editor while the default workspace is opening. This hint
        // is limited to the browser artifact so local Lab keeps its strict script policy.
        return [{ tag: "script", injectTo: "head-prepend", children: `
(() => {
  const route = location.hash.slice(1).split(/[?#]/)[0];
  if ((route && route !== "/" && route !== "/compiler") || new URLSearchParams(location.search).get("workspace") === "") return;
  const preload = document.createElement("link");
  preload.rel = "modulepreload";
  preload.href = ${JSON.stringify(`./${monaco.fileName}`)};
  preload.fetchPriority = "low";
  document.head.append(preload);
})();
` }];
      },
    },
  }],
  base: "/console/",
  server: {
    port: 5173,
  },
  build: {
    target: "es2020",
    rollupOptions: {
      output: {
        // Path-based groups keep shared helpers out of the math chunk, so KaTeX loads only with the Learn panel.
        manualChunks(id) {
          // Monaco uses dynamic imports, so without this the preload helper lands in vendor-monaco and drags it onto every page.
          if (id.includes("vite/preload-helper")) return "vendor-react";
          if (!id.includes("node_modules")) return undefined;
          if (/node_modules\/(react|react-dom|react-router|react-router-dom|scheduler|@remix-run\/router|clsx|zustand|use-sync-external-store)\//.test(id)) return "vendor-react";
          if (/node_modules\/(recharts|recharts-scale|victory-vendor)\//.test(id)) return "vendor-charts";
          if (/node_modules\/(d3-[a-z-]+|internmap)\//.test(id)) return "vendor-d3";
          if (/node_modules\/(reactflow|@reactflow)\//.test(id)) return "vendor-flow";
          if (/node_modules\/(katex)\//.test(id)) return "vendor-math";
          if (/node_modules\/(monaco-editor|@monaco-editor)\//.test(id)) return "vendor-monaco";
          return undefined;
        },
      },
    },
  },
});
