import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';
import {transformLegacyWebViewCss} from './src/utils/legacyCssCompat';

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      {
        name: 'legacy-webview-css-downlevel',
        apply: 'build',
        generateBundle(_options, bundle) {
          for (const asset of Object.values(bundle)) {
            if (
              asset.type === 'asset' &&
              asset.fileName.endsWith('.css') &&
              typeof asset.source === 'string'
            ) {
              asset.source = transformLegacyWebViewCss(asset.source);
            }
          }
        },
      },
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
          const distDownloads = path.resolve(distDir, 'downloads');
          if (fs.existsSync(distDownloads)) {
            fs.rmSync(distDownloads, {recursive: true, force: true});
          }
        },
      },
    ],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    build: {
      target: 'chrome80',
      cssTarget: 'chrome80',
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
