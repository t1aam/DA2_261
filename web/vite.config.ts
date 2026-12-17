import {defineConfig} from 'vite';
import react from '@vitejs/plugin-react';
import stylex from '@stylexjs/unplugin';

export default defineConfig(({command}) => ({
  plugins: [stylex.vite({dev: command === 'serve', useCSSLayers: true}), react()],
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {name: 'vendor-react', test: /node_modules[/\\](react|react-dom|react-router|react-router-dom|scheduler|@remix-run)[/\\]/, priority: 3},
            {name: 'vendor-charts', test: /node_modules[/\\](recharts|d3-[^/\\]+|victory-vendor|internmap|decimal\.js-light|es-toolkit|immer|redux|reselect|react-redux|@reduxjs)[/\\]/, priority: 2},
            {name: 'vendor-astryx', test: /node_modules[/\\]@astryxdesign[/\\]/, priority: 1, minSize: 150000, maxSize: 450000},
          ],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {'/api': 'http://127.0.0.1:8600'},
  },
}));
