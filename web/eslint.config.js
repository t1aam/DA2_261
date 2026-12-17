import js from '@eslint/js';
import globals from 'globals';
import reactHooks from 'eslint-plugin-react-hooks';
import tseslint from 'typescript-eslint';

export default tseslint.config(
  {ignores: ['dist', 'src/theme/dss.*']},
  js.configs.recommended,
  ...tseslint.configs.recommended,
  reactHooks.configs.flat.recommended,
  {files: ['**/*.{ts,tsx}'], languageOptions: {globals: globals.browser}},
  {files: ['**/*.test.{ts,tsx}'], rules: {'react-hooks/globals': 'off'}},
);
