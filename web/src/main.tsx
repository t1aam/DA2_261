import {StrictMode, type ComponentProps} from 'react';
import {createRoot} from 'react-dom/client';
import {BrowserRouter, Link} from 'react-router-dom';
import {Theme} from '@astryxdesign/core/theme';
import {LinkProvider} from '@astryxdesign/core/Link';
import {dssTheme} from './theme/dss.js';
import './global.css';
import {App} from './App';
import {ModeProvider} from './hooks/useMode';

function RouterLink({href, ...rest}: ComponentProps<'a'>) {
  return <Link to={href ?? '#'} {...rest} />;
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <Theme theme={dssTheme} mode="light">
        <LinkProvider component={RouterLink}>
          <ModeProvider>
            <App />
          </ModeProvider>
        </LinkProvider>
      </Theme>
    </BrowserRouter>
  </StrictMode>,
);
