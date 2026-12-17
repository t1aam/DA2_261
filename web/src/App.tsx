import {Suspense} from 'react';
import {NavLink, Route, Routes, useLocation} from 'react-router-dom';
import * as stylex from '@stylexjs/stylex';
import {AppShell} from '@astryxdesign/core/AppShell';
import {SideNav, SideNavItem, SideNavSection} from '@astryxdesign/core/SideNav';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {Tooltip} from '@astryxdesign/core/Tooltip';
import {spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {DemoBanner} from './components/DemoBanner';
import {NAV, iconOf} from './nav';
import {PAGES} from './pages';
import {PlaceholderPage} from './pages/PlaceholderPage';
import {MODES, MODE_HELP, useMode, type Mode} from './hooks/useMode';

const s = stylex.create({
  sidenav: {width: 256, minWidth: 256},
  brand: {display: 'block', padding: spacingVars['--spacing-3']},
  logo: {display: 'block', height: 32, width: 'auto'},
  footer: {padding: spacingVars['--spacing-3']},
  banner: {paddingTop: spacingVars['--spacing-4']},
  page: {width: '100%', maxWidth: 1440, marginInline: 'auto', paddingInline: spacingVars['--spacing-6'], paddingBottom: spacingVars['--spacing-10'], boxSizing: 'border-box', minWidth: 0},
});

function ModeSwitch() {
  const {mode, setMode} = useMode();
  return (
    <Tooltip content={MODE_HELP} placement="above">
      <SegmentedControl label="Chế độ hiển thị" value={mode} onChange={(v) => setMode(v as Mode)} layout="fill" size="sm">
        {MODES.map((m) => (
          <SegmentedControlItem key={m} value={m} label={m} />
        ))}
      </SegmentedControl>
    </Tooltip>
  );
}

function Navigation() {
  const {pathname} = useLocation();
  return (
    <SideNav
      aria-label="Điều hướng chính"
      xstyle={s.sidenav}
      header={
        <NavLink to="/" aria-label="DSS VN30, về trang Tổng quan thị trường" {...stylex.props(s.brand)}>
          <img src="/logo.svg" alt="" width={150} height={40} {...stylex.props(s.logo)} />
        </NavLink>
      }
      footer={
        <div {...stylex.props(s.footer)}>
          <ModeSwitch />
        </div>
      }>
      {NAV.map((g) => (
        <SideNavSection key={g.title} title={g.title}>
          {g.items.map((it) => (
            <SideNavItem key={it.path} label={it.title} href={it.path} icon={iconOf(it.Icon)} isSelected={pathname === it.path} />
          ))}
        </SideNavSection>
      ))}
    </SideNav>
  );
}

export function App() {
  return (
    <AppShell variant="section" sideNav={<Navigation />}>
      <div {...stylex.props(s.page)}>
        <div {...stylex.props(s.banner)}>
          <DemoBanner />
        </div>
        <Suspense fallback={<Skeleton height={320} aria-busy="true" aria-label="Đang tải trang" />}>
          <Routes>
            {NAV.flatMap((g) => g.items).map((it) => {
              const Page = PAGES[it.path];
              return <Route key={it.path} path={it.path} element={Page ? <Page /> : <PlaceholderPage item={it} />} />;
            })}
            <Route path="*" element={<PlaceholderPage item={{...NAV[0]!.items[0]!, title: 'Không tìm thấy trang', lead: 'Đường dẫn này không có trong hệ thống.', empty: {title: 'Trang không tồn tại', description: 'Chọn một mục ở thanh bên hoặc quay lại Tổng quan thị trường.'}}} />} />
          </Routes>
        </Suspense>
      </div>
    </AppShell>
  );
}
