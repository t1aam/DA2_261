import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Button} from '@astryxdesign/core/Button';
import {PageHeader} from '../components/PageHeader';
import type {NavItem} from '../nav';

export function PlaceholderPage({item}: {item: NavItem}) {
  return (
    <>
      <PageHeader title={item.title} lead={item.lead} />
      <EmptyState
        title={item.empty.title}
        description={item.empty.description}
        actions={item.path === '/thiet-lap' ? undefined : <Button label="Mở trang Thiết lập" variant="secondary" href="/thiet-lap" />}
      />
    </>
  );
}
