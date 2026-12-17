import type {ReactNode} from 'react';
import {Boxes, CalendarClock, Database, Gauge, LineChart, MessagesSquare, PieChart, SlidersHorizontal, Target, type LucideIcon} from 'lucide-react';

export type NavItem = {
  path: string;
  title: string;
  Icon: LucideIcon;
  lead: string;
  empty: {title: string; description: string};
};

export type NavGroup = {title: string; items: NavItem[]};

export const NAV: NavGroup[] = [
  {
    title: 'Thị trường',
    items: [
      {
        path: '/',
        title: 'Tổng quan thị trường',
        Icon: LineChart,
        lead: 'Dữ liệu cập nhật đến phiên gần nhất, số mã có giá và diễn biến của rổ VN30 theo kỳ bạn chọn.',
        empty: {title: 'Chưa có dữ liệu thị trường', description: 'Trang sẽ hiện diễn biến VN30 khi máy chủ phân tích kết nối. Trong lúc chờ, vào Thiết lập để nhập vốn và danh mục đang giữ.'},
      },
    ],
  },
  {
    title: 'Danh mục của bạn',
    items: [
      {
        path: '/thiet-lap',
        title: 'Thiết lập',
        Icon: SlidersHorizontal,
        lead: 'Vốn là tổng tài sản gồm tiền mặt và cổ phiếu đang giữ.',
        empty: {title: 'Chưa có thiết lập', description: 'Nhập vốn, chọn hồ sơ rủi ro và cổ phiếu đang giữ để các trang khác tính khuyến nghị cho bạn.'},
      },
      {
        path: '/phuong-an',
        title: 'Phương án danh mục',
        Icon: PieChart,
        lead: 'Các phương án tỷ trọng đã qua luật cứng, theo hồ sơ rủi ro và giới hạn mỗi mã, mỗi ngành của bạn.',
        empty: {title: 'Chưa có phương án để so sánh', description: 'Lưu thiết lập ở trang Thiết lập, hệ thống sẽ dựng các phương án danh mục tương ứng.'},
      },
      {
        path: '/kich-ban',
        title: 'Kịch bản',
        Icon: Boxes,
        lead: 'Kịch bản chỉ mô phỏng, không lưu lại; lợi suất tính cho kỳ giữ theo thiết lập.',
        empty: {title: 'Chưa có kịch bản nào', description: 'Chọn một kịch bản thị trường hoặc thử một giao dịch giả định để xem danh mục thay đổi thế nào.'},
      },
      {
        path: '/khuyen-nghi',
        title: 'Khuyến nghị',
        Icon: Target,
        lead: 'Tỷ trọng hiện tại, tỷ trọng mục tiêu và danh sách lệnh mua bán kèm lý do và luật đã kiểm tra.',
        empty: {title: 'Chưa có khuyến nghị', description: 'Lưu thiết lập ở trang Thiết lập, sau đó quay lại đây để xem danh sách lệnh và duyệt khuyến nghị.'},
      },
      {
        path: '/theo-doi',
        title: 'Theo dõi danh mục',
        Icon: Gauge,
        lead: 'So sánh danh mục bạn đang giữ với khuyến nghị gần nhất và theo dõi mức lệch.',
        empty: {title: 'Chưa có danh mục để theo dõi', description: 'Nhập cổ phiếu đang giữ và giá vốn ở trang Thiết lập để bắt đầu theo dõi.'},
      },
      {
        path: '/tro-ly',
        title: 'Trợ lý',
        Icon: MessagesSquare,
        lead: 'Hỏi về khuyến nghị, rủi ro, thị trường hay một mã cổ phiếu. Trợ lý chỉ đọc dữ liệu của hệ thống, không thay đổi danh mục và không đặt lệnh.',
        empty: {title: 'Chưa có cuộc trò chuyện', description: 'Đặt câu hỏi đầu tiên, ví dụ: vì sao hệ thống đề xuất bán một mã đang giữ?'},
      },
    ],
  },
  {
    title: 'Đánh giá hệ thống',
    items: [
      {
        path: '/backtest',
        title: 'Backtest và đánh giá',
        Icon: CalendarClock,
        lead: 'Mô phỏng quá khứ theo rổ VN30 từng thời kỳ, có tính phí giao dịch và thuế bán.',
        empty: {title: 'Chưa có kết quả backtest', description: 'Kết quả hiện khi máy chủ phân tích có lần chạy backtest đã lưu.'},
      },
      {
        path: '/du-lieu-mo-hinh',
        title: 'Dữ liệu và mô hình',
        Icon: Database,
        lead: 'Dữ liệu cập nhật đến phiên gần nhất, số mã có giá phiên đó và tình trạng mô hình.',
        empty: {title: 'Chưa có thông tin dữ liệu và mô hình', description: 'Trang hiện nhật ký nạp dữ liệu và mô hình khi máy chủ phân tích kết nối.'},
      },
    ],
  },
];

export const ICON_PROPS = {size: 16, strokeWidth: 1.5, 'aria-hidden': true} as const;

export const iconOf = (Icon: LucideIcon): ReactNode => <Icon {...ICON_PROPS} />;
