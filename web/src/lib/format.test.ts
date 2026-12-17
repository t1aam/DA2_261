import {describe, expect, it} from 'vitest';
import {fmtCell, fmtDate, fmtNum, fmtNumMax, fmtPct} from './format';

const norm = (s: string) => s.replace(/\s/g, ' ');

describe('fmtNum (vi-VN: chấm nghìn, phẩy thập phân)', () => {
  it('số nguyên, 0, âm, số lớn', () => {
    expect(fmtNum(0)).toBe('0');
    expect(fmtNum(1234567)).toBe('1.234.567');
    expect(fmtNum(-1234567)).toBe('-1.234.567');
    expect(fmtNum(1e12)).toBe('1.000.000.000.000');
  });
  it('số chữ số thập phân cố định, làm tròn', () => {
    expect(fmtNum(1234.5, 2)).toBe('1.234,50');
    expect(fmtNum(0.125, 2)).toMatch(/^0,1[23]$/);
    expect(fmtNum(999.999, 0)).toBe('1.000');
  });
  it('giá trị dưới 1000 không có dấu chấm nghìn', () => {
    expect(fmtNum(999)).toBe('999');
    expect(fmtNum(1000)).toBe('1.000');
  });
});

describe('fmtNumMax', () => {
  it('tối đa 6 chữ số thập phân, không đệm số 0', () => {
    expect(fmtNumMax(1.5)).toBe('1,5');
    expect(fmtNumMax(2)).toBe('2');
    expect(fmtNumMax(0.1234567)).toBe('0,123457');
    expect(fmtNumMax(1234567.25)).toBe('1.234.567,25');
  });
});

describe('fmtPct', () => {
  it('tỉ lệ thành phần trăm vi-VN', () => {
    expect(norm(fmtPct(0.123))).toBe('12,3%');
    expect(fmtPct(0, 1)).toBe('0,0%');
    expect(fmtPct(1, 0)).toBe('100%');
    expect(fmtPct(-0.0456, 2)).toBe('-4,56%');
  });
  it('mặc định 1 chữ số thập phân', () => {
    expect(fmtPct(0.5)).toBe('50,0%');
  });
});

describe('fmtDate', () => {
  it('ISO thành dd/mm/yyyy', () => {
    expect(fmtDate('2026-01-02')).toBe('02/01/2026');
    expect(fmtDate('2026-12-31')).toBe('31/12/2026');
  });
  it('ngày không hợp lệ giữ nguyên chuỗi gốc, không ném lỗi', () => {
    expect(fmtDate('không phải ngày')).toBe('không phải ngày');
    expect(fmtDate('')).toBe('');
  });
  it('ngày 29/02 năm nhuận hợp lệ', () => {
    expect(fmtDate('2028-02-29')).toBe('29/02/2028');
  });
});

describe('fmtCell', () => {
  it('null, undefined, chuỗi rỗng là gạch ngang', () => {
    expect(fmtCell(null)).toBe('–');
    expect(fmtCell(undefined)).toBe('–');
    expect(fmtCell('')).toBe('–');
  });
  it('số nguyên 0 chữ số, số thực 2 chữ số', () => {
    expect(fmtCell(12345)).toBe('12.345');
    expect(fmtCell(0)).toBe('0');
    expect(fmtCell(1.5)).toBe('1,50');
  });
  it('NaN và vô cực là gạch ngang', () => {
    expect(fmtCell(Number.NaN)).toBe('–');
    expect(fmtCell(Infinity)).toBe('–');
    expect(fmtCell(-Infinity)).toBe('–');
  });
  it('boolean là Có/Không; chuỗi giữ nguyên (kể cả "0")', () => {
    expect(fmtCell(true)).toBe('Có');
    expect(fmtCell(false)).toBe('Không');
    expect(fmtCell('-0,47%')).toBe('-0,47%');
    expect(fmtCell('0')).toBe('0');
  });
});
