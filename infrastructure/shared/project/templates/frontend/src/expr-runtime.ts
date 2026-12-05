// Compiler-owned expression evaluator. Application pages import this module;
// they must not ship a second formula parser.
//
// Supported: numbers, cell references (A1), ranges in function arguments,
// + - * /, unary sign, parentheses, SUM/AVERAGE/COUNT/MIN/MAX. Errors use the
// stable codes below and are returned as display strings, never concatenated
// with the source formula.

export const ERROR_DIV_ZERO = '#DIV/0!';
export const ERROR_REF = '#REF!';
export const ERROR_NAME = '#NAME?';
export const ERROR_GENERIC = '#ERROR!';

const ERROR_VALUES = [ERROR_DIV_ZERO, ERROR_REF, ERROR_NAME, ERROR_GENERIC];

export function isErrorValue(value: string): boolean {
  return ERROR_VALUES.indexOf(value) !== -1;
}

export type CellLookup = (address: string) => string;

class ExprError extends Error {
  readonly code: string;

  constructor(code: string) {
    super(code);
    this.code = code;
  }
}

function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return ERROR_GENERIC;
  if (Object.is(value, -0)) return '0';
  if (Number.isInteger(value)) return String(value);
  return String(Math.round(value * 1e10) / 1e10);
}

function cellParts(address: string): { column: number; row: number } | null {
  const match = /^([A-Za-z]{1,3})([0-9]+)$/.exec(address.trim());
  if (!match) return null;
  let column = 0;
  for (const character of match[1].toUpperCase()) {
    column = column * 26 + (character.charCodeAt(0) - 64);
  }
  const row = Number(match[2]);
  if (!Number.isFinite(row) || row < 1) return null;
  return { column, row };
}

function columnLabel(column: number): string {
  let label = '';
  let value = column;
  while (value > 0) {
    const remainder = (value - 1) % 26;
    label = String.fromCharCode(65 + remainder) + label;
    value = Math.floor((value - 1) / 26);
  }
  return label;
}

function rangeAddresses(start: string, end: string): string[] {
  const from = cellParts(start);
  const to = cellParts(end);
  if (!from || !to) throw new ExprError(ERROR_REF);
  const addresses: string[] = [];
  for (let row = Math.min(from.row, to.row); row <= Math.max(from.row, to.row); row += 1) {
    for (let column = Math.min(from.column, to.column); column <= Math.max(from.column, to.column); column += 1) {
      addresses.push(`${columnLabel(column)}${row}`);
    }
  }
  return addresses;
}

type Argument = { kind: 'range'; start: string; end: string } | { kind: 'value'; value: number };

function cellNumber(address: string, lookup: CellLookup, seen: Set<string>): number {
  if (!cellParts(address)) throw new ExprError(ERROR_REF);
  const raw = lookup(address) ?? '';
  if (raw.trim() === '') return 0;
  if (raw.startsWith('=')) {
    if (seen.has(address)) throw new ExprError(ERROR_REF);
    const next = new Set(seen);
    next.add(address);
    return numberFromDisplay(evaluateExpression(raw, lookup, next));
  }
  const value = Number(raw);
  return Number.isFinite(value) ? value : 0;
}

function numberFromDisplay(display: string): number {
  if (isErrorValue(display)) throw new ExprError(display);
  const value = Number(display);
  if (!Number.isFinite(value)) throw new ExprError(ERROR_GENERIC);
  return value;
}

function argumentNumbers(argument: Argument, lookup: CellLookup, seen: Set<string>): number[] {
  if (argument.kind === 'value') return [argument.value];
  const numbers: number[] = [];
  for (const address of rangeAddresses(argument.start, argument.end)) {
    const raw = lookup(address) ?? '';
    if (raw.trim() === '') continue;
    numbers.push(cellNumber(address, lookup, seen));
  }
  return numbers;
}

function applyFunction(name: string, args: Argument[], lookup: CellLookup, seen: Set<string>): number {
  const upper = name.toUpperCase();
  const numbers: number[] = [];
  for (const argument of args) numbers.push(...argumentNumbers(argument, lookup, seen));
  const total = numbers.reduce((sum, value) => sum + value, 0);
  switch (upper) {
    case 'SUM':
      return total;
    case 'COUNT':
      return numbers.length;
    case 'AVERAGE':
      if (numbers.length === 0) throw new ExprError(ERROR_DIV_ZERO);
      return total / numbers.length;
    case 'MIN':
      if (numbers.length === 0) throw new ExprError(ERROR_GENERIC);
      return Math.min(...numbers);
    case 'MAX':
      if (numbers.length === 0) throw new ExprError(ERROR_GENERIC);
      return Math.max(...numbers);
    default:
      throw new ExprError(ERROR_NAME);
  }
}

/** Evaluate an expression (with or without a leading "=") and return display text. */
export function evaluateExpression(expression: string, lookup: CellLookup,
    seen: Set<string> = new Set<string>()): string {
  const source = expression.startsWith('=') ? expression.slice(1) : expression;
  let position = 0;

  const skip = () => {
    while (position < source.length && /\s/.test(source[position])) position += 1;
  };

  const parseFactor = (): number => {
    skip();
    const character = source[position];
    if (character === undefined) throw new ExprError(ERROR_GENERIC);
    if (character === '-') {
      position += 1;
      return -parseFactor();
    }
    if (character === '+') {
      position += 1;
      return parseFactor();
    }
    if (character === '(') {
      position += 1;
      const value = parseExpression();
      skip();
      if (source[position] !== ')') throw new ExprError(ERROR_GENERIC);
      position += 1;
      return value;
    }
    const number = /^[0-9]+(\.[0-9]+)?/.exec(source.slice(position));
    if (number) {
      position += number[0].length;
      return Number(number[0]);
    }
    const call = /^([A-Za-z][A-Za-z0-9_]*)\s*\(/.exec(source.slice(position));
    if (call) {
      position += call[0].length;
      const args = parseArguments();
      return applyFunction(call[1], args, lookup, seen);
    }
    const reference = /^([A-Za-z]{1,3}[0-9]+)/.exec(source.slice(position));
    if (reference) {
      position += reference[0].length;
      return cellNumber(reference[0].toUpperCase(), lookup, seen);
    }
    const name = /^[A-Za-z_][A-Za-z0-9_]*/.exec(source.slice(position));
    if (name) position += name[0].length;
    throw new ExprError(ERROR_NAME);
  };

  const parseTerm = (): number => {
    let value = parseFactor();
    for (;;) {
      skip();
      if (source[position] === '*') {
        position += 1;
        value *= parseFactor();
      } else if (source[position] === '/') {
        position += 1;
        const divisor = parseFactor();
        if (divisor === 0) throw new ExprError(ERROR_DIV_ZERO);
        value /= divisor;
      } else {
        return value;
      }
    }
  };

  const parseExpression = (): number => {
    let value = parseTerm();
    for (;;) {
      skip();
      if (source[position] === '+') {
        position += 1;
        value += parseTerm();
      } else if (source[position] === '-') {
        position += 1;
        value -= parseTerm();
      } else {
        return value;
      }
    }
  };

  const parseArgument = (): Argument => {
    skip();
    const saved = position;
    const first = /^([A-Za-z]{1,3})([0-9]+)/.exec(source.slice(position));
    if (first) {
      const afterFirst = position + first[0].length;
      if (source[afterFirst] === ':') {
        const second = /^([A-Za-z]{1,3})([0-9]+)/.exec(source.slice(afterFirst + 1));
        if (second) {
          position = afterFirst + 1 + second[0].length;
          return {
            kind: 'range',
            start: `${first[1].toUpperCase()}${first[2]}`,
            end: `${second[1].toUpperCase()}${second[2]}`,
          };
        }
      }
    }
    position = saved;
    return { kind: 'value', value: parseExpression() };
  };

  const parseArguments = (): Argument[] => {
    const args: Argument[] = [];
    skip();
    if (source[position] === ')') {
      position += 1;
      return args;
    }
    for (;;) {
      args.push(parseArgument());
      skip();
      if (source[position] === ',') {
        position += 1;
        continue;
      }
      if (source[position] === ')') {
        position += 1;
        return args;
      }
      throw new ExprError(ERROR_GENERIC);
    }
  };

  try {
    const value = parseExpression();
    skip();
    if (position !== source.length) throw new ExprError(ERROR_GENERIC);
    return formatNumber(value);
  } catch (error) {
    if (error instanceof ExprError) return error.code;
    return ERROR_GENERIC;
  }
}

/** True when a raw cell value is a formula. */
export function isFormula(value: string): boolean {
  return typeof value === 'string' && value.startsWith('=');
}
