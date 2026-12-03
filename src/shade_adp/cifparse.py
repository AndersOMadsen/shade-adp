"""
A small pure-Python CIF 1.1 reader with in-place editing.

Why not PyCifRW: it ships compiled wheels only, so it cannot run in the browser
(Pyodide / stlite), and it re-serialises the whole file on output.  Here every value
keeps its position in the original text, so SHADE can change just the H-atom ADP
entries and leave the rest of the user's CIF (layout, comments, other blocks) as it was.

Supported: data_ blocks, save_ frames (skipped), comments, unquoted / 'single' /
"double"-quoted values, ;-delimited text fields, loop_.  CIF2 lists/tables are not.
"""

import re
from typing import Dict, List, Optional, Tuple


class CifSyntaxError(ValueError):
    pass


class Token:
    __slots__ = ('kind', 'text', 'start', 'end', 'line')

    def __init__(self, kind, text, start, end, line):
        self.kind, self.text, self.start, self.end, self.line = kind, text, start, end, line

    def __repr__(self):
        return 'Token(%s, %r, line %d)' % (self.kind, self.text, self.line)


_WS = ' \t\r\n'


def tokenize(text: str) -> List[Token]:
    """Tokens of kinds: data, save, loop, global, stop, tag, value (value text without quotes)."""
    toks = []
    i, n, line = 0, len(text), 1
    at_line_start = True
    while i < n:
        c = text[i]
        if c == '\n':
            line += 1
            i += 1
            at_line_start = True
            continue
        if c in ' \t\r':
            if c != '\r':
                at_line_start = False      # ';' opens a text field only in column 1
            i += 1
            continue
        if c == '#':
            j = text.find('\n', i)
            i = n if j < 0 else j
            continue
        if c == ';' and at_line_start:
            # text field: up to a line starting with ';'
            m = re.compile(r'\n;').search(text, i + 1)
            if not m:
                raise CifSyntaxError('unterminated ;-text field starting on line %d' % line)
            body = text[i + 1:m.start()]
            if body.startswith('\r'):
                body = body[1:]
            if body.startswith('\n'):
                body = body[1:]
            end = m.start() + 2
            toks.append(Token('value', body, i, end, line))
            line += text.count('\n', i, end)
            i = end
            at_line_start = False
            continue
        at_line_start = False
        if c in '\'"':
            # quoted value: closing quote followed by whitespace or end of text
            j = i + 1
            while True:
                j = text.find(c, j)
                if j < 0 or text[j:j + 1] == '\n':
                    raise CifSyntaxError('unterminated quoted value on line %d' % line)
                nl = text.find('\n', i)
                if 0 <= nl < j:
                    raise CifSyntaxError('unterminated quoted value on line %d' % line)
                if j + 1 >= n or text[j + 1] in _WS:
                    break
                j += 1
            toks.append(Token('value', text[i + 1:j], i, j + 1, line))
            i = j + 1
            continue
        # unquoted word
        j = i
        while j < n and text[j] not in _WS:
            j += 1
        word = text[i:j]
        low = word.lower()
        if low.startswith('data_'):
            kind = 'data'
        elif low.startswith('save_'):
            kind = 'save'
        elif low == 'loop_':
            kind = 'loop'
        elif low == 'global_':
            kind = 'global'
        elif low == 'stop_':
            kind = 'stop'
        elif word.startswith('_'):
            kind = 'tag'
        elif word.startswith('[') or word.startswith('{'):
            raise CifSyntaxError('CIF2 list/table values are not supported (line %d)' % line)
        else:
            kind = 'value'
        toks.append(Token(kind, word, i, j, line))
        i = j
    return toks


class Loop:
    def __init__(self, tags: List[str]):
        self.tags = tags                    # lower-case tag names, in order
        self.rows: List[List[Token]] = []
        self.end = 0                        # text offset after the last value

    def column(self, tag) -> List[Token]:
        k = self.tags.index(tag.lower())
        return [r[k] for r in self.rows]


class Block:
    """One data block.  block[tag] -> str (single item) or list of str (loop column)."""

    def __init__(self, name: str, start: int):
        self.name = name
        self.start = start
        self.end = start
        self.items: Dict[str, Token] = {}
        self.loops: List[Loop] = []
        self._loop_of: Dict[str, Loop] = {}

    def __contains__(self, tag):
        t = tag.lower()
        return t in self.items or t in self._loop_of

    def __getitem__(self, tag):
        t = tag.lower()
        if t in self.items:
            return self.items[t].text
        if t in self._loop_of:
            return [tok.text for tok in self._loop_of[t].column(t)]
        raise KeyError(tag)

    def get(self, tag, default=None):
        return self[tag] if tag in self else default

    def loop(self, tag) -> Optional[Loop]:
        return self._loop_of.get(tag.lower())

    def token(self, tag) -> Optional[Token]:
        return self.items.get(tag.lower())

    def keys(self):
        return list(self.items) + [t for lp in self.loops for t in lp.tags]


class CifDocument:
    def __init__(self, text: str):
        self.text = text
        self.blocks: List[Block] = []
        self._parse(tokenize(text))

    def keys(self):
        return [b.name for b in self.blocks]

    def __getitem__(self, name):
        for b in self.blocks:
            if b.name.lower() == name.lower():
                return b
        raise KeyError(name)

    def _parse(self, toks):
        blk = None
        i, n = 0, len(toks)
        in_save = False
        while i < n:
            t = toks[i]
            if t.kind == 'data':
                if blk is not None:
                    blk.end = t.start
                blk = Block(t.text[5:], t.start)
                if any(b.name.lower() == blk.name.lower() for b in self.blocks):
                    raise CifSyntaxError('duplicate data block name %r' % blk.name)
                self.blocks.append(blk)
                in_save = False
                i += 1
                continue
            if t.kind == 'save':
                in_save = len(t.text) > 5          # save_name opens, bare save_ closes
                i += 1
                continue
            if blk is None:
                if t.kind == 'global':
                    i += 1
                    continue
                raise CifSyntaxError('data before the first data_ block (line %d)' % t.line)
            if t.kind == 'tag':
                if i + 1 >= n or toks[i + 1].kind != 'value':
                    raise CifSyntaxError('tag %s on line %d has no value' % (t.text, t.line))
                if not in_save:
                    tag = t.text.lower()
                    if tag in blk:
                        raise CifSyntaxError('duplicate tag %s in block %s' % (t.text, blk.name))
                    blk.items[tag] = toks[i + 1]
                i += 2
                continue
            if t.kind == 'loop':
                j = i + 1
                tags = []
                while j < n and toks[j].kind == 'tag':
                    tags.append(toks[j].text.lower())
                    j += 1
                if not tags:
                    raise CifSyntaxError('loop_ without tags on line %d' % t.line)
                vals = []
                while j < n and toks[j].kind == 'value':
                    vals.append(toks[j])
                    j += 1
                if len(vals) % len(tags):
                    raise CifSyntaxError('loop starting on line %d: %d values for %d tags'
                                         % (t.line, len(vals), len(tags)))
                if not in_save:
                    lp = Loop(tags)
                    lp.rows = [vals[k:k + len(tags)] for k in range(0, len(vals), len(tags))]
                    lp.end = vals[-1].end if vals else toks[j - 1].end
                    for tag in tags:
                        if tag in blk:
                            raise CifSyntaxError('duplicate tag %s in block %s' % (tag, blk.name))
                        blk._loop_of[tag] = lp
                    blk.loops.append(lp)
                i = j
                continue
            if t.kind == 'value':
                raise CifSyntaxError('value %r without a tag on line %d' % (t.text[:30], t.line))
            i += 1          # stop_ / global_ inside a block: ignore
        if blk is not None:
            blk.end = len(self.text)


def format_value(s: str) -> str:
    """Quote a value if CIF syntax needs it."""
    if s == '':
        return "''"
    if '\n' in s:
        return '\n;' + s + '\n;\n'
    needs = any(ch in s for ch in ' \t') or s[0] in '_#$\'";[]' or \
        s.lower() in ('loop_', 'stop_', 'global_') or s.lower().startswith(('data_', 'save_'))
    if not needs:
        return s
    return "'%s'" % s if "'" not in s else '"%s"' % s


class Editor:
    """Collects replacements/insertions on the original text and applies them at once."""

    def __init__(self, text: str):
        self.text = text
        self.edits: List[Tuple[int, int, str]] = []      # (start, end, new_text)

    def replace(self, tok: Token, new_value: str):
        self.edits.append((tok.start, tok.end, format_value(new_value)))

    def insert(self, pos: int, new_text: str):
        self.edits.append((pos, pos, new_text))

    def result(self) -> str:
        out = self.text
        for start, end, new in sorted(self.edits, key=lambda e: (e[0], e[1]), reverse=True):
            out = out[:start] + new + out[end:]
        return out
