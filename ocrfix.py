#!/usr/bin/env python3
"""ocrfix - clean up common OCR errors in a plain-text file.

What it does (each step can be switched off):

  1. Normalises ligatures (fi, fl, ...) and strips stray soft hyphens.
     Optionally straightens curly quotes/apostrophes (--straighten).
  2. De-hyphenates words broken across lines, but keeps the hyphen when the
     word really is hyphenated (well-known, twenty-one, mother-in-law, self-...).
  3. Repairs OCR letter confusions (rn->m, vv->w, cl->d, 1->l, I->l, 0->o ...)
     but ONLY in words the spell checker rejects, and only when the result is a
     real word.  "modern" is never touched; "rnodern" becomes "modern".

Spell checking uses aspell or hunspell (command line, ispell -a pipe mode),
falling back to libhunspell via ctypes, or a plain word list.

Usage:
    ocrfix.py book.txt > book.fixed.txt
    ocrfix.py --straighten -o out.txt book.txt
    ocrfix.py --dry-run --suggest book.txt     # report only, change nothing
"""
import argparse
import collections
import ctypes
import glob
import os
import re
import shutil
import subprocess
import sys

# --------------------------------------------------------------------------
# Character tables
# --------------------------------------------------------------------------

LIGATURES = {'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi',
             'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st'}
QUOTES = {'‘': "'", '’': "'", '‚': "'", '‛': "'",
          '′': "'", '“': '"', '”': '"', '„': '"',
          '‟': '"', '″': '"'}

HYPHEN_CHARS = '-­‐‑¬'          # ¬ = "¬", common OCR hyphen
HYPH_END = re.compile(r'(?<=[^\W\d_])[' + HYPHEN_CHARS + r'][ \t]*$')
FRAG = re.compile(r"([^\W\d_]+(?:['’][^\W\d_]+)*)(.*)$", re.S)
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
PROTECTED = re.compile(r'\S+@\S+|(?:https?://|www\.)\S+')
ORDINAL = re.compile(r'^\d+(?:st|nd|rd|th|s)$', re.I)

# (src, dst, cost, expand_case).  Lower cost = more likely OCR confusion.
RULES_L1 = [
    ('rn', 'm', 0.5, True), ('vv', 'w', 0.5, True), ('cl', 'd', 1.0, True),
    ('li', 'h', 1.0, True), ('ii', 'u', 1.0, True), ('tb', 'th', 0.75, True),
    ('m', 'rn', 1.0, True),
    ('1', 'l', 0.5, False), ('1', 'i', 0.75, False), ('1', 'I', 1.0, False),
    ('0', 'o', 0.5, False), ('0', 'O', 0.5, False),
    ('5', 's', 1.0, False), ('5', 'S', 1.0, False), ('8', 'B', 1.0, False),
    ('I', 'l', 0.75, False), ('l', 'I', 0.75, False),
]
RULES_L2 = [   # single-letter shape confusions: riskier, opt-in with --aggressive
    ('h', 'b', 1.5, True), ('b', 'h', 1.5, True), ('c', 'e', 1.5, True),
    ('e', 'c', 1.5, True), ('u', 'n', 1.5, True), ('n', 'u', 1.5, True),
    ('a', 'o', 1.5, True), ('o', 'a', 1.5, True), ('i', 'l', 1.5, True),
    ('l', 'i', 1.5, True), ('t', 'f', 1.5, True), ('f', 't', 1.5, True),
]


def build_rules(aggressive):
    out, seen = [], set()
    for src, dst, cost, expand in RULES_L1 + (RULES_L2 if aggressive else []):
        variants = [(src, dst)]
        if expand:
            variants += [(src.upper(), dst.upper()),
                         (src.capitalize(), dst.capitalize())]
        for s, d in variants:
            if (s, d) not in seen:
                seen.add((s, d))
                out.append((s, d, cost))
    return out


def candidates(word, rules, max_cost, max_subs=3, cap=3000):
    """All strings reachable from `word` by confusion-rule substitutions."""
    best = {word: 0.0}
    frontier = [(word, 0.0)]
    for _ in range(max_subs):
        new = []
        for w, c in frontier:
            for src, dst, cost in rules:
                nc = c + cost
                if nc > max_cost:
                    continue
                start = 0
                while True:
                    i = w.find(src, start)
                    if i < 0:
                        break
                    nw = w[:i] + dst + w[i + len(src):]
                    if nc < best.get(nw, 1e9):
                        best[nw] = nc
                        new.append((nw, nc))
                    start = i + 1
        frontier = new
        if len(best) > cap:
            break
    best.pop(word, None)
    return best


# --------------------------------------------------------------------------
# Spell-check backends
# --------------------------------------------------------------------------

class PipeSpeller:
    """aspell / hunspell in ispell '-a' pipe mode."""

    def __init__(self, cmd):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True,
                                  encoding='utf-8', bufsize=1)
        banner = self.p.stdout.readline()
        if not banner.startswith('@'):
            raise RuntimeError('unexpected spell checker banner: %r' % banner)

    def _query(self, word):
        self.p.stdin.write('^' + word + '\n')
        self.p.stdin.flush()
        lines = []
        while True:
            line = self.p.stdout.readline()
            if line == '':
                raise RuntimeError('spell checker exited')
            line = line.rstrip('\n')
            if line == '':
                return lines
            lines.append(line)

    def check(self, word):
        r = self._query(word)
        return bool(r) and r[0][0] in '*+-'

    def suggest(self, word):
        for line in self._query(word):
            if line[0] in '&?' and ':' in line:
                return [s.strip() for s in line.split(':', 1)[1].split(',')]
        return []


class HunspellLib:
    """libhunspell through ctypes (no command-line binary needed)."""

    DICT_DIRS = ['/usr/share/hunspell', '/usr/share/myspell',
                 '/usr/share/myspell/dicts', '/usr/local/share/hunspell',
                 '/opt/homebrew/share/hunspell', '/Library/Spelling',
                 os.path.expanduser('~/Library/Spelling')]

    def __init__(self, lang):
        libs = []
        for pat in ('/usr/lib/*/libhunspell*.so*', '/usr/lib*/libhunspell*.so*',
                    '/usr/local/lib/libhunspell*', '/opt/homebrew/lib/libhunspell*'):
            libs += glob.glob(pat)
        if not libs:
            raise RuntimeError('libhunspell not found')
        dirs = [d for d in os.environ.get('DICPATH', '').split(':') if d]
        aff = dic = None
        for d in dirs + self.DICT_DIRS:
            if os.path.exists(os.path.join(d, lang + '.aff')):
                aff, dic = (os.path.join(d, lang + '.aff'),
                            os.path.join(d, lang + '.dic'))
                break
        if not aff:
            raise RuntimeError('hunspell dictionary %s not found' % lang)
        L = self.lib = ctypes.CDLL(sorted(libs)[0])
        L.Hunspell_create.restype = ctypes.c_void_p
        L.Hunspell_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        L.Hunspell_spell.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.Hunspell_suggest.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p)),
            ctypes.c_char_p]
        L.Hunspell_free_list.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p)),
            ctypes.c_int]
        self.h = L.Hunspell_create(aff.encode(), dic.encode())

    def check(self, word):
        return bool(self.lib.Hunspell_spell(self.h, word.encode('utf-8')))

    def suggest(self, word):
        out = ctypes.POINTER(ctypes.c_char_p)()
        n = self.lib.Hunspell_suggest(self.h, ctypes.byref(out),
                                      word.encode('utf-8'))
        res = [out[i].decode('utf-8', 'replace') for i in range(n)]
        self.lib.Hunspell_free_list(self.h, ctypes.byref(out), n)
        return res


class WordList:
    def __init__(self, path):
        with open(path, encoding='utf-8', errors='replace') as f:
            self.words = {w.strip().lower() for w in f if w.strip()}

    def check(self, word):
        return word.lower() in self.words

    def suggest(self, word):
        return []


class Speller:
    """Caching wrapper + user 'known words' list."""

    def __init__(self, backend, known=()):
        self.b, self.known = backend, {w.lower() for w in known}
        self._valid, self._sugg = {}, {}

    def valid(self, w):
        w = w.replace('’', "'")
        r = self._valid.get(w)
        if r is None:
            r = self._valid[w] = w.lower() in self.known or self.b.check(w)
        return r

    def suggest(self, w):
        r = self._sugg.get(w)
        if r is None:
            r = self._sugg[w] = self.b.suggest(w.replace('’', "'"))
        return r


def make_speller(args):
    known = []
    if args.known:
        with open(args.known, encoding='utf-8') as f:
            known = [l.strip() for l in f if l.strip()]
    order = ([args.speller] if args.speller != 'auto'
             else ['aspell', 'hunspell', 'hunspell-lib', 'wordlist'])
    errors = []
    for name in order:
        try:
            if name == 'aspell' and shutil.which('aspell'):
                b = PipeSpeller(['aspell', '-a', '-l', args.lang,
                                 '--encoding=utf-8'])
            elif name == 'hunspell' and shutil.which('hunspell'):
                b = PipeSpeller(['hunspell', '-a', '-d', args.lang,
                                 '-i', 'utf-8'])
            elif name == 'hunspell-lib':
                b = HunspellLib(args.lang)
            elif name == 'wordlist':
                path = args.wordlist or next(
                    (p for p in ('/usr/share/dict/words',
                                 '/usr/share/dict/american-english')
                     if os.path.exists(p)), None)
                if not path:
                    raise RuntimeError('no word list (use --wordlist FILE)')
                b = WordList(path)
            else:
                continue
            return Speller(b, known), name
        except Exception as e:                       # try the next backend
            errors.append('%s: %s' % (name, e))
    sys.exit('ocrfix: no spell checker available (%s).\n'
             'Install aspell or hunspell (apt install aspell aspell-en / '
             'brew install aspell), or pass --wordlist FILE.'
             % '; '.join(errors))


# --------------------------------------------------------------------------
# Core logic
# --------------------------------------------------------------------------

class Ctx:
    def __init__(self, args, sp):
        self.args, self.sp = args, sp
        self.compounds, self.counts = set(), collections.Counter()
        self.changes, self.unresolved = [], []
        self.rules = build_rules(args.aggressive)
        self.max_cost = 2.5 if args.aggressive else 2.0

    def scan(self, texts):
        self.counts.clear()
        for t in texts:
            for m in WORD.finditer(t):
                self.counts[m.group(0).lower()] += 1

    def log(self, lineno, kind, before, after, note=''):
        self.changes.append((lineno, kind, before, after, note))


def normalize(items, ctx):
    a = ctx.args
    for it in items:
        t = it[0]
        for k, v in LIGATURES.items():
            t = t.replace(k, v)
        t = re.sub('­(?![ \t]*$)', '', t)       # soft hyphens mid-line
        if a.straighten:
            for k, v in QUOTES.items():
                t = t.replace(k, v)
        it[0] = t


NOISE = set('.,;:\'"`|/\\[]{}()_+~^=<>!‘’‚‛“”')
RIGHT_NOISE = set('|[]{}_\\/~^+=<>')
LEAD_RE = re.compile(r'^[ \t]*(\S{1,2})[ \t]+(?=\S)')
RIGHT_RE = re.compile(r'(?<=\S)[ \t]+(\S{1,2})[ \t]*$')


def clean_margins(items, ctx):
    """Remove scanner-shadow debris at the left/right edge of a line.

    Debris is a lone 1-2 character mark separated from the text by whitespace
    ("] He said", "_ He could", ". ney", "+ light").  Real punctuation is
    attached to its word, so it is left alone.  Exceptions that are kept:
    opening curly quotes, a closing quote while a quotation is open in the
    paragraph, and ellipsis dots.  A lone i / l / | before a lowercase word
    is a misread capital I ("l said"), not debris, and is turned into "I".
    """
    straight = curly = 0
    for it in items:
        line, lineno = it
        if not line.strip():
            straight = curly = 0
            continue
        open_q = straight % 2 == 1 or curly > 0
        new = line
        if new.startswith(' ') and not new.startswith('  '):
            new = new[1:]                     # lone leading space (shadow)
        m = LEAD_RE.match(new)
        if m:
            tok, rest = m.group(1), new[m.end():]
            if tok in ('i', 'l', '|'):
                if rest[0].islower():
                    new = 'I ' + rest
                    ctx.log(lineno, 'margin', tok, 'I')
                elif rest[0].isupper() or not rest[0].isalnum():
                    new = rest
                    ctx.log(lineno, 'margin', tok, '(removed)')
            elif all(c in NOISE for c in tok):
                is_quote = any(c in '"\'’”' for c in tok)
                keep = (tok[0] in '“‘' or rest[0] in '.,;:'
                        or (is_quote and open_q))
                if not keep:
                    new = rest
                    ctx.log(lineno, 'margin', tok, '(removed)')
        m = RIGHT_RE.search(new)
        if m:
            tok = m.group(1)
            before = new[:m.start()]
            if all(c in RIGHT_NOISE for c in tok) or (
                    tok in ('.', ',') and before[-1:] in tuple('.!?"”’)')):
                new = before
                ctx.log(lineno, 'margin', tok, '(removed, right)')
        it[0] = new
        straight += new.count('"')
        curly += new.count('“') - new.count('”')


def decide_hyphen(last, frag, ctx):
    """Return ('join'|'keep', note)."""
    sp = ctx.sp
    joined_ok = sp.valid(last + frag)
    hyph_ok = sp.valid(last) and sp.valid(frag)
    if joined_ok and hyph_ok:                          # both plausible: use document
        if (last + '-' + frag).lower() in ctx.compounds:
            return 'keep', 'document uses hyphenated form'
        return 'join', 'ambiguous' if ctx.args.verbose else ''
    if joined_ok:
        return 'join', ''
    if hyph_ok:
        return 'keep', ''
    if (last + frag).lower() in ctx.counts:
        return 'join', 'document uses joined form'
    if last.lower() in ctx.args.keep_prefix:      # fallback only: nothing else decides
        return 'keep', 'prefix'
    return 'join', 'unverified'


def dehyphenate(items, ctx):
    out, i = [], 0
    while i < len(items):
        text, lineno = items[i]
        m = HYPH_END.search(text)
        if m and not text.rstrip().endswith('--') and i + 1 < len(items):
            nxt = items[i + 1][0]
            fm = FRAG.match(nxt.lstrip())
            if fm and fm.group(1)[0].islower():
                head = text[:m.start()]
                lm = re.search(r'[^\W\d_]+$', head)
                last = lm.group(0) if lm else ''
                frag, rest = fm.group(1), fm.group(2)
                action, note = decide_hyphen(last, frag, ctx)
                punct = re.match(r'\S*', rest).group(0)
                remainder = rest[len(punct):].lstrip()
                joiner = '-' if action == 'keep' else ''
                new = head + joiner + frag + punct
                shown = (last + '-' + frag) if action == 'keep' else last + frag
                if note != '' or ctx.args.verbose:
                    ctx.log(lineno, 'hyphen-' + action, last + '-/' + frag,
                            shown, note)
                else:
                    ctx.log(lineno, 'hyphen-' + action, last + '-/' + frag,
                            shown)
                out.append([new, lineno])
                if remainder:
                    items[i + 1] = [remainder, items[i + 1][1]]
                    i += 1
                else:
                    i += 2
                continue
        out.append([text, lineno])
        i += 1
    return out


def at_sentence_start(line, pos, prev_end):
    before = line[:pos]
    if before.strip(' \t\'"“‘([') == '':
        return prev_end
    return bool(re.search(r'[.!?][\'"”’)\]]*\s+[\'"“‘(\[]*$',
                          before))


def fix_token(tok, ctx, start):
    """Return (new_token | None, status).  status: None | 'name' | 'ambiguous' | ..."""
    sp = ctx.sp
    if len(tok) < 2 or tok.isdigit() or ORDINAL.match(tok):
        return None, None
    if not any(c.isalpha() for c in tok) or sp.valid(tok):
        return None, None
    # mid-sentence Capitalised word that isn't just a leading-I confusion: a name
    if (tok[0].isupper() and not start and tok[0] != 'I' and not tok.isupper()
            and not ctx.args.names):
        return None, 'name?'
    cands = candidates(tok.replace('’', "'"), ctx.rules, ctx.max_cost)
    valids = sorted((c, w) for w, c in cands.items() if sp.valid(w))
    if not valids:
        return None, 'unknown'
    best = valids[0][0]
    top = [w for c, w in valids if c == best]
    supported = [w for w in top if ctx.counts[w.lower()] > 0]
    if len(top) > 1 and supported:
        top = supported
    if len(top) > 1:                                  # let the spell checker vote
        sug = [s.lower() for s in sp.suggest(tok)]
        ranked = [w for s in sug for w in top if w.lower() == s]
        if ranked:
            top = [ranked[0]]
    if len(top) > 1:
        return top, 'ambiguous'
    new = top[0]
    if (ctx.counts[tok.lower()] >= ctx.args.protect_freq
            and ctx.counts[new.lower()] == 0):
        return None, 'frequent'                       # probably a real rare word
    if tok[0].isupper() and new[0].islower() and start:
        new = new[0].upper() + new[1:]
    return new, None


def repair(items, ctx):
    prev_end = True
    for it in items:
        line, lineno = it
        if not line.strip():
            prev_end = True
            continue
        spans = [m.span() for m in PROTECTED.finditer(line)]
        out, last = [], 0
        for m in WORD.finditer(line):
            if any(a <= m.start() < b for a, b in spans):
                continue
            tok = m.group(0)
            start = at_sentence_start(line, m.start(), prev_end)
            if tok in ('l', '1'):             # lone misread pronoun "I"
                before = line[:m.start()].rstrip()
                after = line[m.end():]
                if (tok == 'l' and not before[-1:].isdigit()) or (
                        re.match(r'\s+[a-z]', after)
                        and (start or before[-1:] in tuple(',"\'”’'))):
                    out.append(line[last:m.start()] + 'I')
                    last = m.end()
                    ctx.log(lineno, 'repair', tok, 'I')
                    continue
            new, status = fix_token(tok, ctx, start)
            if isinstance(new, list):
                ctx.unresolved.append((lineno, tok, 'ambiguous: ' + ', '.join(new)))
            elif new:
                out.append(line[last:m.start()] + new)
                last = m.end()
                ctx.log(lineno, 'repair', tok, new)
            elif status in ('unknown', 'name?', 'frequent'):
                ctx.unresolved.append((lineno, tok, status))
        it[0] = ''.join(out) + line[last:]
        prev_end = bool(re.search(r'[.!?][\'"”’)\]]*\s*$', line))


def print_report(ctx, stream, suggest):
    for lineno, kind, before, after, *note in sorted(ctx.changes, key=lambda c: c[0]):
        extra = '   (%s)' % note[0] if note and note[0] else ''
        print('L%-6d %-12s %s -> %s%s' % (lineno, kind, before, after, extra),
              file=stream)
    if suggest:
        for lineno, tok, why in ctx.unresolved:
            s = ctx.sp.suggest(tok)[:5] if why != 'frequent' else []
            tail = ('   try: ' + ', '.join(s)) if s else ''
            print('L%-6d %-12s %s   [%s]%s' % (lineno, '?unresolved', tok,
                                              why, tail), file=stream)
    n = collections.Counter(c[1] for c in ctx.changes)
    print('-- %s; %d unresolved word(s)' % (
        ', '.join('%d %s' % (v, k) for k, v in sorted(n.items())) or 'no changes',
        len(ctx.unresolved)), file=stream)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Fix common OCR errors in a text file.')
    ap.add_argument('file', nargs='?', help='input (default: stdin)')
    ap.add_argument('-o', '--output', help='output file (default: stdout)')
    ap.add_argument('--straighten', action='store_true',
                    help='convert curly quotes/apostrophes to straight ones')
    ap.add_argument('--no-margins', action='store_true',
                    help='skip removal of scan-shadow debris at line edges')
    ap.add_argument('--no-dehyphenate', action='store_true')
    ap.add_argument('--no-repair', action='store_true',
                    help='skip rn->m style letter repair')
    ap.add_argument('--aggressive', action='store_true',
                    help='also try single-letter confusions (h/b, c/e, u/n ...)')
    ap.add_argument('--names', action='store_true',
                    help='also repair mid-sentence Capitalised words '
                         '(default: leave them, they are probably names)')
    ap.add_argument('--protect-freq', type=int, default=3, metavar='N',
                    help='leave an unknown word alone if it occurs >= N times and '
                         'its fix never appears in the text (default 3)')
    ap.add_argument('--keep-prefix', default='self,ex,quasi,vice',
                    help='prefixes that keep their hyphen when the dictionary '
                         'cannot decide (joined form not a word, rest not a word) '
                         '(default: %(default)s)')
    ap.add_argument('--speller', default='auto',
                    choices=['auto', 'aspell', 'hunspell', 'hunspell-lib',
                             'wordlist'])
    ap.add_argument('--lang', default='en_US')
    ap.add_argument('--wordlist', help='word list file (one word per line)')
    ap.add_argument('--known', help='file of extra valid words (names, jargon)')
    ap.add_argument('--report', metavar='FILE',
                    help='write change report to FILE (default: stderr)')
    ap.add_argument('--suggest', action='store_true',
                    help='also list words that could not be fixed, with '
                         'spell-checker suggestions')
    ap.add_argument('-n', '--dry-run', action='store_true',
                    help='print the report only; write no text')
    ap.add_argument('-q', '--quiet', action='store_true', help='no report')
    ap.add_argument('-v', '--verbose', action='store_true')
    args = ap.parse_args(argv)
    args.keep_prefix = {p.strip().lower() for p in args.keep_prefix.split(',')
                        if p.strip()}

    raw = (open(args.file, encoding='utf-8', errors='surrogateescape',
                newline='').read() if args.file
           else sys.stdin.read())
    crlf = '\r\n' in raw
    text = raw.replace('\r\n', '\n')

    sp, backend = make_speller(args)
    ctx = Ctx(args, sp)
    items = [[t, i + 1] for i, t in enumerate(text.split('\n'))]

    normalize(items, ctx)
    if not args.no_margins:
        clean_margins(items, ctx)             # before dehyphenation: ". ney" -> "ney"
    ctx.compounds = {m.group(0).lower() for t, _ in items
                     for m in re.finditer(r'[^\W\d_]+(?:-[^\W\d_]+)+', t)}
    ctx.scan(t for t, _ in items)
    if not args.no_dehyphenate:
        items = dehyphenate(items, ctx)
        ctx.scan(t for t, _ in items)
    if not args.no_repair:
        repair(items, ctx)

    if not args.dry_run:
        result = '\n'.join(t for t, _ in items)
        if crlf:
            result = result.replace('\n', '\r\n')
        if args.output:
            with open(args.output, 'w', encoding='utf-8',
                      errors='surrogateescape', newline='') as f:
                f.write(result)
        else:
            sys.stdout.write(result)
    if not args.quiet:
        if args.report:
            with open(args.report, 'w', encoding='utf-8') as f:
                print_report(ctx, f, args.suggest)
        else:
            print('-- spell checker: %s' % backend, file=sys.stderr)
            print_report(ctx, sys.stderr, args.suggest)


if __name__ == '__main__':
    main()
