"""Checks the documentation and the website against the program: options, API routes, links, and the alpha notice.

usage: python tools/docs.py          Standard library only.
"""
import html.parser, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def read(name):
    with open(os.path.join(ROOT, name), encoding='utf-8') as f: return f.read()

class Page(html.parser.HTMLParser):
    """What a web page links to, the ids it has, its commands and its text."""
    def __init__(self, text):
        super().__init__(); self.links, self.ids, self.code, self.text, self.inside = [], set(), [], '', []
        self.feed(text)
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a: self.ids.add(a['id'])
        for k in ('href', 'src'):
            if k in a: self.links.append(a[k])
        if tag in ('pre', 'script', 'style'): self.inside.append(tag)
        if tag == 'pre': self.code.append('')
    def handle_endtag(self, tag):
        if self.inside and self.inside[-1] == tag: self.inside.pop()
    def handle_data(self, data):
        if 'pre' in self.inside: self.code[-1] += data
        if not self.inside: self.text += data

def anchors(text):
    """The names GitHub gives the headings of a Markdown file."""
    text = re.sub(r'```.*?```', '', text, flags=re.S)
    return {re.sub(r'[^\w\- ]', '', h.strip().lower()).replace(' ', '-') for h in re.findall(r'^#+ (.*)$', text, re.M)}

def main():
    bad = []
    pages = ['README.md', 'DISCLAIMER.md', 'CONTRIBUTING.md', *sorted('docs/' + n for n in os.listdir(os.path.join(ROOT, 'docs')) if n.endswith('.md')), 'site/index.html']
    known = set(re.findall(r'a == "(--?[a-z-]+)"', read('src/main.blood')))
    # Those it only passes over.
    known |= {o for names in re.findall(r'IDLE\w*: str = "([^"]+)"', read('src/server/stand_in.blood')) for o in names.split()}
    if len(known) < 40: bad.append('main.blood no longer lists its options the way this looks for them')
    for name in pages:
        text = read(name)
        if name.endswith('.html'): p = Page(text); links, code, words = p.links, p.code, p.text
        else: links, code, words = re.findall(r'\]\(([^)\s]+)\)', text), re.findall(r'```.*?\n(.*?)```', text, re.S), text
        words = words.lower()
        if 'alpha' not in words or ('disclaimer' not in words and 'warranty' not in words): bad.append(f'{name}: no alpha notice with a disclaimer')
        for link in links:
            # The website links to files on GitHub, which are the ones here.
            own = re.match(r'https://github\.com/killerapp/blama/blob/main/(.*)', link)
            if own: link = os.path.relpath(own[1], os.path.dirname(name) or '.').replace(os.sep, '/')
            elif re.match(r'(https?|mailto|data):', link): continue
            path, _, part = link.partition('#')
            target = os.path.normpath(os.path.join(os.path.dirname(name), path)) if path else name
            if not os.path.exists(os.path.join(ROOT, target)): bad.append(f'{name}: links to {link}, which is not there'); continue
            if part and part not in (Page(read(target)).ids if target.endswith('.html') else anchors(read(target))): bad.append(f'{name}: {link} has no such heading')
        # Commands may go on in the next line, after a \ (or a ` in PowerShell).
        for line in re.sub(r'[\\`]\n', ' ', '\n'.join(code)).split('\n'):
            command = re.match(r'(?:.*\s)?(?:\S*[/\\])?blama(?:\.exe)?\s+(.*)', line.split(' #')[0])
            if not command or re.match(r'\s*(blood|cd|git|python|gh|curl)\b', line): continue
            for option in re.findall(r'(?<!\S)(--?[a-z][a-z-]*)', command[1]):
                if option not in known: bad.append(f'{name}: blama has no option {option}: {line.strip()}')
    routes = {(m.upper(), r) for m, r in re.findall(r'b\.add(?:_stream)?\(\.(\w+), "([^"]+)"', read('src/server/serve.blood'))}
    listed = {(m, r) for m, r in re.findall(r'^\| (GET|POST) \| `([^`]+)` \|', read('docs/api.md'), re.M)}
    if not routes: bad.append('serve.blood no longer lists its routes the way this looks for them')
    bad += [f'docs/api.md: {m} {r} is missing' for m, r in sorted(routes - listed)] + [f'docs/api.md: {m} {r} is not in the program' for m, r in sorted(listed - routes)]
    built = re.search(r'^\s*version: "([^"]+)"', read('package.blood'), re.M)[1]
    said = re.search(r'VERSION: str = "([^"]+)"', read('src/main.blood'))[1]
    if said != built: bad.append(f'src/main.blood says version {said}, package.blood {built}')
    # The speeds on the website are those of the documentation.
    pairs = lambda pattern, text: [(name.lower(), int(a.replace(',', '')), int(b.replace(',', ''))) for name, a, b in re.findall(pattern, text, re.M)]
    table = pairs(r'^\| ([^|]+) \| ([\d,]+) \| ([\d,]+) \|$', read('docs/status.md'))
    shown = pairs(r"\['([^']+)', (\d+), (\d+)\]", read('site/index.html'))
    if not table or shown != table: bad.append(f'site/index.html: the speeds are {shown}, but docs/status.md has {table}')
    # So are the testers' tables.
    told = [r for r in re.findall(r'^\| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$', read('docs/status.md').replace('**', ''), re.M) if r[0] != 'Scene' and '---' not in r[0]]
    tested = re.findall(r'<tr><td>(.+?)</td><td>(.+?)</td><td>(.+?)</td><td>(.+?)</td></tr>', re.sub('</?b>', '', read('site/index.html')))
    if not told or told != tested: bad.append(f"site/index.html: the testers' tables differ from docs/status.md: {sorted({*told} ^ {*tested})}")
    drawn = pairs(r'^data-speed="([^"]+?),(\d+),(\d+)"', read('docs/images/speed.svg').replace('<g ', '\n'))
    if drawn != table: bad.append(f'docs/images/speed.svg: the speeds are {drawn}, but docs/status.md has {table}')
    print('\n'.join(bad) if bad else f'{len(pages)} pages match the program: {len(known)} options, {len(routes)} routes')
    return bool(bad)

if __name__ == '__main__':
    if len(sys.argv) > 1: sys.exit(__doc__)
    sys.exit(main())
