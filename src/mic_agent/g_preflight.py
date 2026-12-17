"""Pre-run development check for a new adapter study (lessons L-5, L-7, L-8; open questions T-14, T-15).

A study declares a small JSON *card* before any scored run. ``check_card`` validates it strictly and returns
``status='pass'`` only when every check below passes. Anything missing, unknown or unverified fails (fail-closed).

- P-1 data definitions: typed fields, one target, a unit, a unit source and a provenance for each field.
- P-2 target identities: an exact-identity scan between inputs and target was run on dev rows and found none.
- P-3 indirect routes: every derived field says whether it uses excluded data, and how much that matters.
- P-4 reference parity: whether the reference reproduces a published number (checked here when it claims to).
- P-5 split isolation: disjoint dev / held-out / fresh units, and selection uses dev only.
- P-6 menu reachability: which menu entries each strategy *can* and *must* propose at its actual order and budget,
  computed by running the real Roadmap G ``search_strategy`` (exhaustively for ``coverage_adaptive``).
- P-7 baselines and controls: at least one simple baseline; each blocking control states its run-level false-alarm
  rate (computed here for an all-units rule) and its power.

What this is not. It checks the card the study declares, and the identity helper ``scan_identities`` only tests the
relations listed in its docstring. It does not read data files, cannot prove the declarations are true, and cannot
detect every leak or every defect. A pass means "nothing declared is missing or inconsistent", not "the study is sound".
The card must be self-contained: any value that looks like a file path or URL is refused, and nothing is loaded.

Standalone use. When the Roadmap G study module ``g_search`` is not installed beside this file (a public export
without it), P-6 runs on ``_lite_search()`` below: a copy of the search constants and of ``check_portfolio`` /
``search_strategy`` for the grid, random, coverage and fallback-selector strategies, with no live proposer. When
``g_search`` is present it is always used, unchanged. Parity of the two is a test (``tests/test_public_export.py``).
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import math
import random
import re
import types

import numpy as np

try:
    from . import g_search
except ImportError:                              # only the absence of g_search itself selects the built-in copy
    if importlib.util.find_spec(f'{__package__}.g_search') is not None:
        raise
    g_search = None

SCHEMA = 1
MAX_CARD_BYTES = 200_000
MAX_ENUMERATED_RUNS = 50_000
DATA_CLASSES = ('public', 'synthetic')
ROLES = ('input', 'target', 'group')
UNIT_SOURCES = ('generator', 'documented', 'measured', 'derived', 'llm_parsed', 'unknown')
PROVENANCE = ('generator', 'published_dataset', 'instrument_export', 'operator_log', 'derived', 'unknown')
IDENTITY = ('absent', 'present', 'not_checked')
USES = ('no', 'yes', 'unknown')
IMPACT = ('none', 'negligible', 'material', 'unknown')
PARITY = ('reproduces_published', 'internal_parity_only', 'not_reproduced', 'not_applicable_synthetic', 'not_checked')
SELECTOR = ('fallback', 'live')
RULES = ('all_units', 'run_level')
FIXED = 'fixed_order'
MAX_INT = 10 ** 6                             # units, budgets: far above any study here, small enough to stay exact
_FILE_LIKE = re.compile(r'(://|^[/~]|^\.\.?/|\\|\S/\S*\.[A-Za-z]\w{0,9}\b|\.(json|jsonl|csv|tsv|h5|hdf5|npy|npz|'
                        r'parquet|pkl|pickle|ya?ml|txt|env|tif|tiff|png|dm3|dm4|emd|dat)$)', re.I)


class CardError(ValueError):
    """The card is malformed or unsafe. Nothing was checked."""


# ================================================================ strict typed parsing
def _no_dupes(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise CardError(f'duplicate key in a JSON object: {sorted(k for k in set(keys) if keys.count(k) > 1)}')
    return dict(pairs)


def _no_constant(name):
    raise CardError(f'non-finite number {name} is not allowed')


def load_card(text: str) -> dict:
    """Parse card JSON text: size-capped, duplicate keys and NaN/Infinity refused. Then ``validate_card``."""
    if not isinstance(text, str) or len(text.encode()) > MAX_CARD_BYTES:
        raise CardError(f'card must be JSON text of at most {MAX_CARD_BYTES} bytes')
    try:
        card = json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_no_constant)
    except (ValueError, RecursionError) as exc:      # JSONDecodeError, huge integers, deep nesting
        raise CardError(f'not valid JSON: {type(exc).__name__}: {str(exc)[:200]}') from None
    return validate_card(card)


def _obj(d, where, required, optional=()):
    if not isinstance(d, dict):
        raise CardError(f'{where}: expected an object')
    extra = set(d) - set(required) - set(optional)
    missing = set(required) - set(d)
    if extra or missing:
        raise CardError(f'{where}: unknown keys {sorted(extra)}, missing keys {sorted(missing)}')
    return d


def _str(v, where, choices=None):
    if not isinstance(v, str) or not v.strip() or len(v) > 300:
        raise CardError(f'{where}: expected a non-empty string of at most 300 characters')
    try:
        v.encode('utf-8')
    except UnicodeEncodeError:
        raise CardError(f'{where}: not valid UTF-8 text') from None
    if choices is not None and v not in choices:
        raise CardError(f'{where}: {v!r} is not one of {list(choices)}')
    if choices is None and _FILE_LIKE.search(v.strip()):
        raise CardError(f'{where}: {v!r} looks like a file path or URL; the card must be self-contained')
    return v


def _num(v, where, lo=-math.inf, hi=math.inf):
    if isinstance(v, int) and not isinstance(v, bool) and abs(v) > MAX_INT:
        raise CardError(f'{where}: integer out of range')
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise CardError(f'{where}: expected a finite number in [{lo}, {hi}]')
    return float(v)


def _int(v, where, lo=0):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= MAX_INT:
        raise CardError(f'{where}: expected an integer in [{lo}, {MAX_INT}]')
    return v


def _list(v, where, item, min_len=0):
    if not isinstance(v, list) or len(v) < min_len:
        raise CardError(f'{where}: expected a list of at least {min_len} items')
    return [item(x, f'{where}[{i}]') for i, x in enumerate(v)]


def _uid(v, where):
    if isinstance(v, int) and not isinstance(v, bool):
        if abs(v) > 2 ** 53:
            raise CardError(f'{where}: unit id out of range')
        return v
    return _str(v, where)


def validate_card(card) -> dict:
    """Check every key and type. Raises ``CardError``; returns the same card when it is well formed."""
    _obj(card, 'card', ('schema', 'study', 'data_class', 'fields', 'excluded', 'routes', 'identities', 'reference',
                        'splits', 'search', 'baselines', 'controls'))
    if type(card['schema']) is not int or card['schema'] != SCHEMA:
        raise CardError(f'card.schema: expected {SCHEMA}')
    _str(card['study'], 'card.study')
    _str(card['data_class'], 'card.data_class', DATA_CLASSES)
    for i, f in enumerate(_list(card['fields'], 'card.fields', lambda x, w: x, 1)):
        w = f'card.fields[{i}]'
        _obj(f, w, ('name', 'role', 'unit', 'unit_source', 'provenance'))
        _str(f['name'], w + '.name'), _str(f['role'], w + '.role', ROLES), _str(f['unit'], w + '.unit')
        _str(f['unit_source'], w + '.unit_source', UNIT_SOURCES), _str(f['provenance'], w + '.provenance', PROVENANCE)
    _list(card['excluded'], 'card.excluded', _str)
    for i, r in enumerate(_list(card['routes'], 'card.routes', lambda x, w: x)):
        w = f'card.routes[{i}]'
        _obj(r, w, ('field', 'uses_excluded', 'impact'))
        _str(r['field'], w + '.field'), _str(r['uses_excluded'], w + '.uses_excluded', USES)
        _str(r['impact'], w + '.impact', IMPACT)
    idn = _obj(card['identities'], 'card.identities', ('status', 'method', 'checked_on'))
    _str(idn['status'], 'card.identities.status', IDENTITY), _str(idn['method'], 'card.identities.method')
    _str(idn['checked_on'], 'card.identities.checked_on')
    ref = _obj(card['reference'], 'card.reference', ('name', 'parity'), ('published', 'reproduced', 'tolerance'))
    _str(ref['name'], 'card.reference.name'), _str(ref['parity'], 'card.reference.parity', PARITY)
    for k in ('published', 'reproduced'):
        if k in ref:
            _num(ref[k], f'card.reference.{k}')
    if 'tolerance' in ref:
        _num(ref['tolerance'], 'card.reference.tolerance', 0)
    sp = _obj(card['splits'], 'card.splits', ('unit', 'dev', 'heldout', 'fresh', 'selection_uses'))
    _str(sp['unit'], 'card.splits.unit')
    for k in ('dev', 'heldout', 'fresh'):
        _list(sp[k], f'card.splits.{k}', _uid)
    _list(sp['selection_uses'], 'card.splits.selection_uses', lambda x, w: _str(x, w, ('dev', 'heldout', 'fresh')), 1)
    se = _obj(card['search'], 'card.search', ('menu', 'budget', 'strategies', 'require_full_coverage'), ('families',))
    _list(se['menu'], 'card.search.menu', _str, 1)
    _int(se['budget'], 'card.search.budget', 1)
    if not isinstance(se['require_full_coverage'], bool):
        raise CardError('card.search.require_full_coverage: expected true or false')
    if 'families' in se:
        fam = se['families']
        if not isinstance(fam, dict) or not fam:
            raise CardError('card.search.families: expected a non-empty object')
        for k, v in fam.items():
            _str(k, 'card.search.families key'), _list(v, f'card.search.families.{k}', _str, 1)
    for i, s in enumerate(_list(se['strategies'], 'card.search.strategies', lambda x, w: x, 1)):
        w = f'card.search.strategies[{i}]'
        _obj(s, w, ('name',), ('order', 'keys', 'selector'))
        _str(s['name'], w + '.name', g_search.STRATEGIES + (FIXED,))
        if 'order' in s:
            _list(s['order'], w + '.order', _str, 1)
        if 'keys' in s:
            _list(s['keys'], w + '.keys', _str, 1)
        if 'selector' in s:
            _str(s['selector'], w + '.selector', SELECTOR)
    _list(card['baselines'], 'card.baselines', _str)
    for i, c in enumerate(_list(card['controls'], 'card.controls', lambda x, w: x)):
        w = f'card.controls[{i}]'
        _obj(c, w, ('name', 'blocks', 'units', 'rule'), ('per_unit_false_alarm', 'false_alarm', 'power',
                                                         'max_false_alarm'))
        _str(c['name'], w + '.name'), _int(c['units'], w + '.units', 1), _str(c['rule'], w + '.rule', RULES)
        if not isinstance(c['blocks'], bool):
            raise CardError(w + '.blocks: expected true or false')
        for k in ('per_unit_false_alarm', 'false_alarm', 'power', 'max_false_alarm'):
            if k in c and c[k] is not None:
                _num(c[k], f'{w}.{k}', 0, 1)
    return card


# ================================================================ menu reachability (P-6)
def _proposals(name, menu, families, budget, key, score):
    o = g_search.search_strategy(name, menu=menu, families=families, budget=budget, score=score,
                                 start=(g_search.START, None), key=key)
    return [t['method'] for t in o['trials']]


def _enumerate_adaptive(menu, families, budget, limit=MAX_ENUMERATED_RUNS):
    """Every proposal sequence ``coverage_adaptive`` can produce. Its choices depend only on the order of the scores
    seen so far and on which fits failed, so each new score is inserted at every rank among the earlier finite
    scores, or fails. Returns (sequences, exact)."""
    seqs, stack, runs = set(), [[]], 0
    while stack:
        script, used, branches, seen = stack.pop(), [], [], []

        def score(_m, script=script, used=used, branches=branches, seen=seen):
            i = len(used)
            branches.append(len(seen) + 2)            # insert at rank 0..len(seen), or fail
            c = script[i] if i < len(script) else 0
            used.append(c)
            if c == len(seen) + 1:
                return None
            lo = seen[c - 1] if c > 0 else 0.0
            hi = seen[c] if c < len(seen) else lo + 2.0
            v = (lo + hi) / 2
            seen.insert(c, v)
            return v

        seqs.add(tuple(_proposals('coverage_adaptive', menu, families, budget, 'enumeration', score)))
        runs += 1
        if runs >= limit:
            return seqs, False
        for i in range(len(script), len(branches)):
            for c in range(1, branches[i]):
                stack.append(used[:i] + [c])
    return seqs, True


def reachability(strategy: dict, menu, budget, families=None) -> dict:
    """Menu entries a strategy can propose (``possible``) and must propose (``guaranteed``) at its order and budget.

    ``grid``, ``random``, ``coverage_adaptive`` and ``selector`` run the real Roadmap G ``search_strategy``; ``grid``
    and the fallback selector follow the declared menu order. ``random`` is exact only for the declared ``keys``.
    A live selector can propose any untried entry, so nothing is guaranteed. ``exact`` is False for bounds."""
    menu, name = list(menu), strategy['name']
    if budget > len(menu):
        raise CardError(f'search.budget {budget} exceeds the menu of {len(menu)}')
    if name == FIXED:
        order = strategy.get('order')
        if order is None or sorted(order) != sorted(menu) or len(set(order)) != len(order):
            raise CardError('fixed_order needs an "order" that is a permutation of the menu')
        reached = order[:budget]
        return dict(guaranteed=sorted(reached), possible=sorted(reached), exact=True, basis='declared order')
    if families is None:
        raise CardError(f'strategy {name!r} needs search.families (Roadmap G portfolio)')
    try:
        g_search.check_portfolio(menu, families, budget)
    except g_search.PortfolioError as exc:
        raise CardError(f'search portfolio: {exc}') from None
    rank = {m: i for i, m in enumerate(menu)}
    const = lambda m: float(rank[m])                                     # noqa: E731  grid/random ignore scores
    if name == 'grid' or (name == 'selector' and strategy.get('selector', 'fallback') == 'fallback'):
        reached = _proposals(name, menu, families, budget, 'grid', const)
        return dict(guaranteed=sorted(reached), possible=sorted(reached), exact=True,
                    basis='menu order' if name == 'grid' else 'deterministic fallback, menu order')
    if name == 'selector':
        full = budget == len(menu)
        return dict(guaranteed=sorted(menu) if full else [], possible=sorted(menu), exact=full,
                    basis='live proposer at full budget: every entry' if full else
                    'live proposer: any untried entry is possible, none is guaranteed')
    if name == 'random':
        keys = strategy.get('keys')
        if not keys:
            return dict(guaranteed=sorted(menu) if budget == len(menu) else [], possible=sorted(menu), exact=False,
                        basis='seeded order without declared keys: an upper bound')
        sets = [set(_proposals('random', menu, families, budget, k, const)) for k in keys]
        return dict(guaranteed=sorted(set.intersection(*sets)), possible=sorted(set.union(*sets)), exact=True,
                    basis=f'seeded order over {len(keys)} declared keys')
    small = math.prod(range(2, budget + 2)) <= MAX_ENUMERATED_RUNS      # upper bound on the runs needed
    seqs, exact = _enumerate_adaptive(menu, families, budget) if small else (set(), False)
    if not exact:
        g, p = adaptive_bounds(families, budget)
        return dict(guaranteed=g, possible=p, exact=False,
                    basis=f'enumeration capped after {len(seqs)} sequences: closed-form bounds (adaptive_bounds)')
    sets = [set(s) for s in seqs]
    return dict(guaranteed=sorted(set.intersection(*sets)), possible=sorted(set.union(*sets)), exact=True,
                basis=f'all {len(seqs)} proposal sequences over every score order and fit failure')


def adaptive_bounds(families, budget):
    """Closed-form (guaranteed, possible) for ``coverage_adaptive``: after the representatives, the k = budget - F
    adaptive slots go to families as menu-order prefixes. A family ranked first gets min(k, its remaining members);
    ranked last it still gets max(0, k - the other families' remaining members). Used when enumeration is capped,
    and cross-checked against the enumeration in the tests."""
    k = budget - len(families)
    rest = {f: len(ms) - 1 for f, ms in families.items()}
    total = sum(rest.values())
    guaranteed, possible = [], []
    for f, ms in families.items():
        guaranteed += ms[:1 + max(0, k - (total - rest[f]))]
        possible += ms[:1 + min(k, rest[f])]
    return sorted(guaranteed), sorted(possible)


def g_menu_search(budget=None, seeds=range(20), generators=None, outer_folds=None) -> dict:
    """The search section for the actual Roadmap G constants (``g_search.MENU``, ``FAMILIES``, ``STRATEGIES``) with
    the random keys ``run_search`` uses (``'{generator}/s{seed}/f{fold}'``)."""
    cfg = g_search.DEFAULT_CONFIG
    budget = cfg['budget'] if budget is None else budget
    gens, seeds = list(cfg['generators'] if generators is None else generators), list(seeds)
    folds = cfg['outer_folds'] if outer_folds is None else outer_folds
    keys = [f'{g}/s{s}/f{k}' for g in gens for s in seeds for k in range(folds)]
    strategies = [dict(name=s, keys=keys) if s == 'random' else dict(name=s) for s in g_search.STRATEGIES]
    return dict(menu=list(g_search.MENU), families={k: list(v) for k, v in g_search.FAMILIES.items()},
                budget=int(budget), strategies=strategies, require_full_coverage=False)


# ================================================================ data-definition helper (P-2)
def scan_identities(X, y, names, tol=1e-9) -> list:
    """Exact affine identities ``y = a + b*x_i`` and ``y = a + b*x_i + c*x_j`` on the rows given (dev rows only).

    Returns the identities whose largest absolute residual is at most ``tol`` times the spread of ``y``. It finds only
    these low-order linear relations among the listed inputs; a non-linear or hidden-field leak is not detected."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or X.shape[0] != y.shape[0] or X.shape[1] != len(names) or not np.all(np.isfinite(X)) \
            or not np.all(np.isfinite(y)) or X.shape[0] < 4:
        raise ValueError('scan_identities needs finite X (rows x inputs), y and one name per column, >= 4 rows')
    scale = max(float(np.ptp(y)), 1e-300)
    found = []
    for r in (1, 2):
        for cols in itertools.combinations(range(X.shape[1]), r):
            A = np.column_stack([np.ones(len(y)), X[:, cols]])
            if A.shape[0] <= A.shape[1] or np.linalg.matrix_rank(A) < A.shape[1]:
                continue
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = float(np.max(np.abs(A @ coef - y)))
            if resid <= tol * scale:
                found.append(dict(inputs=[names[c] for c in cols], coef=[float(c) for c in coef], max_resid=resid))
    return found


# ================================================================ the gate
def _fail(out, check, msg):
    out['failures'].append(dict(check=check, message=msg))


def _report(out, check, msg):
    out['must_report'].append(dict(check=check, message=msg))


def check_card(card: dict) -> dict:
    """Run P-1 ... P-7 on a validated card. Returns ``status`` ('pass' or 'fail'), ``failures``, ``must_report``
    (true statements the study report must carry), ``reachability`` and the fixed ``limitations``."""
    validate_card(card)
    out = dict(study=card['study'], status=None, failures=[], must_report=[], reachability={},
               limitations=['checks the declarations on the card, not the data; a pass is not a proof of soundness',
                            'scan_identities covers low-order affine identities only',
                            'the all_units false-alarm rate assumes independent units',
                            'no file or URL named by a study is opened or trusted'])
    # P-1 data definitions
    fields = card['fields']
    names = [f['name'] for f in fields]
    if len(set(names)) != len(names):
        _fail(out, 'P-1', 'field names are not unique')
    roles = [f['role'] for f in fields]
    if roles.count('target') != 1 or roles.count('input') < 1:
        _fail(out, 'P-1', 'declare exactly one target and at least one input')
    for f in fields:
        if f['unit'].strip().lower() in ('unknown', '?', 'n/a', 'na', 'none'):
            _fail(out, 'P-1', f"{f['name']}: unit {f['unit']!r} is not a unit")
        if f['unit_source'] in ('unknown', 'llm_parsed'):
            _fail(out, 'P-1', f"{f['name']}: unit source {f['unit_source']!r} is unverified; check it against a "
                              'documented or measured source first')
        if f['provenance'] == 'unknown':
            _fail(out, 'P-1', f"{f['name']}: unknown provenance")
        if f['provenance'] == 'generator' and card['data_class'] != 'synthetic':
            _fail(out, 'P-1', f"{f['name']}: provenance 'generator' needs data_class 'synthetic'")
    # P-2 identities
    idn = card['identities']
    if idn['checked_on'] != 'dev':
        _fail(out, 'P-2', 'the identity scan must run on dev rows only')
    if idn['status'] == 'present':
        _fail(out, 'P-2', 'an exact identity links inputs and target: redefine or exclude the task before any run')
    elif idn['status'] == 'not_checked':
        _fail(out, 'P-2', 'no identity scan between inputs and target was run')
    # P-3 indirect routes
    routes = {r['field']: r for r in card['routes']}
    for r in card['routes']:
        if r['field'] not in names:
            _fail(out, 'P-3', f"route names an undeclared field {r['field']!r}")
    for f in fields:
        if f['provenance'] == 'derived' and f['name'] not in routes:
            _fail(out, 'P-3', f"{f['name']}: derived field without a route entry")
    for r in card['routes']:
        if r['uses_excluded'] == 'unknown' or r['impact'] == 'unknown' or (r['uses_excluded'] == 'yes' and
                                                                             r['impact'] == 'material'):
            _fail(out, 'P-3', f"{r['field']}: route from excluded data is {r['uses_excluded']}/{r['impact']}")
        elif r['uses_excluded'] == 'yes':
            _report(out, 'P-3', f"{r['field']} is computed partly from excluded data ({r['impact']})")
    for f in fields:
        if f['name'] in card['excluded'] and f['role'] in ('input', 'target'):
            _fail(out, 'P-3', f"{f['name']} is listed as excluded but used as {f['role']}")
    if card['routes'] and not card['excluded']:
        _report(out, 'P-3', 'routes are declared but no excluded data are listed')
    # P-4 reference parity
    ref = card['reference']
    if ref['parity'] == 'not_checked':
        _fail(out, 'P-4', f"reference {ref['name']}: parity was not checked")
    elif ref['parity'] == 'reproduces_published':
        if not all(k in ref for k in ('published', 'reproduced', 'tolerance')):
            _fail(out, 'P-4', 'reproduces_published needs published, reproduced and tolerance')
        elif abs(ref['published'] - ref['reproduced']) > ref['tolerance']:
            _fail(out, 'P-4', f"reference {ref['name']} misses the published value by more than the tolerance")
    elif ref['parity'] == 'not_applicable_synthetic' and card['data_class'] != 'synthetic':
        _fail(out, 'P-4', 'not_applicable_synthetic is only for synthetic data')
    elif ref['parity'] in ('internal_parity_only', 'not_reproduced'):
        _report(out, 'P-4', f"reference {ref['name']}: {ref['parity']}; gains are against an unvalidated reference")
    # P-5 split isolation
    sp = card['splits']
    if not sp['dev']:
        _fail(out, 'P-5', 'no dev units')
    keyed = {k: [str(u) for u in sp[k]] for k in ('dev', 'heldout', 'fresh')}   # 3 and '3' count as the same unit
    for k, v in keyed.items():
        if len(set(v)) != len(v):
            _fail(out, 'P-5', f'{k} lists a unit twice')
    for a, b in itertools.combinations(keyed, 2):
        both = set(keyed[a]) & set(keyed[b])
        if both:
            _fail(out, 'P-5', f'{a} and {b} share units {sorted(both)[:5]}')
    if sorted(set(sp['selection_uses'])) != ['dev']:
        _fail(out, 'P-5', 'selection must use dev units only')
    # P-6 reachability
    se = card['search']
    menu = se['menu']
    if len(set(menu)) != len(menu):
        _fail(out, 'P-6', 'the menu lists an entry twice')
    else:
        for i, s in enumerate(se['strategies']):
            label = s['name'] + (f"/{s['selector']}" if 'selector' in s else '')
            if label in out['reachability']:
                label = f'{label}#{i}'
            try:
                r = reachability(s, menu, se['budget'], se.get('families'))
            except CardError as exc:
                _fail(out, 'P-6', f'{label}: {exc}')
                continue
            r['never'] = sorted(set(menu) - set(r['possible']))
            r['not_guaranteed'] = sorted(set(menu) - set(r['guaranteed']))
            out['reachability'][label] = r
            if not r['exact']:
                _report(out, 'P-6', f"{label}: {r['basis']}")
            if se['require_full_coverage'] and r['not_guaranteed']:
                _fail(out, 'P-6', f"{label} is not guaranteed to propose {r['not_guaranteed']} at budget "
                                  f"{se['budget']}; declare another budget or order before scoring")
            elif r['never']:
                _report(out, 'P-6', f"{label} can never propose {r['never']} at budget {se['budget']}")
    # P-7 baselines and controls
    if not card['baselines']:
        _fail(out, 'P-7', 'no simple baseline is declared (B-5)')
    if not card['controls']:
        _fail(out, 'P-7', 'no control is declared')
    cnames = [c['name'] for c in card['controls']]
    if len(set(cnames)) != len(cnames):
        _fail(out, 'P-7', 'control names are not unique')
    for c in card['controls']:
        if not c['blocks']:
            _report(out, 'P-7', f"control {c['name']} is reported only and does not block")
            continue
        cap = c.get('max_false_alarm', 0.10)
        cap = 0.10 if cap is None else cap
        if c['rule'] == 'all_units':
            p = c.get('per_unit_false_alarm')
            if p is None:
                _fail(out, 'P-7', f"{c['name']}: an all-units rule needs per_unit_false_alarm")
                continue
            fa = -math.expm1(c['units'] * math.log1p(-p)) if p < 1 else 1.0   # independent units assumed
            if c.get('false_alarm') is not None:                               # never lower than a declared rate
                fa = max(fa, c['false_alarm'])
        else:
            fa = c.get('false_alarm')
            if fa is None:
                _fail(out, 'P-7', f"{c['name']}: a run-level rule needs its false_alarm rate")
                continue
        c_out = out['reachability'].setdefault('_controls', {})
        c_out[c['name']] = dict(run_false_alarm=round(fa, 6), cap=cap)
        if fa > cap:
            _fail(out, 'P-7', f"{c['name']}: run-level false-alarm rate {fa:.3f} over {c['units']} units exceeds "
                              f'{cap:.3f}; re-size the rule before the freeze')
        if c.get('power') is None:
            _fail(out, 'P-7', f"{c['name']}: blocking control without a stated power")
    out['status'] = 'fail' if out['failures'] else 'pass'
    return out


# ================================================================ examples (synthetic, illustrative only)
def example_card(kind: str) -> dict:
    """``positive``: a synthetic card on the actual Roadmap G menu that passes. ``negative``: a synthetic card that
    repeats the defects the lessons record (identity, unverified units, unknown route, unchecked reference,
    overlapping splits, an all-units control on 20 units, full coverage required of a short grid)."""
    if kind == 'positive':
        return dict(
            schema=SCHEMA, study='example_synthetic_contrast', data_class='synthetic',
            fields=[dict(name='atomic_number', role='input', unit='1', unit_source='generator', provenance='generator'),
                    dict(name='thickness', role='input', unit='nm', unit_source='generator', provenance='generator'),
                    dict(name='defocus', role='input', unit='nm', unit_source='generator', provenance='generator'),
                    dict(name='specimen_group', role='group', unit='id', unit_source='generator',
                         provenance='generator'),
                    dict(name='log_contrast', role='target', unit='ln(counts)', unit_source='generator',
                         provenance='generator')],
            excluded=[], routes=[],
            identities=dict(status='absent', method='scan_identities, affine pairs, tol 1e-9', checked_on='dev'),
            reference=dict(name='generating law', parity='not_applicable_synthetic'),
            splits=dict(unit='seed', dev=list(range(20)), heldout=[], fresh=[], selection_uses=['dev']),
            search=g_menu_search(seeds=range(20)),
            baselines=['linear_raw', 'mean_baseline'],
            controls=[dict(name='shuffled_labels', blocks=True, units=20, rule='run_level', false_alarm=0.028,
                           power=0.37, max_false_alarm=0.05)])
    if kind == 'negative':
        menu = ['a_gain', 'b_persistence', 'c_trees', 'd_knn', 'e_ridge', 'f_poly', 'g_gp', 'h_extra_trees']
        return dict(
            schema=SCHEMA, study='example_negative', data_class='synthetic',
            fields=[dict(name='c1_before', role='input', unit='nm', unit_source='llm_parsed',
                         provenance='operator_log'),
                    dict(name='strength', role='input', unit='unknown', unit_source='unknown', provenance='unknown'),
                    dict(name='half_life', role='input', unit='s', unit_source='derived', provenance='derived'),
                    dict(name='c1_after', role='target', unit='nm', unit_source='llm_parsed',
                         provenance='operator_log')],
            excluded=['late_frames'], routes=[dict(field='half_life', uses_excluded='unknown', impact='unknown')],
            identities=dict(status='present', method='c1_after = c1_before + strength', checked_on='dev'),
            reference=dict(name='team recipe', parity='not_checked'),
            splits=dict(unit='session', dev=['s1', 's2', 's3'], heldout=['s3', 's4'], fresh=[],
                        selection_uses=['dev', 'heldout']),
            search=dict(menu=menu, budget=3, require_full_coverage=True,
                        strategies=[dict(name='fixed_order', order=menu), dict(name='random')],
                        families={'all': menu}),
            baselines=[],
            controls=[dict(name='shuffled_labels', blocks=True, units=20, rule='all_units', per_unit_false_alarm=0.05,
                           power=None)])
    raise ValueError("kind must be 'positive' or 'negative'")


# ================================================================ standalone search core (used only without g_search)
def _lite_search() -> types.SimpleNamespace:
    """The parts of ``g_search`` that P-6 and ``g_menu_search`` need, for a standalone public export.

    Constants, ``check_portfolio`` and ``search_strategy`` are copies of the Roadmap G originals (``g_search``,
    frozen sha256 pinned there). ``selector`` runs only its deterministic fallback (first untried entry in menu order);
    a live proposer needs the full module. Never used while ``g_search`` can be imported."""
    families = {'tree': ['extra_trees', 'gradient_boosting'], 'kernel': ['knn15', 'knn5', 'kernel_ridge_rbf'],
                'physics': ['screened_powerlaw', 'rutherford_z2', 'powerlaw_no_defocus'],
                'persistence': ['linear_raw']}
    strategies = ('coverage_adaptive', 'grid', 'random', 'selector')
    random_seed = 20261212

    class PortfolioError(ValueError):
        """A menu that cannot run coverage-first within budget, refused before any evaluation."""

    def check_portfolio(menu, families, budget) -> dict:
        menu = list(menu)
        members = [m for ms in families.values() for m in ms]
        if any(not ms for ms in families.values()):
            raise PortfolioError('refused: an empty family')
        if len(members) != len(set(members)) or set(members) != set(menu) or len(menu) != len(set(menu)):
            raise PortfolioError('refused: every menu method must belong to exactly one family')
        F = len(families)
        if F > budget:
            raise PortfolioError(f'refused: {F} families exceed the budget of {budget} proposals; merge families or '
                                 'raise the budget by a new freeze, never drop one')
        if budget > len(menu):
            raise PortfolioError('refused: the budget exceeds the menu')
        return dict(families=F, budget=int(budget), adaptive_slots=int(budget - F),
                    representatives=[ms[0] for ms in families.values()])

    def _random_order(menu, key):
        seed = int(hashlib.sha256(f'{key}|{random_seed}'.encode()).hexdigest()[:16], 16)
        return random.Random(seed).sample(list(menu), len(menu))

    def _adaptive(families, trials):
        best = {}
        for t in trials:
            if t['status'] == 'ok':
                f = next(fam for fam, ms in families.items() if t['method'] in ms)
                best[f] = min(best.get(f, math.inf), t['score'])
        tried = {t['method'] for t in trials}
        order = list(families)
        ranked = sorted(order, key=lambda f: (best.get(f, math.inf), order.index(f)))
        for f in ranked:
            untried = [m for m in families[f] if m not in tried]
            if untried:
                return untried[0], dict(leading_family=f, top_family=ranked[0],
                                        family_best={k: v for k, v in best.items()})
        raise PortfolioError('no untried method left')

    def search_strategy(name, *, menu, families, budget, score, start, key, proposer=None, counter=None) -> dict:
        counter = counter if counter is not None else {}
        counter.setdefault('calls', 0)
        if name not in strategies:
            raise ValueError(f'unknown strategy {name!r}')
        if proposer is not None and name == 'selector':
            raise ValueError('a live proposer needs the full g_search module; this standalone copy runs the fallback')
        port = check_portfolio(menu, families, budget)
        menu = list(menu)
        inc, inc_score = start
        trials, prev_family = [], None
        order = menu if name == 'grid' else _random_order(menu, key) if name == 'random' else None
        for k in range(budget):
            decision, source, phase = None, name, 'fixed'
            tried = [t['method'] for t in trials]
            if order is not None:
                method = order[k]
            elif name == 'coverage_adaptive':
                if k < port['families']:
                    method, phase = port['representatives'][k], 'coverage'
                else:
                    method, decision = _adaptive(families, trials)
                    phase = 'adaptive'
                    decision['revision'] = prev_family is not None and decision['leading_family'] != prev_family
                    prev_family = decision['leading_family']
            else:                                   # selector: its deterministic fallback, first untried in menu order
                method, source, phase = next(m for m in menu if m not in tried), 'fallback', 'proposed'
            s = score(method)
            ok = s is not None and math.isfinite(s)
            if ok and (inc_score is None or s < inc_score):
                inc, inc_score = method, float(s)
            trials.append(dict(k=k, method=method, phase=phase, source=source, status='ok' if ok else 'failed',
                               score=float(s) if ok else None, incumbent_after=inc, decision=decision))
        return dict(strategy=name, selected=inc, selected_score=inc_score, trials=trials, slots_used=len(trials),
                    proposer_calls=0, credited_llm=False)

    return types.SimpleNamespace(
        __name__='mic_agent.g_preflight._lite_search', STRATEGIES=strategies, FAMILIES=families,
        MENU=tuple(sorted(m for ms in families.values() for m in ms)), START='mean_baseline', RANDOM_SEED=random_seed,
        DEFAULT_CONFIG=dict(groups=30, points=40, outer_folds=5, inner_folds=3, budget=6, permutations=100,
                            tree_estimators=50, alpha=0.05, generators=['zcontrast', 'channeling', 'null'],
                            selector='fallback'),
        PortfolioError=PortfolioError, check_portfolio=check_portfolio, search_strategy=search_strategy)


if g_search is None:
    g_search = _lite_search()
