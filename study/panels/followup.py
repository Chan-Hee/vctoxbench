"""Common data access and graphics for supplementary analyses."""
from style import *

MODELS = ['PR', 'LDM', 'DIC', 'CPA', 'ExPO', 'LPM', 'DCE', 'CG']
LABELS = ['PRnet', 'LDM', 'DeepICER', 'chemCPA', 'ExPO', 'LPM', 'DeepCE', 'CellGemma']
TEXT = dict(zip(MODELS, LABELS))
TEXT.update(M='Measured', M2='Measured', Repeat='Repeat', Mean8='Model mean',
            QS='QSAR', V8='Selected')
ACCENT = '#14695F'
ORANGE = '#CE743B'
VIOLET = '#865B9F'
COOL = '#438CB1'
DIM = '#697788'
B = HERE / 'biology/results'
R = HERE / 'ranking/results'
T = HERE / 'transfer/results'


def table(folder, name):
    source = folder / (name + '.tsv')
    if not source.exists():
        source = source.with_suffix('.tsv.gz')
    return pd.read_table(source, float_precision='round_trip')


def channel(name):
    if name in ['M', 'M2']:
        return M, 's'
    if name == 'ExPO':
        return ACCENT, 'o'
    if name == 'Repeat':
        return ORANGE, '^'
    if name == 'QS':
        return Q, 'D'
    return V, 'o'


def interval(a, row, metric, y, col, marker, mult=1, vertical=False, size=3.8, openmark=False):
    x = [mult * row[metric + suffix] for suffix in ('', '_lo', '_hi')]
    if not np.isfinite(x).all():
        raise ValueError((metric, x))
    ci(a, y, *x, col, marker, size, vert=vertical, openmark=openmark, cap=1.5)


def rows(a, order, labels=None):
    """Comparable categorical axis across adjacent panels."""
    a.set_ylim(len(order)-.48, -.52)
    a.set_yticks(range(len(order)))
    if labels is None:
        labels = [TEXT[x] for x in order]
    a.set_yticklabels(labels)
    a.tick_params(axis='y', length=0, pad=3.8)
    a.spines['left'].set_visible(False)
    vzero(a, 0, '#93999F')
