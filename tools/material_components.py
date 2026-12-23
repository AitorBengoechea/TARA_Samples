"""Read-only presentation identity for single-species perturbations of solids."""
import math


def describe(meta, parameters):
    """Resolve compound presentation from stored NCMAT reconstruction records.

    Parameters
    ----------
    meta : dict
        Dataset metadata, including the selected atom and immutable material ID.
    parameters : dict
        Stored NCMAT parameters; no original source or scientific engine needed.

    Returns
    -------
    dict or None
        Selected and fixed species, recorded atomic fractions, display ID and
        title for a polyatomic solid; None for monoatomic or legacy records.

    Raises
    ------
    ValueError
        If a declared compound has inconsistent species or selected dynamics.
    """
    fractions = parameters.get('fractions', {})
    if not isinstance(fractions, dict):
        raise ValueError('Invalid stored atomic fractions.')
    if len(fractions) < 2:
        return None
    atom = meta['atom_label']
    if (parameters.get('atom_label') != atom or atom not in fractions
            or parameters.get('liquid') is not False):
        raise ValueError('Inconsistent compound component identity.')
    if (any(not isinstance(k, str) or not k or type(v) not in (int, float)
            or not math.isfinite(v) or v <= 0 for k, v in fractions.items())
            or not math.isclose(sum(fractions.values()), 1., abs_tol=1e-6)):
        raise ValueError('Invalid stored compound atomic fractions.')
    _check_dynamics(parameters['sections'], fractions, atom)
    identifier = meta['material']
    suffix = '_' + atom.lower()
    base = identifier[:-len(suffix)] if identifier.lower().endswith(suffix) else identifier
    display = base + '_' + atom if base != identifier else identifier
    return dict(atom=atom, fixed=sorted(set(fractions) - {atom}), fractions=fractions,
                display=display, title=base.replace('_', ' ').capitalize() + ' — ' + atom)


def _check_dynamics(sections, fractions, atom):
    """Require one marked target and one stored dynamics block per species.

    Parameters
    ----------
    sections : list of dict
        Stored tokenized NCMAT sections, with sampled_vdos markers.
    fractions : dict
        Recorded atomic fractions by species.
    atom : str
        Selected dynamical species.
    """
    marked = [section for section in sections if section['sampled_vdos']]
    elements = [r[1] for section in sections if section['tag'] == 'DYNINFO'
                for r in section['records'] if len(r) == 2 and r[0] == 'element']
    if (len(marked) != 1 or marked[0]['tag'] != 'DYNINFO'
            or [r for r in marked[0]['records'] if r[0] == 'element'] != [['element', atom]]
            or sorted(elements) != sorted(fractions)):
        raise ValueError('Inconsistent stored compound dynamics.')


def check_xs(component, summary):
    """Reject attribution of ambiguous stored XS to a selected component.

    Parameters
    ----------
    component : dict or None
        Compound identity returned by describe.
    summary : dict or None
        Validated stored XS coverage summary.
    """
    if summary is None:
        return
    records = summary['provenance']
    if component is None:
        if any('selected_component' in record for record in records):
            raise ValueError('Selected-component XS lack stored compound identity.')
    elif any(record.get('selected_component') != component['atom']
             or record.get('xs_basis') != 'selected_principal_atom' for record in records):
        raise ValueError('Stored XS do not identify the selected principal atom.')
