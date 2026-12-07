"""Schema-6 reconstruction records common to producer and consumer.

Only stored card names and tokenized section formatting belong here. Each
route owns its template construction, copy policy, engine inputs, VDOS
formatting, temperature rules and acceptance checks.
"""

LEAPR_CARD_FIELDS = (
    "module_call_line", "file_units_line", "title", "run_control_params",
    "material_info", "principal_scatterer", "secondary_scatterer", "grid_params",
    "alpha_grid", "beta_grid", "stop_card_found",
)


def ncmat_section_lines(section):
    """Yield the section heading and stored tokenized records in original order."""
    yield "@" + section["tag"]
    for record in section["records"]:
        yield "  " + " ".join(record)
