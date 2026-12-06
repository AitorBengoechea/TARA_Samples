"""Portable material component naming convention."""
import re

MATERIAL_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
