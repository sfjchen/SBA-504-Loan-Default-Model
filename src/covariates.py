"""Stub for macro/geo lookups. Without raw_data, load_covariate_lookups raises."""
import numpy as np
import pandas as pd


def build_county_from_project(project_county, project_state):
    """Build 'County Name, ST' from ProjectCounty and ProjectState."""
    if pd.isna(project_county) or pd.isna(project_state):
        return np.nan
    c = str(project_county).strip().title()
    s = str(project_state).strip()[:2].upper()
    if " County" in c or " Parish" in c or " Borough" in c or " City" in c:
        return f"{c}, {s}"
    return f"{c} County, {s}"


def load_covariate_lookups():
    """Raises FileNotFoundError - no raw_data in replication package."""
    raise FileNotFoundError("raw_data/ not included; using approval-time placeholders")
