"""
Health categories for PM2.5 (24-hour average, in ug/m3).

The four levels used in this project are a simplified grouping of the
US EPA PM2.5 breakpoints (2012 version):

  Good       : 0.0   - 12.0    (EPA "Good")
  Moderate   : 12.1  - 55.4    (EPA "Moderate" + "Unhealthy for Sensitive Groups")
  Unhealthy  : 55.5  - 150.4   (EPA "Unhealthy")
  Hazardous  : 150.5 and above (EPA "Very Unhealthy" + "Hazardous")
"""
import numpy as np

CATEGORY_ORDER = ["Good", "Moderate", "Unhealthy", "Hazardous"]
UPPER_LIMITS = [12.0, 55.4, 150.4]          # upper edge of Good, Moderate, Unhealthy

COLORS = {
    "Good": "#2e9e4f",
    "Moderate": "#e6b800",
    "Unhealthy": "#e0542b",
    "Hazardous": "#7a1d3a",
}

ADVICE = {
    "Good": "Air quality is satisfactory. Normal outdoor activities are fine.",
    "Moderate": ("Acceptable for most people, but children, elderly people and anyone with asthma "
                 "or heart or lung conditions should limit long or heavy outdoor activity."),
    "Unhealthy": ("Everyone may start to feel health effects. Avoid long outdoor activity, wear an "
                  "N95/KN95 mask outdoors, keep windows closed, and keep sensitive people indoors."),
    "Hazardous": ("Serious health risk for everyone. Stay indoors with windows closed, use an air "
                  "purifier if you have one, avoid all outdoor exercise, and wear an N95/KN95 mask "
                  "if you must go out."),
}


def pm25_to_category(values):
    """Convert PM2.5 value(s) to category name(s). Works for one number or many."""
    v = np.asarray(values, dtype=float)
    idx = np.digitize(v, UPPER_LIMITS, right=True)
    out = np.array(CATEGORY_ORDER)[idx]
    return str(out) if out.ndim == 0 else out


def category_index(categories):
    """Category names -> 0..3 (used to check 'off by one level')."""
    return np.array([CATEGORY_ORDER.index(c) for c in categories])
