"""Lightweight light/dark color palettes and shared theme state (zero Matplotlib import)."""

from typing import Final, Literal

type ThemeName = Literal["light", "dark"]

THEME_COLORS: Final[dict[str, str]] = {
    "canvas": "#FFFFFF",
    "surface": "#F8F7F4",
    "track": "#F1EFEA",
    "grid": "#EAE7E0",
    "spine": "#CBC6BC",
    "muted": "#6E6A63",
    "slate": "#3D3A35",
    "ink": "#151513",
    "primary": "#1D5FD6",
    "primary_mid": "#8BB5F8",
    "primary_soft": "#E4EEFD",
    "teal": "#0E8A72",
    "highlight": "#EBF8F4",
    "amber": "#E07A16",
    "amber_soft": "#FEF3C7",
    "danger": "#D63E23",
    "danger_soft": "#FCE4DF",
    "danger_tint": "#FEF5F3",
    "indigo": "#38A3D9",
    "rose": "#B83280",
    "neutral": "#918C84",
    "neutral_soft": "#D4CFC7",
}

DARK_THEME_COLORS: Final[dict[str, str]] = {
    "canvas": "#0D1117",
    "surface": "#151A22",
    "track": "#1C222B",
    "grid": "#222933",
    "spine": "#3A424E",
    "muted": "#939AA4",
    "slate": "#C8CFD8",
    "ink": "#F2F0EB",
    "primary": "#58A6FF",
    "primary_mid": "#3B82F6",
    "primary_soft": "#1B2E4B",
    "teal": "#2DD4BF",
    "highlight": "#122B28",
    "amber": "#F59E0B",
    "amber_soft": "#3B280D",
    "danger": "#F06246",
    "danger_soft": "#3D1D18",
    "danger_tint": "#221414",
    "indigo": "#38BDF8",
    "rose": "#F472B6",
    "neutral": "#76808D",
    "neutral_soft": "#3A424E",
}

# CVD-verified qualitative palette (vermilion danger reserved strictly for anomalies/P1).
SERIES_PALETTE: Final[tuple[str, ...]] = (
    THEME_COLORS["primary"],
    THEME_COLORS["teal"],
    THEME_COLORS["amber"],
    THEME_COLORS["indigo"],
    THEME_COLORS["slate"],
    "#7C3AED",
    THEME_COLORS["rose"],
    "#78716C",
)

DARK_SERIES_PALETTE: Final[tuple[str, ...]] = (
    DARK_THEME_COLORS["primary"],
    DARK_THEME_COLORS["teal"],
    DARK_THEME_COLORS["amber"],
    DARK_THEME_COLORS["indigo"],
    "#D6D3CD",
    "#A78BFA",
    DARK_THEME_COLORS["rose"],
    "#94A3B8",
)

_ACTIVE_THEME: ThemeName = "light"


def validate_theme(theme: ThemeName) -> ThemeName:
    """Validate that ``theme`` is either ``'light'`` or ``'dark'``."""
    if theme not in ("light", "dark"):
        msg = f"theme must be 'light' or 'dark', got {theme!r}"
        raise ValueError(msg)
    return theme


def get_active_theme() -> ThemeName:
    """Return the currently active global theme name."""
    return _ACTIVE_THEME


def set_active_theme(theme: ThemeName) -> ThemeName:
    """Set the active global theme and return the previous theme name."""
    global _ACTIVE_THEME
    validated = validate_theme(theme)
    previous = _ACTIVE_THEME
    _ACTIVE_THEME = validated
    return previous


def theme_colors(theme: ThemeName | None = None) -> dict[str, str]:
    """Return the color token dictionary for ``theme`` (or the active theme)."""
    resolved = _ACTIVE_THEME if theme is None else validate_theme(theme)
    return DARK_THEME_COLORS if resolved == "dark" else THEME_COLORS


def theme_palette(theme: ThemeName | None = None) -> tuple[str, ...]:
    """Return the qualitative series palette for ``theme`` (or the active theme)."""
    resolved = _ACTIVE_THEME if theme is None else validate_theme(theme)
    return DARK_SERIES_PALETTE if resolved == "dark" else SERIES_PALETTE
