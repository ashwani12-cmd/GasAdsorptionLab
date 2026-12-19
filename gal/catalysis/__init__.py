"""Catalysis tools: zeolite/MOF frameworks, Ni exchange sites, olefin placement,
physics checks and MACE-MP-0 pre-screening.  The AI agent in :mod:`gal.agent`
calls these as tools."""

from .adsorbates import place_olefin_eta2
from .checks import CheckReport, check_structure
from .exchange import SiteCandidate, al_pairs, generate_ni_sites, lowenstein_ok, substitute_al, unique_t_sites
from .frameworks import Framework, fetch_mof, fetch_zeolite, load_framework

__all__ = [
    "CheckReport",
    "Framework",
    "SiteCandidate",
    "al_pairs",
    "check_structure",
    "fetch_mof",
    "fetch_zeolite",
    "generate_ni_sites",
    "load_framework",
    "lowenstein_ok",
    "place_olefin_eta2",
    "substitute_al",
    "unique_t_sites",
]
