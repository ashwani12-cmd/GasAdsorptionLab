"""Catalysis tools: zeolite frameworks and oxide slabs, Ni exchange/grafted
sites, olefin placement, physics checks and MACE-MP-0 pre-screening.  The AI
agent in :mod:`gal.agent` calls these as tools."""

from .adsorbates import place_olefin_eta2
from .checks import CheckReport, check_structure
from .exchange import SiteCandidate, al_pairs, generate_ni_sites, lowenstein_ok, substitute_al, unique_t_sites
from .frameworks import Framework, fetch_mof, fetch_zeolite, load_framework
from .oxides import OXIDES, OxideSiteCandidate, OxideSlab, build_oxide_slab, generate_oxide_ni_sites, oxide_bulk

__all__ = [
    "OXIDES",
    "CheckReport",
    "Framework",
    "OxideSiteCandidate",
    "OxideSlab",
    "SiteCandidate",
    "al_pairs",
    "build_oxide_slab",
    "check_structure",
    "fetch_mof",
    "fetch_zeolite",
    "generate_ni_sites",
    "generate_oxide_ni_sites",
    "load_framework",
    "lowenstein_ok",
    "oxide_bulk",
    "place_olefin_eta2",
    "substitute_al",
    "unique_t_sites",
]
