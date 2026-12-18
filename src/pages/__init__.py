"""Halaman-halaman Dashboard Shuttlecock QC."""

from src.pages.benchmark import render_page_benchmark
from src.pages.detail import render_page_detail
from src.pages.error_analysis import render_page_error_business
from src.pages.live_testing import render_page_live_testing
from src.pages.overview import render_page_overview
from src.pages.review_audit import render_page_review_audit

__all__ = [
    "render_page_overview",
    "render_page_benchmark",
    "render_page_detail",
    "render_page_live_testing",
    "render_page_review_audit",
    "render_page_error_business",
]
