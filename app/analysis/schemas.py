"""Strict Pydantic schemas for Gemini Structured Output and grounding verification."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.database.models import ArticleRecord


class AssetImpact(BaseModel):
    """Directional assessment for a single major asset (BTC or ETH)."""

    direction: Literal["Bullish", "Bearish", "Neutral/Mixed"] = Field(
        description="Expected directional pressure. Use Neutral/Mixed whenever evidence is insufficient or two-sided."
    )
    transmission_mechanism: str = Field(
        min_length=10,
        description=(
            "Explicit transmission channel: liquidity, institutional/ETF flows, cost of capital, "
            "risk appetite, supply/demand, or network/staking activity."
        ),
    )
    confidence: Literal["High", "Medium", "Low"] = Field(
        description="Confidence in the directional assessment based strictly on input evidence."
    )
    evidence_basis: Literal["Fact", "Inference", "Mixed"] = Field(
        description="Whether this impact is directly evidenced by facts or inferred."
    )


class TieredArticleAnalysis(BaseModel):
    """Structured intelligence card for a Tier 1 or Tier 2 news item."""

    article_id: int = Field(description="Exact integer article_id from the input batch.")
    source_url: str = Field(default="", description="Exact original URL from the input batch.")
    tier: Literal[1, 2] = Field(description="1 for major macro/structural impact, 2 for moderate impact.")
    info_nature: Literal["type_1_short_term_noise", "type_2_structural_trend"] = Field(
        description=(
            "type_1_short_term_noise (Loại 1: làn sóng ngắn hạn/tin nhiễu/tâm lý) or "
            "type_2_structural_trend (Loại 2: tác động cấu trúc/xu hướng chính)."
        )
    )
    title_summary_vi: str = Field(
        min_length=8,
        description="Concise Vietnamese summary of what happened, strictly grounded in the source.",
    )
    key_facts: list[str] = Field(
        min_length=1,
        description="Verifiable factual points directly stated in the input article.",
    )
    tier_rationale: str = Field(
        min_length=10,
        description="Why this item belongs to Tier 1 or Tier 2.",
    )
    btc_impact: AssetImpact = Field(description="Dedicated impact assessment for Bitcoin (BTC).")
    eth_impact: AssetImpact = Field(description="Dedicated impact assessment for Ethereum (ETH).")
    crowd_inference_chain: str | None = Field(
        default=None,
        description=(
            "Required for type_1_short_term_noise: explicit chain formatted as "
            "'Tin A → thị trường suy diễn B → phản ứng C → rủi ro giá'."
        ),
    )
    structural_channel_and_horizon: str | None = Field(
        default=None,
        description=(
            "Required for type_2_structural_trend: structural channel (cost of capital, liquidity, "
            "ETF flows, regulation, stablecoin supply, protocol infrastructure) and expected horizon."
        ),
    )
    fact_vs_inference_note: str = Field(
        min_length=5,
        description="Clear separation between stated facts vs analyst inference.",
    )
    uncertainty_and_unverified: str = Field(
        min_length=3,
        description="Missing context, conflicting data, or unverified claims to watch.",
    )
    verification_status: Literal["Verified", "Partially Verified", "Unverified/Rumor"] = Field(
        description="Verification status grounded in the provided source text."
    )


class Tier3SummaryItem(BaseModel):
    """Short summary entry for low-impact / noise Tier 3 articles."""

    article_id: int = Field(description="Exact integer article_id from the input batch.")
    source_url: str = Field(default="", description="Exact original URL from the input batch.")
    brief_summary: str = Field(min_length=5, description="Brief 1-sentence summary in Vietnamese.")
    reason_low_impact: str = Field(min_length=5, description="Why this is classified as Tier 3 noise/low impact.")


class ScenarioCase(BaseModel):
    """Structured market scenario with explicit confirmation and invalidation triggers."""

    title: str = Field(min_length=4)
    description: str = Field(min_length=15)
    confirmation_signals: list[str] = Field(min_length=1)
    invalidation_conditions: list[str] = Field(min_length=1)
    supporting_article_ids: list[int] = Field(default_factory=list)


class ScenarioSet(BaseModel):
    """Three balanced scenarios grounded in collected news."""

    bullish_case: ScenarioCase
    base_case: ScenarioCase
    bearish_case: ScenarioCase


class MarketIntelligenceReport(BaseModel):
    """Top-level structured report returned by Gemini API and validated before saving."""

    executive_summary: str = Field(
        min_length=20,
        description="Concise executive briefing in Vietnamese answering what newly happened and what matters most.",
    )
    btc_overall_state: str = Field(min_length=10, description="Overall BTC narrative & directional balance from the batch.")
    eth_overall_state: str = Field(min_length=10, description="Overall ETH narrative & directional balance from the batch.")
    macro_factors: list[str] = Field(
        default_factory=list,
        description="Key macro factors mentioned in the input batch (or note if absent).",
    )
    institutional_etf_stablecoin_flows: str = Field(
        min_length=10,
        description="Summary of institutional, ETF, or stablecoin flows ONLY if present in input; otherwise explicitly state data is absent.",
    )
    onchain_derivatives_network: str = Field(
        min_length=10,
        description="Summary of on-chain, derivatives, and network activity ONLY if present in input; otherwise explicitly state data is absent.",
    )
    upcoming_catalysts: list[str] = Field(
        default_factory=list,
        description="Upcoming catalysts explicitly mentioned in the input batch.",
    )
    tier1_items: list[TieredArticleAnalysis] = Field(default_factory=list)
    tier2_items: list[TieredArticleAnalysis] = Field(default_factory=list)
    tier3_items: list[Tier3SummaryItem] = Field(default_factory=list)
    scenarios: ScenarioSet
    uncertainties_and_data_gaps: list[str] = Field(
        min_length=1,
        description="Explicit list of missing data, contradictions, or unverified rumors in this batch.",
    )
    disclaimer: str = Field(
        default=(
            "Báo cáo này là công cụ tổng hợp và phân tích thông tin tự động phục vụ nghiên cứu, "
            "KHÔNG phải khuyến nghị đầu tư hay tư vấn mua/bán tài sản tài chính."
        )
    )


class SchemaGroundingError(ValueError):
    """Raised when Gemini output cites unknown article IDs or violates grounding rules."""


def validate_report_grounding(
    report: MarketIntelligenceReport,
    input_articles: dict[int, ArticleRecord],
) -> MarketIntelligenceReport:
    """Verify every cited article_id exists in the input batch and sync canonical source URLs."""
    valid_ids = set(input_articles.keys())
    unknown_ids: set[int] = set()

    for item in report.tier1_items + report.tier2_items:
        if item.article_id not in valid_ids:
            unknown_ids.add(item.article_id)
        else:
            art = input_articles[item.article_id]
            item.source_url = art.original_url or art.normalized_url or ""

    for item in report.tier3_items:
        if item.article_id not in valid_ids:
            unknown_ids.add(item.article_id)
        else:
            art = input_articles[item.article_id]
            item.source_url = art.original_url or art.normalized_url or ""

    for case in (
        report.scenarios.bullish_case,
        report.scenarios.base_case,
        report.scenarios.bearish_case,
    ):
        for aid in case.supporting_article_ids:
            if aid not in valid_ids:
                unknown_ids.add(aid)

    if unknown_ids:
        raise SchemaGroundingError(
            f"Report cited unknown article_id(s) not present in input batch: {sorted(unknown_ids)}"
        )

    if not report.disclaimer.strip():
        report.disclaimer = (
            "Báo cáo này là công cụ tổng hợp và phân tích thông tin phục vụ nghiên cứu, "
            "KHÔNG phải khuyến nghị đầu tư cá nhân."
        )

    return report
