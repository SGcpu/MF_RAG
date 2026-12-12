from __future__ import annotations

import json
from langchain_core.tools import tool

from app.schemas.finance import (
    LumpsumCAGRInput,
    LumpsumCAGRResult,
    SIPInput,
    SIPResult,
    TERImpactInput,
    TERImpactResult,
)


def compute_sip_future_value(params: SIPInput) -> SIPResult:
    """Deterministic monthly SIP future value (annuity-due compounding)."""
    months = params.years * 12
    monthly_rate = (params.annual_return_pct / 100.0) / 12.0
    total_invested = params.monthly_amount_inr * months

    if monthly_rate == 0.0:
        fv = total_invested
    else:
        fv = (
            params.monthly_amount_inr
            * (((1.0 + monthly_rate) ** months - 1.0) / monthly_rate)
            * (1.0 + monthly_rate)
        )

    return SIPResult(
        monthly_amount_inr=round(params.monthly_amount_inr, 2),
        annual_return_pct=round(params.annual_return_pct, 4),
        years=params.years,
        total_invested_inr=round(total_invested, 2),
        estimated_value_inr=round(fv, 2),
        estimated_wealth_gain_inr=round(fv - total_invested, 2),
    )


def compute_lumpsum_cagr(params: LumpsumCAGRInput) -> LumpsumCAGRResult:
    """Deterministic lumpsum compound growth using annual CAGR."""
    fv = params.principal_inr * ((1.0 + params.annual_return_pct / 100.0) ** params.years)
    return LumpsumCAGRResult(
        principal_inr=round(params.principal_inr, 2),
        annual_return_pct=round(params.annual_return_pct, 4),
        years=params.years,
        estimated_value_inr=round(fv, 2),
        estimated_gain_inr=round(fv - params.principal_inr, 2),
    )


def compute_ter_fee_impact(params: TERImpactInput) -> TERImpactResult:
    """Deterministic comparison of Direct vs. Regular Plan corpus after TER drag."""
    direct_net = params.gross_return_pct - params.direct_ter_pct
    regular_net = params.gross_return_pct - params.regular_ter_pct

    direct_corpus = params.investment_inr * ((1.0 + direct_net / 100.0) ** params.years)
    regular_corpus = params.investment_inr * ((1.0 + regular_net / 100.0) ** params.years)

    return TERImpactResult(
        direct_net_return_pct=round(direct_net, 4),
        regular_net_return_pct=round(regular_net, 4),
        direct_corpus_inr=round(direct_corpus, 2),
        regular_corpus_inr=round(regular_corpus, 2),
        fee_drag_loss_inr=round(direct_corpus - regular_corpus, 2),
    )


@tool(args_schema=SIPInput)
def calculate_sip_future_value(
    monthly_amount_inr: float,
    annual_return_pct: float,
    years: int,
) -> str:
    """Calculate deterministic monthly SIP future value, total invested, and wealth gain in INR."""
    result = compute_sip_future_value(
        SIPInput(
            monthly_amount_inr=monthly_amount_inr,
            annual_return_pct=annual_return_pct,
            years=years,
        )
    )
    return json.dumps(result.model_dump(), ensure_ascii=False)


@tool(args_schema=LumpsumCAGRInput)
def calculate_lumpsum_cagr(
    principal_inr: float,
    annual_return_pct: float,
    years: int,
) -> str:
    """Calculate deterministic lumpsum compound growth using annual CAGR in INR."""
    result = compute_lumpsum_cagr(
        LumpsumCAGRInput(
            principal_inr=principal_inr,
            annual_return_pct=annual_return_pct,
            years=years,
        )
    )
    return json.dumps(result.model_dump(), ensure_ascii=False)


@tool(args_schema=TERImpactInput)
def calculate_ter_fee_impact(
    investment_inr: float,
    direct_ter_pct: float,
    regular_ter_pct: float,
    gross_return_pct: float,
    years: int,
) -> str:
    """Compare Direct vs. Regular Plan final corpus and rupee fee drag from TER over time."""
    result = compute_ter_fee_impact(
        TERImpactInput(
            investment_inr=investment_inr,
            direct_ter_pct=direct_ter_pct,
            regular_ter_pct=regular_ter_pct,
            gross_return_pct=gross_return_pct,
            years=years,
        )
    )
    return json.dumps(result.model_dump(), ensure_ascii=False)
