from pydantic import BaseModel, Field


class SIPInput(BaseModel):
    """Inputs for deterministic monthly SIP future value calculation."""

    monthly_amount_inr: float = Field(gt=0, description="Monthly SIP installment in INR")
    annual_return_pct: float = Field(ge=0, le=50, description="Expected annual return %")
    years: int = Field(ge=1, le=50, description="Investment duration in years")


class SIPResult(BaseModel):
    """Deterministic monthly SIP projection."""

    monthly_amount_inr: float
    annual_return_pct: float
    years: int
    total_invested_inr: float
    estimated_value_inr: float
    estimated_wealth_gain_inr: float


class LumpsumCAGRInput(BaseModel):
    """Inputs for deterministic lumpsum compound growth calculation."""

    principal_inr: float = Field(gt=0, description="Initial lumpsum investment in INR")
    annual_return_pct: float = Field(ge=0, le=50, description="Annualized CAGR %")
    years: int = Field(ge=1, le=50, description="Holding period in years")


class LumpsumCAGRResult(BaseModel):
    """Deterministic lumpsum compound growth projection."""

    principal_inr: float
    annual_return_pct: float
    years: int
    estimated_value_inr: float
    estimated_gain_inr: float


class TERImpactInput(BaseModel):
    """Inputs for comparing Direct vs. Regular Plan expense ratio drag."""

    investment_inr: float = Field(gt=0, description="Initial lumpsum investment in INR")
    direct_ter_pct: float = Field(ge=0, le=5, description="Direct Plan TER %")
    regular_ter_pct: float = Field(ge=0, le=5, description="Regular Plan TER %")
    gross_return_pct: float = Field(ge=0, le=50, description="Gross annual return % before TER")
    years: int = Field(ge=1, le=50, description="Holding period in years")


class TERImpactResult(BaseModel):
    """Deterministic comparison of Direct vs. Regular Plan corpus after TER."""

    direct_net_return_pct: float
    regular_net_return_pct: float
    direct_corpus_inr: float
    regular_corpus_inr: float
    fee_drag_loss_inr: float
