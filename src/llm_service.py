"""LLM prompt builder and retention strategy generator using SHAP explanations."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def build_retention_prompt(explanation: Dict[str, Any]) -> str:
    """Construct a structured business prompt from customer profile and SHAP drivers."""
    prob_pct = round(explanation["churn_probability"] * 100, 1)
    risk_level = explanation["risk_level"]
    profile = explanation.get("cleaned_row", {})
    risk_drivers = explanation.get("top_risk_drivers", [])[:5]
    protective_drivers = explanation.get("top_protective_drivers", [])[:4]

    risk_lines = "\n".join(
        f"- {d['feature']} = {d['value']} (SHAP impact: +{d['shap_value']:.4f} probability)"
        for d in risk_drivers
    ) or "- None detected"

    protective_lines = "\n".join(
        f"- {d['feature']} = {d['value']} (SHAP impact: {d['shap_value']:.4f} probability)"
        for d in protective_drivers
    ) or "- None detected"

    return f"""You are a Senior Telecom Customer Retention Strategist.
Translate the following machine learning churn prediction and Explainable AI (SHAP) attributions into a concise, actionable business retention plan.

### Customer Risk Assessment
- Predicted Churn Probability: {prob_pct}%
- Risk Tier: {risk_level}
- Key Profile Attributes: Tenure={profile.get('tenure')} months, Contract={profile.get('Contract')}, InternetService={profile.get('InternetService')}, MonthlyCharges=${profile.get('MonthlyCharges')}, PaymentMethod={profile.get('PaymentMethod')}, TechSupport={profile.get('TechSupport')}, OnlineSecurity={profile.get('OnlineSecurity')}

### Top Drivers Increasing Churn Risk (SHAP)
{risk_lines}

### Top Protective Factors Reducing Churn Risk (SHAP)
{protective_lines}

### Required Output Format (Markdown)
1. **Executive Risk Summary**: 2 sentences explaining why this customer is at {risk_level} risk.
2. **Root-Cause Insights (Plain Language)**: Translate the top SHAP drivers into clear business reasons without jargon.
3. **Prioritized Retention Actions**: 3 concrete, tailored offers/interventions tied directly to the risk drivers (e.g., contract migration incentive, security/tech support bundle, billing/autopay discount).
4. **Customer Outreach Script**: A short, empathetic 2-3 sentence message a retention specialist can send today."""


def _generate_rule_based_narrative(explanation: Dict[str, Any]) -> str:
    """Deterministic XAI-to-business-insight fallback when no LLM API key is configured."""
    prob_pct = round(explanation["churn_probability"] * 100, 1)
    risk_level = explanation["risk_level"]
    profile = explanation.get("cleaned_row", {})
    risk_drivers: List[Dict[str, Any]] = explanation.get("top_risk_drivers", [])[:4]
    protective_drivers: List[Dict[str, Any]] = explanation.get("top_protective_drivers", [])[:3]

    top_reasons = []
    actions = []
    for d in risk_drivers:
        feat = d["feature"]
        val = d["value"]
        impact = d["shap_value"]
        if feat == "Contract" and val == "Month-to-month":
            top_reasons.append(
                f"Month-to-month billing flexibility removes switching friction (+{impact:.3f} risk)."
            )
            actions.append(
                "**Contract Upgrade Offer**: Propose a 12-month plan with a 15% loyalty discount or 1 free month to lock in tenure."
            )
        elif feat == "tenure":
            top_reasons.append(
                f"Short customer tenure ({val} months) indicates early-lifecycle churn vulnerability (+{impact:.3f} risk)."
            )
            actions.append(
                "**Early-Lifecycle Onboarding Check-in**: Schedule a proactive concierge call to optimize service setup and bill clarity."
            )
        elif feat == "InternetService" and val == "Fiber optic":
            top_reasons.append(
                f"Fiber optic subscribers face higher competitive pressure and price sensitivity (+{impact:.3f} risk)."
            )
            actions.append(
                "**Speed/Value Guarantee**: Bundle complimentary Wi-Fi optimization or a 3-month promotional credit on Fiber service."
            )
        elif feat in ("MonthlyCharges", "TotalCharges"):
            top_reasons.append(
                f"Current spend profile ({feat}={val}) is elevating perceived cost pressure (+{impact:.3f} risk)."
            )
            actions.append(
                "**Bill Right-Sizing**: Review active add-ons and offer a tailored bundle discount to reduce monthly spend by $10-$15."
            )
        elif feat in ("OnlineSecurity", "TechSupport") and val == "No":
            top_reasons.append(
                f"Lack of {feat} reduces ecosystem stickiness and support protection (+{impact:.3f} risk)."
            )
            actions.append(
                f"**Value-Add Protection Trial**: Grant 3 months of complimentary {feat} to increase account stickiness."
            )
        elif feat == "PaymentMethod" and "Electronic check" in str(val):
            top_reasons.append(
                f"Electronic check payment correlates with higher involuntary/voluntary churn (+{impact:.3f} risk)."
            )
            actions.append(
                "**AutoPay Incentive**: Offer a $5/month recurring credit for switching to automatic bank or card payments."
            )
        else:
            top_reasons.append(f"`{feat}` ({val}) pushes churn probability up by +{impact:.3f}.")

    if not actions:
        actions = [
            "**Proactive Loyalty Review**: Reach out with a personalized account health check and loyalty credit.",
            "**Plan Optimization**: Benchmark current usage against newer tiered bundles.",
            "**Support Fast-Track**: Assign priority customer care for the next 90 days.",
        ]

    protective_summary = (
        ", ".join(f"{d['feature']}={d['value']} ({d['shap_value']:.3f})" for d in protective_drivers)
        if protective_drivers
        else "No strong protective factors identified"
    )

    reasons_md = "\n".join(f"- {r}" for r in top_reasons) if top_reasons else "- Balanced feature profile."
    actions_md = "\n".join(f"- {a}" for a in actions[:3])

    tenure = profile.get("tenure", "N/A")
    contract = profile.get("Contract", "N/A")

    return f"""### 1. Executive Risk Summary
This customer carries a **{prob_pct}% predicted churn probability ({risk_level} Risk)** over their current {tenure}-month tenure on a {contract} plan. Primary protective offsets come from: {protective_summary}.

### 2. Root-Cause Insights (from SHAP Attributions)
{reasons_md}

### 3. Prioritized Retention Actions
{actions_md}

### 4. Customer Outreach Script
> "Hi! As a valued member of our network, we'd love to thank you with a complimentary account check-up and an exclusive loyalty credit tailored to your current plan. Can we set up a quick 5-minute call or apply a preferred-rate upgrade for you this week?"
"""


OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DEFAULT_MODEL = "openai/gpt-4o-mini"


class LLMRetentionService:
    """Translates SHAP feature attributions into business retention strategies via OpenRouter."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = (
            base_url
            or os.getenv("OPENROUTER_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or OPENROUTER_DEFAULT_BASE_URL
        )
        self.model = (
            model
            or os.getenv("OPENROUTER_MODEL")
            or os.getenv("OPENAI_MODEL")
            or OPENROUTER_DEFAULT_MODEL
        )
        self.site_url = os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501")
        self.app_name = os.getenv("OPENROUTER_APP_NAME", "Customer Churn XAI Studio")

    def is_llm_configured(self) -> bool:
        """Check whether an OpenRouter API key is available."""
        return bool(self.api_key and self.api_key.strip())

    def generate_strategy(self, explanation: Dict[str, Any]) -> Dict[str, Any]:
        """Generate retention strategy narrative using OpenRouter or deterministic fallback."""
        prompt = build_retention_prompt(explanation)

        if not self.is_llm_configured():
            return {
                "narrative": _generate_rule_based_narrative(explanation),
                "source": "rule_based_fallback",
                "model_used": None,
                "prompt": prompt,
                "note": "Set OPENROUTER_API_KEY in .env to enable live OpenRouter LLM generation.",
            }

        try:
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                default_headers={
                    "HTTP-Referer": self.site_url,
                    "X-Title": self.app_name,
                },
            )

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert telecom customer retention strategist who converts XAI SHAP metrics into clear business actions.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=550,
            )
            content = response.choices[0].message.content or ""
            return {
                "narrative": content.strip(),
                "source": "llm",
                "model_used": self.model,
                "prompt": prompt,
                "note": None,
            }
        except Exception as exc:
            return {
                "narrative": _generate_rule_based_narrative(explanation),
                "source": "rule_based_fallback",
                "model_used": self.model,
                "prompt": prompt,
                "note": f"LLM call failed ({type(exc).__name__}: {exc}); served deterministic XAI fallback.",
            }
