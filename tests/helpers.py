"""Shared test helpers and constants.

Imported directly by test modules. Kept separate from conftest.py to avoid
pytest's conftest shadowing issue when a root-level conftest.py exists.
"""

from __future__ import annotations

import os


def load_fixture(filename: str) -> str:
    fixtures_dir = os.path.join(os.path.dirname(__file__), "fixtures")
    with open(os.path.join(fixtures_dir, filename), "r", encoding="utf-8") as f:
        return f.read()


VALID_JSON_RESPONSE = """{
  "startup_name": "Ryvlo",
  "executive_summary": "Ryvlo is a revenue intelligence layer for mid-market B2B sales teams that auto-enriches CRM data and surfaces deal-health signals in real time. The team has a strong background, and the SaaS business model is highly scalable with strong early traction signals.",
  "overall_score": 85,
  "overall_verdict": "Pass",
  "fundability_signal": "Strong",
  "dimensions": {
    "deck_clarity": {
      "score": 90,
      "label": "Clear and Professional",
      "strengths": ["Excellent structure with logical slide progression from problem to ask.", "Pricing benchmarked against Clari with concrete CAC and LTV figures."],
      "weaknesses": ["Minor styling inconsistencies between slides."],
      "insights": ["Ensure brand consistency across all presentation slides."]
    },
    "narrative_storytelling": {
      "score": 80,
      "label": "Compelling Narrative",
      "strengths": ["Clear problem-solution alignment grounded in Salesforce deal data.", "Strong founder-market fit narrative with 7 years at Salesforce."],
      "weaknesses": ["Could outline the competitive landscape more explicitly."],
      "insights": ["Add a competition slide with a positioning matrix."],
      "missing_sections": ["Competitive Matrix"]
    },
    "problem_solution_fit": {
      "score": 85,
      "label": "Highly Validated",
      "strengths": ["Direct addressing of CRM data incompleteness with quantified revenue loss figure.", "Solution requires zero workflow change from reps — low adoption friction."],
      "weaknesses": ["Needs more quantitative validation of customer pain points beyond Forrester citation."],
      "insights": ["Include pilot customer quotes or NPS breakdown by segment."],
      "problem_identified": "Mid-market B2B sales teams suffer from 60-70% incomplete CRM data and 42% forecast accuracy, costing 19% of potential annual revenue.",
      "solution_identified": "An OAuth-connected revenue intelligence layer that auto-enriches CRM data and scores deal health using 14 behavioral signals.",
      "fit_assessment": "The solution directly eliminates the manual data-entry burden and late-stage slippage through behavioral signal detection — causal link is tight.",
      "investor_risks": [
        "No stated defensibility mechanism beyond integrations.",
        "Outbound-only GTM is fragile and hard to scale without inbound or ecosystem pull."
      ]
    }
  },
  "top_3_investor_questions": [
    "What is your customer acquisition cost (CAC) payback period across target segments?",
    "How does your deal-health scoring model remain accurate as rep behavior patterns shift?",
    "What is your plan for defending against Salesforce natively building this into Sales Cloud?"
  ]
}"""
