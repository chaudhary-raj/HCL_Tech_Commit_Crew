"""Query understanding and routing module (dynamic company resolution, no hardcoded catalog)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


_PREDICTION_PATTERNS = re.compile(
    r"\b(predict|forecast|will\s+be|will\s+have|projection\s+for\s+20(?:2[7-9]|3\d|4\d)|"
    r"future\s+revenue|share\s+price|stock\s+price|market\s+cap(?:italization)?\s+in\s+20\d{2}|"
    r"should\s+i\s+(?:buy|sell|invest)|investment\s+recommendation)\b",
    re.IGNORECASE,
)

_COMPARISON_PATTERNS = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference\s+between|across\s+all|all\s+three|both\s+companies)\b",
    re.IGNORECASE,
)

_NUMERICAL_PATTERNS = re.compile(
    r"\b(how\s+many|how\s+much|what\s+(?:was|is)\s+the\s+(?:total\s+)?(?:revenue|profit|margin|attrition|"
    r"headcount|employees?|dividend|net\s+income|ebit|ebitda|cash\s+flow|deal\s+wins?|tcv|eps|roe|roce)|"
    r"percentage|rate|count|figure|amount|number\s+of)\b",
    re.IGNORECASE,
)

_SECTION_HINTS: Dict[str, str] = {
    "risk": "Risk",
    "attrition": "Human Capital",
    "headcount": "Human Capital",
    "employee": "Human Capital",
    "governance": "Corporate Governance",
    "sustainability": "Sustainability",
    "brsr": "Business Responsibility",
    "auditor": "Auditor",
    "md&a": "Management Discussion",
    "management discussion": "Management Discussion",
    "board": "Board",
    "financial statement": "Financial Statements",
}

_FY_QUERY_RE = re.compile(r"\bFY\s*['’]?(20\d{2}|\d{2})\b|\b(20\d{2})\s*[-–/]\s*(\d{2,4})\b", re.IGNORECASE)

# Common corporate name aliases matched only when the canonical company exists in the ingested store
_COMMON_ALIAS_HINTS: Dict[str, List[str]] = {
    "tcs": ["tata consultancy services", "tata consultancy", "tcs"],
    "infosys": ["infosys limited", "infosys ltd", "infosys", "infy"],
    "hcltech": ["hcl technologies", "hcl tech", "hcltech", "hcl"],
    "wipro": ["wipro limited", "wipro ltd", "wipro"],
    "tech mahindra": ["tech mahindra", "techm"],
}


@dataclass
class QueryAnalysis:
    """Structured routing decision produced by QueryAnalyzer."""

    original_question: str
    companies: List[str] = field(default_factory=list)
    financial_year: Optional[str] = None
    section_hint: Optional[str] = None
    query_type: str = "qualitative"  # qualitative | numerical_fact | comparison | unsupported_prediction | out_of_scope
    is_comparison: bool = False
    is_numerical: bool = False
    is_unsupported: bool = False
    unsupported_reason: Optional[str] = None
    needs_clarification: bool = False
    clarification_message: Optional[str] = None


class QueryAnalyzer:
    """Identifies target companies, financial year, query type, and unsupported requests."""

    def __init__(self, available_companies: List[str], available_years: Optional[List[str]] = None) -> None:
        self.available_companies = list(available_companies)
        self.available_years = list(available_years or [])

    def _match_companies(self, question: str) -> List[str]:
        q_lower = question.lower()
        matched: List[str] = []

        # If user explicitly asks about "all companies" / "all three"
        if re.search(r"\b(all\s+three|all\s+companies|each\s+company|the\s+three\s+companies)\b", q_lower):
            return list(self.available_companies)

        for comp in self.available_companies:
            c_lower = comp.lower()
            aliases = {c_lower}
            for key, hint_list in _COMMON_ALIAS_HINTS.items():
                if key in c_lower or any(h == c_lower for h in hint_list):
                    aliases.update(hint_list)
            for alias in aliases:
                if re.search(rf"\b{re.escape(alias)}\b", q_lower):
                    if comp not in matched:
                        matched.append(comp)
                    break
        return matched

    @staticmethod
    def _extract_financial_year(question: str) -> Optional[str]:
        match = _FY_QUERY_RE.search(question)
        if not match:
            return None
        if match.group(1):
            yr = match.group(1)
            return f"FY20{yr}" if len(yr) == 2 else f"FY{yr}"
        if match.group(2) and match.group(3):
            start = int(match.group(2))
            end_raw = match.group(3)
            end = int(end_raw) if len(end_raw) == 4 else (start // 100) * 100 + int(end_raw)
            return f"FY{end}"
        return None

    @staticmethod
    def _extract_section_hint(question: str) -> Optional[str]:
        q_lower = question.lower()
        for keyword, section in _SECTION_HINTS.items():
            if keyword in q_lower:
                return section
        return None

    def analyze(
        self,
        question: str,
        explicit_companies: Optional[List[str]] = None,
        explicit_financial_year: Optional[str] = None,
    ) -> QueryAnalysis:
        q = question.strip()
        analysis = QueryAnalysis(original_question=q)

        # 1. Check for unsupported predictions / out-of-scope investment or future-year queries
        if _PREDICTION_PATTERNS.search(q):
            analysis.query_type = "unsupported_prediction"
            analysis.is_unsupported = True
            analysis.unsupported_reason = (
                "Future projections, share-price forecasts, and investment recommendations "
                "are outside the scope of historical annual reports."
            )
            return analysis

        # Also check for explicit future year beyond available reports (e.g., 2030)
        future_years = [int(y) for y in re.findall(r"\b(20[2-9]\d)\b", q) if int(y) >= 2028]
        if future_years and any(
            kw in q.lower() for kw in ("revenue", "profit", "market cap", "growth", "headcount", "margin")
        ):
            analysis.query_type = "unsupported_prediction"
            analysis.is_unsupported = True
            analysis.unsupported_reason = (
                f"Requested future year ({future_years[0]}) is not covered by the ingested annual reports."
            )
            return analysis

        # 2. Resolve companies (explicit API filter takes precedence over text extraction)
        if explicit_companies:
            resolved = []
            for req in explicit_companies:
                matched = next(
                    (c for c in self.available_companies if c.lower() == req.strip().lower()),
                    req.strip(),
                )
                if matched not in resolved:
                    resolved.append(matched)
            analysis.companies = resolved
        else:
            analysis.companies = self._match_companies(q)

        # 3. Resolve financial year
        analysis.financial_year = explicit_financial_year or self._extract_financial_year(q)

        # 4. Detect section hint & query type
        analysis.section_hint = self._extract_section_hint(q)
        analysis.is_comparison = bool(_COMPARISON_PATTERNS.search(q)) or len(analysis.companies) >= 2
        analysis.is_numerical = bool(_NUMERICAL_PATTERNS.search(q))

        if analysis.is_comparison:
            analysis.query_type = "comparison"
        elif analysis.is_numerical:
            analysis.query_type = "numerical_fact"
        else:
            analysis.query_type = "qualitative"

        # 5. Ambiguous company check: asking for "the company" when multiple companies are indexed
        if (
            not analysis.companies
            and len(self.available_companies) > 1
            and re.search(r"\b(the\s+company|this\s+company|its\s+(?:revenue|attrition|headcount|margin))\b", q.lower())
            and not analysis.is_comparison
        ):
            analysis.needs_clarification = True
            analysis.clarification_message = (
                "Multiple annual reports are indexed "
                f"({', '.join(self.available_companies)}). "
                "Please specify which company you are asking about."
            )

        return analysis
