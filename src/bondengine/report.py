"""Static self-contained HTML report generator (zero external frameworks)."""

from __future__ import annotations

import html
from typing import Any


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def render_html_report(report_data: dict[str, Any]) -> str:
    """Render a self-contained static HTML report from canonical valuation output."""
    meta = report_data["metadata"]
    summary = report_data["portfolio_summary"]
    bonds = report_data["bonds"]
    curve = report_data.get("curve")
    elasticity = report_data.get("elasticity")
    sha256_hash = report_data["sha256"]

    bond_rows = []
    for b in bonds:
        bond_rows.append(
            "<tr>"
            f"<td>{_esc(b['bond_id'])}</td>"
            f"<td>{_esc(b['bond_type'])}</td>"
            f"<td>{_esc(b['day_count'])}</td>"
            f"<td class='num'>{_esc(b['ytm_pct'])}%</td>"
            f"<td class='num'>{_esc(b['clean_price'])}</td>"
            f"<td class='num'>{_esc(b['accrued_interest'])}</td>"
            f"<td class='num'>{_esc(b['dirty_price'])}</td>"
            f"<td class='num'>{_esc(b['macaulay_duration'])}</td>"
            f"<td class='num'>{_esc(b['modified_duration'])}</td>"
            f"<td class='num'>{_esc(b['convexity'])}</td>"
            f"<td class='num'>{_esc(b['dv01'])}</td>"
            f"<td class='num'>{_esc(b['z_spread_bps'] if b['z_spread_bps'] is not None else 'N/A')}</td>"
            "</tr>"
        )

    curve_section = ""
    if curve is not None:
        curve_rows = "".join(
            f"<tr><td class='num'>{_esc(pt['tenor_years'])}</td>"
            f"<td class='num'>{_esc(pt['zero_rate_pct'])}%</td></tr>"
            for pt in curve["points"]
        )
        curve_section = f"""
        <section class="card">
          <h2>Zero-Rate Yield Curve</h2>
          <p class="note">
            Curve Date: <strong>{_esc(curve['curve_date'])}</strong> |
            Compounding: <strong>{_esc(curve['compounding'])}</strong> |
            Interpolation: linear on zero rates; Extrapolation: flat outside [{_esc(curve['min_tenor'])}, {_esc(curve['max_tenor'])}]y.
          </p>
          <table>
            <thead><tr><th class="num">Tenor (Years)</th><th class="num">Zero Rate</th></tr></thead>
            <tbody>{curve_rows}</tbody>
          </table>
        </section>
        """

    elasticity_section = ""
    if elasticity is not None:
        clearing = (
            _esc(elasticity["market_clearing_price"])
            if elasticity["market_clearing_price"] is not None
            else "Not reported (unsupported or supply omitted)"
        )
        rev_max = (
            _esc(elasticity["revenue_maximizing_price"])
            if elasticity["revenue_maximizing_price"] is not None
            else "None (no finite interior optimum under constant elasticity)"
        )
        elasticity_section = f"""
        <section class="card">
          <h2>Economic Price Elasticity of Demand</h2>
          <p class="note">
            Modelling Assumption: constant-elasticity demand <code>Q = k * P^(-e)</code>,
            estimated by log-log OLS regression with seeded percentile bootstrap CI
            (<code>seed={_esc(elasticity['seed'])}</code>, <code>n_boot={_esc(elasticity['n_bootstrap'])}</code>).
          </p>
          <div class="kpi-grid">
            <div class="kpi"><span>Observations</span><strong>{_esc(elasticity['n_obs'])}</strong></div>
            <div class="kpi"><span>Elasticity (e)</span><strong>{_esc(elasticity['elasticity'])}</strong></div>
            <div class="kpi"><span>Std Error</span><strong>{_esc(elasticity['standard_error'])}</strong></div>
            <div class="kpi"><span>R-squared</span><strong>{_esc(elasticity['r_squared'])}</strong></div>
            <div class="kpi"><span>{_esc(elasticity['confidence_pct'])}% Bootstrap CI</span>
              <strong>[{_esc(elasticity['ci_low'])}, {_esc(elasticity['ci_high'])}]</strong></div>
            <div class="kpi"><span>Scale (k)</span><strong>{_esc(elasticity['scale_k'])}</strong></div>
          </div>
          <p><strong>Market-Clearing Price:</strong> {clearing}</p>
          <p><strong>Revenue-Maximizing Price:</strong> {rev_max}</p>
          <p class="note">{_esc(elasticity['guidance_note'])}</p>
        </section>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>High-Precision Bond Pricing Engine Report</title>
  <style>
    :root {{ --bg:#f6f8fb; --card:#ffffff; --ink:#17212b; --muted:#52606d; --border:#d9e2ec; --accent:#0b69ff; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: var(--bg); color: var(--ink); line-height: 1.45; }}
    h1, h2 {{ margin-top: 0; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 18px 20px; margin-bottom: 18px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 12px 0; }}
    .kpi {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; }}
    .kpi span {{ display: block; font-size: 12px; color: var(--muted); }}
    .kpi strong {{ font-size: 16px; }}
    .hash {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; background: #eef4ff; border: 1px solid #bfd7ff; padding: 6px 10px; border-radius: 6px; word-break: break-all; }}
    .note {{ color: var(--muted); font-size: 13px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
    th, td {{ border-bottom: 1px solid var(--border); padding: 7px 8px; text-align: left; }}
    th {{ background: #f0f4f8; font-weight: 600; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    code {{ background: #f0f4f8; padding: 1px 5px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>High-Precision Bond Pricing Engine — Valuation Report</h1>
    <p class="note">
      Valuation Date: <strong>{_esc(meta['valuation_date'])}</strong> |
      Workers: <strong>{_esc(meta['workers'])}</strong> |
      Rounding Policy: <code>Decimal(prec=28, ROUND_HALF_EVEN)</code> reference; <code>float64</code> batch path
    </p>
    <div class="hash"><strong>Canonical SHA-256:</strong> {_esc(sha256_hash)}</div>
    <div class="kpi-grid">
      <div class="kpi"><span>Bonds Priced</span><strong>{_esc(summary['bond_count'])}</strong></div>
      <div class="kpi"><span>Total Dirty Value</span><strong>{_esc(summary['total_dirty_price'])}</strong></div>
      <div class="kpi"><span>Total Clean Value</span><strong>{_esc(summary['total_clean_price'])}</strong></div>
      <div class="kpi"><span>Total Accrued</span><strong>{_esc(summary['total_accrued_interest'])}</strong></div>
      <div class="kpi"><span>Portfolio DV01</span><strong>{_esc(summary['total_dv01'])}</strong></div>
      <div class="kpi"><span>Avg Mod Duration</span><strong>{_esc(summary['avg_modified_duration'])}</strong></div>
    </div>
  </div>

  <section class="card">
    <h2>Bond Valuation &amp; Financial Elasticity (Yield Risk)</h2>
    <p class="note">
      <strong>Two meanings of price elasticity:</strong>
      (1) <em>Financial price elasticity</em> measures bond price sensitivity to yield changes via Macaulay duration, modified duration, convexity, and DV01 shown below;
      (2) <em>Economic price elasticity of demand</em> measures investor demand sensitivity to price from order data in the section below.
    </p>
    <table>
      <thead>
        <tr>
          <th>Bond ID</th><th>Type</th><th>Day Count</th>
          <th class="num">YTM</th><th class="num">Clean</th><th class="num">Accrued</th>
          <th class="num">Dirty</th><th class="num">Mac Dur</th><th class="num">Mod Dur</th>
          <th class="num">Convexity</th><th class="num">DV01</th><th class="num">Z-Spread (bps)</th>
        </tr>
      </thead>
      <tbody>{''.join(bond_rows)}</tbody>
    </table>
  </section>

  {curve_section}
  {elasticity_section}
</body>
</html>
"""
