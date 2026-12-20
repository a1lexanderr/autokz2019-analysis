"""Разведочный анализ рынка и оценка позиции автоцентра «Меркур Авто».

Запуск из корня проекта: python analyze_data.py (или python main.py — очистка + анализ)
Скрипт читает output/autokz2019_clean.csv, рассчитывает ключевые метрики,
сохраняет сводку в JSON и строит графики в output/figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from clean_data import CLEAN_CSV, OUTPUT_DIR

FIGURES_DIR = OUTPUT_DIR / "figures"
METRICS_JSON = OUTPUT_DIR / "analysis_metrics.json"

TARGET_COMPANY = "Mercur Auto"
WHOLESALE_THRESHOLD = 10  # количество >= 10 считаем оптовым/корпоративным заказом

CATEGORICAL_COLUMNS = [
    "fuel_type",
    "transmission",
    "drive_type",
    "segment_2013",
    "class_2013",
]


def load_clean(path: Path = CLEAN_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["sale_date"])
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")
    return df


def setup_style() -> None:
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.bbox"] = "tight"


def _share(part: float, total: float) -> float:
    return float(part / total * 100) if total else float("nan")


def _group_stats(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    grouped = df.groupby(by, observed=True).agg(
        rows=("quantity", "size"),
        units=("quantity", "sum"),
        revenue=("sale_usd", "sum"),
    )
    grouped["avg_check"] = grouped["revenue"] / grouped["units"]
    return grouped.sort_values("revenue", ascending=False)


def compute_metrics(df: pd.DataFrame) -> dict:
    market = df
    retail = df[df["quantity"] < WHOLESALE_THRESHOLD]
    mercur = df[df["company"] == TARGET_COMPANY]
    wholesale = df[df["quantity"] >= WHOLESALE_THRESHOLD]

    market_units = market["quantity"].sum()
    market_revenue = market["sale_usd"].sum()
    retail_units = retail["quantity"].sum()
    retail_revenue = retail["sale_usd"].sum()
    mercur_units = mercur["quantity"].sum()
    mercur_revenue = mercur["sale_usd"].sum()

    brand_stats = _group_stats(market, "brand")
    model_stats = _group_stats(market, ["brand", "model"])
    region_stats = _group_stats(market, "region")
    segment_stats = _group_stats(market, "segment_2013")
    class_stats = _group_stats(market, "class_2013")

    mercur_brand = _group_stats(mercur, "brand")
    mercur_region = _group_stats(mercur, "region")
    mercur_segment = _group_stats(mercur, "segment_2013")
    mercur_class = _group_stats(mercur, "class_2013")
    mercur_model = _group_stats(mercur, ["brand", "model"])

    def structure(frame: pd.DataFrame, col: str) -> dict[str, float]:
        units = frame.groupby(col, observed=True)["quantity"].sum()
        return {
            str(k): round(_share(float(v), float(units.sum())), 2)
            for k, v in units.sort_values(ascending=False).items()
        }

    monthly = (
        market.assign(month=market["sale_date"].dt.month)
        .groupby("month")
        .agg(rows=("quantity", "size"), units=("quantity", "sum"), revenue=("sale_usd", "sum"))
    )
    mercur_monthly = (
        mercur.assign(month=mercur["sale_date"].dt.month)
        .groupby("month")
        .agg(rows=("quantity", "size"), units=("quantity", "sum"), revenue=("sale_usd", "sum"))
    )

    brand_market_share_mercur = {}
    for brand in mercur["brand"].dropna().unique():
        sub = market[market["brand"] == brand]
        msub = mercur[mercur["brand"] == brand]
        brand_market_share_mercur[str(brand)] = {
            "mercur_units": float(msub["quantity"].sum()),
            "brand_units": float(sub["quantity"].sum()),
            "unit_share_pct": round(_share(msub["quantity"].sum(), sub["quantity"].sum()), 2),
            "mercur_revenue": float(msub["sale_usd"].sum()),
            "brand_revenue": float(sub["sale_usd"].sum()),
            "revenue_share_pct": round(_share(msub["sale_usd"].sum(), sub["sale_usd"].sum()), 2),
        }

    region_mercur_share = {}
    for region, row in mercur_region.iterrows():
        total = region_stats.loc[region] if region in region_stats.index else None
        if total is not None:
            region_mercur_share[str(region)] = {
                "mercur_units": float(row["units"]),
                "mercur_revenue": float(row["revenue"]),
                "mercur_unit_share_of_region_pct": round(
                    _share(row["units"], total["units"]), 2
                ),
                "mercur_revenue_share_of_region_pct": round(
                    _share(row["revenue"], total["revenue"]), 2
                ),
                "mercur_unit_share_within_company_pct": round(
                    _share(row["units"], mercur_units), 2
                ),
                "mercur_revenue_share_within_company_pct": round(
                    _share(row["revenue"], mercur_revenue), 2
                ),
            }

    def records(frame: pd.DataFrame) -> list[dict]:
        result = []
        for index, row in frame.iterrows():
            key = index if isinstance(index, tuple) else (index,)
            result.append(
                {
                    "key": list(map(str, key)),
                    "rows": int(row["rows"]),
                    "units": float(row["units"]),
                    "revenue": round(float(row["revenue"]), 2),
                    "avg_check": round(float(row["avg_check"]), 2),
                }
            )
        return result

    metrics = {
        "market": {
            "rows": int(len(market)),
            "units": float(market_units),
            "revenue_usd": round(float(market_revenue), 2),
            "avg_check_usd": round(float(market_revenue / market_units), 2),
            "median_price_usd": round(float(market["price_usd"].median()), 2),
            "mean_price_usd": round(float(market["price_usd"].mean()), 2),
            "price_p95_usd": round(float(market["price_usd"].quantile(0.95)), 2),
            "max_price_usd": round(float(market["price_usd"].max()), 2),
            "engine_median_l": round(float(market["engine_volume"].median()), 2),
            "engine_p75_l": round(float(market["engine_volume"].quantile(0.75)), 2),
            "model_year_2019_records_pct": round(
                float((market["model_year"] == 2019).mean() * 100), 2
            ),
            "missing_pct": {
                col: round(float(market[col].isna().mean() * 100), 2)
                for col in [
                    "model_year",
                    "fuel_type",
                    "engine_volume",
                    "transmission",
                    "drive_type",
                ]
            },
            "top_brands": records(brand_stats.head(10)),
            "top_models": records(model_stats.head(10)),
            "top_regions": records(region_stats.head(10)),
            "segments": records(segment_stats),
            "classes_top": records(class_stats.head(10)),
            "fuel_units": {
                str(k): float(v) for k, v in market.groupby("fuel_type", observed=True)["quantity"].sum().items()
            },
            "transmission_units": {
                str(k): float(v)
                for k, v in market.groupby("transmission", observed=True)["quantity"].sum().items()
            },
            "drive_units": {
                str(k): float(v)
                for k, v in market.groupby("drive_type", observed=True)["quantity"].sum().items()
            },
            "fuel_share_pct": structure(market, "fuel_type"),
            "transmission_share_pct": structure(market, "transmission"),
            "drive_share_pct": structure(market, "drive_type"),
            "segment_unit_share_pct": structure(market, "segment_2013"),
            "segment_revenue_share_pct": {
                str(k): round(_share(float(v), float(market_revenue)), 2)
                for k, v in market.groupby("segment_2013", observed=True)["sale_usd"].sum().items()
            },
            "monthly": {
                str(int(k)): {
                    "rows": int(v["rows"]),
                    "units": float(v["units"]),
                    "revenue": round(float(v["revenue"]), 2),
                }
                for k, v in monthly.iterrows()
            },
            "wholesale": {
                "definition": f"quantity >= {WHOLESALE_THRESHOLD}",
                "rows": int(len(wholesale)),
                "units": float(wholesale["quantity"].sum()),
                "unit_share_pct": round(_share(wholesale["quantity"].sum(), market_units), 2),
                "revenue_usd": round(float(wholesale["sale_usd"].sum()), 2),
                "revenue_share_pct": round(_share(wholesale["sale_usd"].sum(), market_revenue), 2),
                "top_companies": records(_group_stats(wholesale, "company").head(5)),
            },
            "retail_excl_wholesale": {
                "rows": int(len(retail)),
                "units": float(retail_units),
                "revenue_usd": round(float(retail_revenue), 2),
                "avg_check_usd": round(float(retail_revenue / retail_units), 2),
            },
        },
        "mercur": {
            "rows": int(len(mercur)),
            "units": float(mercur_units),
            "revenue_usd": round(float(mercur_revenue), 2),
            "avg_check_usd": round(float(mercur_revenue / mercur_units), 2),
            "median_price_usd": round(float(mercur["price_usd"].median()), 2),
            "mean_price_usd": round(float(mercur["price_usd"].mean()), 2),
            "market_unit_share_pct": round(_share(mercur_units, market_units), 2),
            "market_revenue_share_pct": round(_share(mercur_revenue, market_revenue), 2),
            "retail_unit_share_pct": round(_share(mercur_units, retail_units), 2),
            "retail_revenue_share_pct": round(_share(mercur_revenue, retail_revenue), 2),
            "avg_check_vs_market_ratio": round(
                float((mercur_revenue / mercur_units) / (market_revenue / market_units)), 2
            ),
            "avg_check_vs_retail_ratio": round(
                float((mercur_revenue / mercur_units) / (retail_revenue / retail_units)), 2
            ),
            "brands": records(mercur_brand),
            "top_models": records(mercur_model.head(10)),
            "regions": records(mercur_region),
            "segments": records(mercur_segment),
            "classes_top": records(mercur_class.head(10)),
            "brand_market_shares": brand_market_share_mercur,
            "region_market_shares": region_mercur_share,
            "fuel_share_pct": structure(mercur, "fuel_type"),
            "transmission_share_pct": structure(mercur, "transmission"),
            "drive_share_pct": structure(mercur, "drive_type"),
            "segment_unit_share_pct": structure(mercur, "segment_2013"),
            "model_year_counts": {
                str(int(k)): int(v)
                for k, v in mercur["model_year"].value_counts().sort_index().items()
            },
            "monthly": {
                str(int(k)): {
                    "rows": int(v["rows"]),
                    "units": float(v["units"]),
                    "revenue": round(float(v["revenue"]), 2),
                }
                for k, v in mercur_monthly.iterrows()
            },
        },
    }
    return metrics


# ---------------------------------------------------------------------------
# Визуализация
# ---------------------------------------------------------------------------


def plot_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    price = df["price_usd"].clip(upper=150_000)
    sns.histplot(price, bins=45, ax=axes[0], color="#4C72B0")
    axes[0].axvline(df["price_usd"].median(), color="#C44E52", ls="--", label="Медиана")
    axes[0].axvline(
        df["sale_usd"].sum() / df["quantity"].sum(), color="#55A868", ls="-", label="Средний чек"
    )
    axes[0].set_title("Распределение цены (до $150 тыс.)")
    axes[0].set_xlabel("Цена, USD")
    axes[0].set_ylabel("Число записей")
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=6))
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x / 1000:.0f}k"))
    axes[0].legend()

    engine = df["engine_volume"].dropna()
    sns.histplot(engine[engine <= 6], bins=40, ax=axes[1], color="#55A868")
    axes[1].set_title("Объём двигателя (до 6 л)")
    axes[1].set_xlabel("Объём, л")
    axes[1].set_ylabel("Число записей")

    years = df["model_year"].dropna().astype(int).value_counts().sort_index()
    axes[2].bar(years.index.astype(str), years.values, color="#8172B3")
    axes[2].set_title("Год выпуска автомобиля")
    axes[2].set_xlabel("Год выпуска")
    axes[2].set_ylabel("Число записей")
    axes[2].tick_params(axis="x", rotation=45)

    fig.suptitle("Распределение ключевых переменных очищенного датасета", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_distributions.png")
    plt.close(fig)


def plot_brands(df: pd.DataFrame) -> None:
    stats = _group_stats(df, "brand").head(12).sort_values("units")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].barh(stats.index, stats["units"], color="#4C72B0")
    axes[0].set_title("Топ-12 брендов по проданным автомобилям")
    axes[0].set_xlabel("Количество, шт.")
    axes[1].barh(stats.index, stats["revenue"] / 1e6, color="#DD8452")
    axes[1].set_title("Топ-12 брендов по выручке")
    axes[1].set_xlabel("Выручка, млн USD")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_brands.png")
    plt.close(fig)


def plot_regions(df: pd.DataFrame) -> None:
    stats = _group_stats(df, "region").head(12).sort_values("units")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(stats.index, stats["units"], color="#55A868")
    ax.set_xlabel("Количество, шт. (нижняя ось)")
    ax.set_title("Топ-12 регионов по продажам автомобилей")
    ax2 = ax.twiny()
    ax2.plot(stats["revenue"] / 1e6, stats.index, "o", color="#C44E52", markersize=5)
    ax2.set_xlabel("Выручка, млн USD (верхняя ось)")
    handles = [
        Patch(facecolor="#55A868", label="Количество, шт. (нижняя ось)"),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#C44E52",
            markeredgecolor="#C44E52",
            markersize=6,
            label="Выручка, млн USD (верхняя ось)",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_regions.png")
    plt.close(fig)


def plot_structure(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    specs = [
        (
            "fuel_type",
            "Тип топлива",
            {"F": "Бензин (F)", "D": "Дизель (D)", "E": "Электро (E)", "HYB": "Гибрид (HYB)"},
        ),
        ("transmission", "Коробка передач", {}),
        ("drive_type", "Тип привода", {}),
    ]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]
    for ax, (col, title, rename) in zip(axes, specs):
        units = df.groupby(col, observed=True)["quantity"].sum().sort_values(ascending=False)
        labels = [rename.get(str(i), str(i)) for i in units.index]
        total = float(units.sum())
        if col == "fuel_type":
            # Для топлива доли дизеля/электро/гибрида малы, поэтому подписи
            # выносим в легенду, а на кольце подписываем только крупную долю.
            wedges, _ = ax.pie(
                units.values,
                colors=colors[: len(units)],
                startangle=90,
                wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 1},
            )
            ax.text(
                0,
                0,
                f"{total:,.0f}\nшт.",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="#1f2937",
            )
            for wedge, label, value in zip(wedges, labels, units.values):
                pct = value / total * 100
                if pct >= 5:
                    angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
                    ax.text(
                        0.79 * np.cos(angle),
                        0.79 * np.sin(angle),
                        f"{label}\n{pct:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color="white",
                        fontweight="bold",
                    )
            legend_labels = []
            for label, value in zip(labels, units.values):
                pct = value / total * 100
                pct_text = f"{pct:.1f}%" if pct >= 0.1 else f"{pct:.2f}%"
                legend_labels.append(f"{label}: {pct_text} ({value:,.0f} шт.)")
            ax.legend(
                wedges,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02),
                ncol=2,
                fontsize=7.2,
                frameon=False,
                handlelength=1.0,
                columnspacing=0.8,
            )
        else:
            ax.pie(
                units.values,
                labels=[f"{l}\n{v:,.0f} шт." for l, v in zip(labels, units.values)],
                autopct="%1.1f%%",
                colors=colors[: len(units)],
                startangle=90,
                textprops={"fontsize": 9},
            )
        ax.set_title(title)
    fig.suptitle("Структура рынка по типам топлива, КПП и привода (известные значения)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_structure.png")
    plt.close(fig)


def plot_monthly(df: pd.DataFrame) -> None:
    monthly = df.assign(month=df["sale_date"].dt.month).groupby("month").agg(
        units=("quantity", "sum"), revenue=("sale_usd", "sum")
    )
    m_mercur = (
        df[df["company"] == TARGET_COMPANY]
        .assign(month=lambda x: x["sale_date"].dt.month)
        .groupby("month")
        .agg(units=("quantity", "sum"), revenue=("sale_usd", "sum"))
    )
    months = monthly.index
    names = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar([names[m - 1] for m in months], monthly["units"], color="#4C72B0", alpha=0.8)
    axes[0].set_title("Продажи рынка по месяцам, шт.")
    axes[0].set_ylabel("Количество, шт.")
    left = axes[1]
    right = left.twinx()
    market_line = left.plot(
        [names[m - 1] for m in months],
        monthly["revenue"] / 1e6,
        marker="o",
        color="#4C72B0",
        label="Весь рынок (левая ось)",
    )
    mercur_line = right.plot(
        [names[m - 1] for m in m_mercur.index],
        m_mercur["revenue"] / 1e6,
        marker="s",
        color="#DD8452",
        label="Меркур Авто (правая ось)",
    )
    left.set_title("Динамика выручки по месяцам")
    left.set_ylabel("Весь рынок, млн USD", color="#4C72B0")
    right.set_ylabel("Меркур Авто, млн USD", color="#DD8452")
    left.tick_params(axis="y", colors="#4C72B0")
    right.tick_params(axis="y", colors="#DD8452")
    left.set_ylim(0, monthly["revenue"].max() / 1e6 * 1.15)
    right.set_ylim(0, m_mercur["revenue"].max() / 1e6 * 1.2)
    handles = market_line + mercur_line
    labels = [h.get_label() for h in handles]
    left.legend(handles, labels, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_monthly_trend.png")
    plt.close(fig)


def plot_mercur_position(df: pd.DataFrame) -> None:
    mercur = df[df["company"] == TARGET_COMPANY]
    market = df
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Доля Меркур Авто в регионах присутствия
    m_reg = _group_stats(mercur, "region")
    all_reg = _group_stats(market, "region")
    shares = (m_reg["units"] / all_reg.loc[m_reg.index, "units"] * 100).sort_values()
    axes[0, 0].barh(shares.index, shares.values, color="#4C72B0")
    axes[0, 0].set_title("Доля Меркур Авто в продажах региона, % (шт.)")
    axes[0, 0].set_xlabel("%")

    # 2. Структура продаж по брендам: Меркур vs рынок
    mercur_brand = (
        mercur.groupby("brand")["quantity"].sum() / mercur["quantity"].sum() * 100
    )
    market_brand = market.groupby("brand")["quantity"].sum() / market["quantity"].sum() * 100
    brands = ["Volkswagen", "Audi", "Porsche", "Другие"]
    mercur_vals = [
        mercur_brand.get("Volkswagen", 0),
        mercur_brand.get("Audi", 0),
        mercur_brand.get("Porsche", 0),
        100 - mercur_brand.sum(),
    ]
    market_vals = [
        market_brand.get("Volkswagen", 0),
        market_brand.get("Audi", 0),
        market_brand.get("Porsche", 0),
        market_brand.drop(["Volkswagen", "Audi", "Porsche"], errors="ignore").sum(),
    ]
    x = np.arange(len(brands))
    axes[0, 1].bar(x - 0.2, market_vals, 0.4, label="Рынок", color="#55A868")
    axes[0, 1].bar(x + 0.2, mercur_vals, 0.4, label="Меркур Авто", color="#DD8452")
    axes[0, 1].set_xticks(x, brands)
    axes[0, 1].set_ylabel("% от продаж, шт.")
    axes[0, 1].set_title("Структура продаж по брендам")
    axes[0, 1].legend()

    # 3. Средний чек: рынок / розница / Меркур
    retail = market[market["quantity"] < WHOLESALE_THRESHOLD]
    values = [
        market["sale_usd"].sum() / market["quantity"].sum(),
        retail["sale_usd"].sum() / retail["quantity"].sum(),
        mercur["sale_usd"].sum() / mercur["quantity"].sum(),
    ]
    axes[1, 0].bar(
        ["Весь рынок", "Розница\n(без опта >=10 шт.)", "Меркур Авто"],
        values,
        color=["#55A868", "#8172B3", "#DD8452"],
    )
    for i, v in enumerate(values):
        axes[1, 0].text(i, v + 400, f"${v:,.0f}", ha="center", fontsize=9)
    axes[1, 0].set_title("Средний чек, USD")
    axes[1, 0].set_ylabel("USD")
    axes[1, 0].set_ylim(0, max(values) * 1.2)

    # 4. Структура по сегментам: Меркур vs рынок
    m_seg = (
        mercur.groupby("segment_2013", observed=True)["quantity"].sum()
        / mercur["quantity"].sum()
        * 100
    )
    a_seg = (
        market.groupby("segment_2013", observed=True)["quantity"].sum()
        / market["quantity"].sum()
        * 100
    )
    segs = a_seg.sort_values(ascending=False).index
    x = np.arange(len(segs))
    axes[1, 1].bar(x - 0.2, [a_seg[s] for s in segs], 0.4, label="Рынок", color="#55A868")
    axes[1, 1].bar(
        x + 0.2, [m_seg.get(s, 0) for s in segs], 0.4, label="Меркур Авто", color="#DD8452"
    )
    axes[1, 1].set_xticks(x, [str(s) for s in segs], rotation=20, ha="right")
    axes[1, 1].set_ylabel("% от продаж, шт.")
    axes[1, 1].set_title("Структура продаж по сегментам")
    axes[1, 1].legend()

    fig.suptitle("Позиционирование автоцентра «Меркур Авто» на рынке Казахстана", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_mercur_position.png")
    plt.close(fig)


def plot_mercur_brands(df: pd.DataFrame) -> None:
    mercur = df[df["company"] == TARGET_COMPANY]
    stats = _group_stats(mercur, "brand").sort_values("units")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].barh(stats.index, stats["units"], color="#4C72B0")
    axes[0].set_title("Меркур Авто: продажи по брендам, шт.")
    axes[0].set_xlabel("Количество, шт.")
    max_units = stats["units"].max()
    axes[0].set_xlim(0, max_units * 1.18)
    for i, value in enumerate(stats["units"]):
        axes[0].text(
            value + max_units * 0.01, i, f"{value:,.0f}", va="center", fontsize=8.5
        )

    revenue_mln = stats["revenue"] / 1e6
    axes[1].barh(stats.index, revenue_mln, color="#DD8452")
    axes[1].set_title("Меркур Авто: выручка по брендам")
    axes[1].set_xlabel("Выручка, млн USD")
    max_revenue = revenue_mln.max()
    axes[1].set_xlim(0, max_revenue * 1.18)
    for i, value in enumerate(revenue_mln):
        axes[1].text(
            value + max_revenue * 0.01, i, f"{value:.1f}", va="center", fontsize=8.5
        )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_mercur_brands.png")
    plt.close(fig)


def save_text_summary(metrics: dict) -> None:
    m = metrics["market"]
    t = metrics["mercur"]
    lines = [
        "# Ключевые метрики анализа",
        "",
        "## Рынок",
        f"- Записей: {m['rows']:,}; продано автомобилей: {m['units']:,.0f}; выручка: ${m['revenue_usd']:,.0f}.",
        f"- Средний чек: ${m['avg_check_usd']:,.0f}; медианная цена: ${m['median_price_usd']:,.0f}.",
        f"- Оптовые заказы (quantity >= {WHOLESALE_THRESHOLD}): {m['wholesale']['rows']} записей, {m['wholesale']['units']:,.0f} шт. ({m['wholesale']['unit_share_pct']}% продаж), ${m['wholesale']['revenue_usd']:,.0f} ({m['wholesale']['revenue_share_pct']}% выручки).",
        "",
        "## Меркур Авто",
        f"- Записей: {t['rows']}; продано: {t['units']:,.0f} шт.; выручка: ${t['revenue_usd']:,.0f}.",
        f"- Доля рынка: {t['market_unit_share_pct']}% в штуках и {t['market_revenue_share_pct']}% в выручке; без оптовых заказов: {t['retail_unit_share_pct']}% и {t['retail_revenue_share_pct']}%.",
        f"- Средний чек: ${t['avg_check_usd']:,.0f} (в {t['avg_check_vs_market_ratio']} раза выше рынка и в {t['avg_check_vs_retail_ratio']} раза выше розницы).",
        "",
    ]
    (OUTPUT_DIR / "analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    metrics = compute_metrics(df)
    METRICS_JSON.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_distributions(df)
    plot_brands(df)
    plot_regions(df)
    plot_structure(df)
    plot_monthly(df)
    plot_mercur_position(df)
    plot_mercur_brands(df)
    save_text_summary(metrics)
    print(f"Графики сохранены в {FIGURES_DIR}")
    print(f"Метрики сохранены в {METRICS_JSON}")


if __name__ == "__main__":
    main()
