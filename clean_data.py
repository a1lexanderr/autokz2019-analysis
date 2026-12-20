"""Очистка и предподготовка датасета продаж автомобилей в Казахстане (2019).

Запуск из корня проекта: python clean_data.py
Скрипт читает autokz2019.csv, удаляет неинформативные столбцы и дубликаты,
исправляет неявные дубликаты и аномалии, приводит типы данных и сохраняет
готовый к анализу датасет в output/autokz2019_clean.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Пути и константы
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
RAW_CSV = ROOT_DIR / "autokz2019.csv"
OUTPUT_DIR = ROOT_DIR / "output"
CLEAN_CSV = OUTPUT_DIR / "autokz2019_clean.csv"
CLEANING_SUMMARY_JSON = OUTPUT_DIR / "cleaning_summary.json"

# Неинформативные / сильно разреженные столбцы (по условию задачи).
# В исходном файле им соответствуют:
#   Дилер -> Наименование дилерского центра
#   Тип платежа -> Форма расчета
#   Сегмент ЕПР -> Сегментация Eng
#   Локализация -> Локализация производства
COLUMNS_TO_DROP = [
    "Модификация",
    "Сегмент",
    "Тип клиента",
    "Форма расчета",
    "Локализация производства",
    "Сегментация Eng",
    "Наименование дилерского центра",
]

RENAME_COLUMNS = {
    "Год": "sale_year",
    "Месяц": "sale_month",
    "Компания": "company",
    "Бренд": "brand",
    "Модель": "model",
    "Год выпуска": "model_year",
    "Страна-производитель": "country",
    "Вид топлива": "fuel_type",
    "Объём двиг, л,": "engine_volume",
    "Коробка передач": "transmission",
    "Тип привода": "drive_type",
    "Регион": "region",
    "Количество": "quantity",
    "Цена, USD": "price_usd",
    "Продажа, USD": "sale_usd",
    "Область": "area",
    "Сегментация 2013": "segment_2013",
    "Класс 2013": "class_2013",
}

COUNTRY_ALPHA3 = {
    "Республика Казахстан": "KAZ",
    "Российская Федерация": "RUS",
    "Япония": "JPN",
    "Турция": "TUR",
    "Таиланд": "THA",
    "США": "USA",
    "Германия": "DEU",
    "UK": "GBR",
    "Китай": "CHN",
    "Узбекистан": "UZB",
    "Австрия": "AUT",
    "Швеция": "SWE",
    "Корея": "KOR",
    "Нидерланды": "NLD",
    "Испания": "ESP",
    "Польша": "POL",
    "Бельгия": "BEL",
    "Венгрия": "HUN",
    "Белоруссия": "BLR",
}

FUEL_MAP = {
    "бензин": "F",
    "дизель": "D",
    "электричество": "E",
    "электро": "E",
    "гибрид": "HYB",
}

DRIVE_4WD = {"4WD", "4 WD", "ПОЛНЫЙ", "AWD", "QUATTRO", "4MOTION", "4X4", "4Х4"}
DRIVE_FWD = {"FF", "FWD", "ПЕРЕДНИЙ", "ПЕРЕДНИЙ (FF)"}
DRIVE_RWD = {"RWD", "ЗАДНИЙ"}
DRIVE_2WD = {"2WD", "2 WD"}
DRIVE_4X2 = {"4Х2", "4X2", "4Х2.2"}

MONTHS_RU = {
    "январь": 1,
    "февраль": 2,
    "март": 3,
    "апрель": 4,
    "май": 5,
    "июнь": 6,
    "июль": 7,
    "август": 8,
    "сентябрь": 9,
    "октябрь": 10,
    "ноябрь": 11,
    "декабрь": 12,
}

# Канонические названия компаний: устраняем пробелы, транслитерацию,
# опечатки и варианты написания одного и того же юридического лица.
COMPANY_CANONICAL = {
    "Mercur Autos": "Mercur Auto",
    "Autokapital": "Autokapital",
    "Автокапитал": "Autokapital",
    "Ravon Motors Kazakstan": "Ravon Motors Kazakhstan",
    "Равон Моторс Казахстан": "Ravon Motors Kazakhstan",
    "MMC RUS": "MMC RUS",
    "ММС Рус": "MMC RUS",
    "Caspian Motors": "Caspian Motors",
    "Каспиан Моторс": "Caspian Motors",
    "Hino Motors": "Hino Motors Kazakhstan",
    "Хино Моторс Казахстан": "Hino Motors Kazakhstan",
}


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------


def _to_numeric(series: pd.Series) -> pd.Series:
    """Преобразует строковый числовой столбец с запятой/точкой в float."""
    cleaned = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def _clean_text(series: pd.Series) -> pd.Series:
    """Убирает лишние пробелы и пустые строки заменяет на NaN."""
    cleaned = series.astype("string").str.strip()
    return cleaned.mask(cleaned == "")


def normalize_company(value: str | pd.NA) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    value = " ".join(str(value).split())
    return COMPANY_CANONICAL.get(value, value)


def normalize_country(value: str | pd.NA) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    value = " ".join(str(value).split())
    return COUNTRY_ALPHA3.get(value, value)


def normalize_fuel(value: str | pd.NA) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    key = str(value).strip().lower()
    if key in {"0", "2", "1,6", "#н/д", "#нд"}:
        return pd.NA
    return FUEL_MAP.get(key, pd.NA)


def normalize_drive(value: str | pd.NA, segment_2013: str | pd.NA = pd.NA) -> str | pd.NA:
    """Приводит тип привода к FWD / RWD / 4WD.

    Для неоднозначного «2WD» используем сегмент: легковые/внедорожники — FWD,
    коммерческий транспорт и пикапы — RWD (заднеприводная база).
    «4x2» у грузовиков и автобусов также означает задний привод.
    """
    if pd.isna(value):
        return pd.NA
    key = str(value).strip().upper()
    if key in {"", "0", "#Н/Д", "#НД", "АСТАНА"}:
        return pd.NA
    if key in DRIVE_4WD:
        return "4WD"
    if key in DRIVE_FWD:
        return "FWD"
    if key in DRIVE_RWD:
        return "RWD"
    if key in DRIVE_4X2:
        return "RWD"
    if key in DRIVE_2WD:
        commercial = str(segment_2013).strip() in {
            "Коммерческие автомобили",
            "Пикапы",
        }
        return "RWD" if commercial else "FWD"
    return pd.NA


def normalize_transmission(value: str | pd.NA) -> str | pd.NA:
    """Упрощает коробку передач до двух категорий: Автомат / Механика."""
    if pd.isna(value):
        return pd.NA
    raw = " ".join(str(value).strip().upper().split())
    if raw in {"", "0", "#Н/Д", "#НД", "4WD", "ПЕРЕДНИЙ", "TDI"}:
        return pd.NA

    # Приводим кириллические буквы-двойники к латинице для единого разбора.
    table = str.maketrans(
        {
            "А": "A",
            "Т": "T",
            "М": "M",
            "К": "K",
            "П": "P",
            "С": "C",
            "Е": "E",
            "О": "O",
            "В": "B",
            "Р": "P",
            "Н": "H",
        }
    )
    s = raw.translate(table)
    s = s.replace(" ", "")

    # Роботы, вариаторы, классические АКПП, преселективы, редуктор электромобиля.
    auto_markers = (
        "AT",
        "A/T",
        "AKП",
        "AKP",
        "CVT",
        "ВАРИAТОР",
        "ВАРИАТОР",
        "DSG",
        "DCT",
        "PDK",
        "TRONIC",
        "POWERSHIFT",
        "AMT",
        "АКП",
        "РЕДУКТОР",
        "STEPTRONIC",
        "TIPTRONIC",
    )
    if any(marker in s for marker in auto_markers):
        return "Автомат"
    if s == "8":  # Porsche Cayenne: 8-ступенчатая АКПП
        return "Автомат"

    manual_markers = ("MT", "M/T", "MКП", "MKП", "MEX", "MЕХ", "МЕХ", "МКП")
    if any(marker in s for marker in manual_markers):
        return "Механика"

    # Короткие записи вида 5M / 6M / 5MT разобраны выше; отдельно ловим 5M.
    if len(s) == 2 and s[0].isdigit() and s[1] == "M":
        return "Механика"
    if len(s) == 3 and s[0].isdigit() and s[1:] in {"MT", "AT"}:
        return "Автомат" if s[1:] == "AT" else "Механика"
    return pd.NA


def clean_engine_volume(df: pd.DataFrame) -> pd.Series:
    """Извлекает числовой объём двигателя (л) и исправляет явные аномалии."""
    raw = df["engine_volume"].astype("string").str.strip()
    raw = raw.mask(raw == "")

    # 1. Убираем буквы L/л, запятые-разделители и лишние знаки, затем
    #    извлекаем первое число (например, «1,6 MPI» -> 1.6, «4,98 L,» -> 4.98).
    prepared = (
        raw.str.replace(",", ".", regex=False)
        .str.replace(r"[LlЛл]", "", regex=True)
        .str.replace(r"[^\d.]", " ", regex=True)
        .str.strip()
    )
    volume = prepared.str.extract(r"(\d+(?:\.\d+)?)")[0]
    volume = pd.to_numeric(volume, errors="coerce")

    # 2. Электромобили: «88 KWH» (ёмкость батареи) и «400 Л.С.» (мощность)
    #    не являются объёмом ДВС — обнуляем в пропуск.
    is_electric_anomaly = raw.str.contains("KWH", case=False, na=False)
    is_power_anomaly = raw.str.contains("Л\\.?\\s*С", case=False, na=False, regex=True)
    volume = volume.mask(is_electric_anomaly | is_power_anomaly)

    # 3. Chevrolet Niva: артефакты 2.7 … 26.7 при реальном объёме 1.7 л.
    niva_mask = (df["brand"].str.strip() == "Chevrolet") & (
        df["model"].str.strip() == "Niva"
    )
    volume = volume.mask(niva_mask & (volume > 2.0), 1.7)
    volume = volume.mask(niva_mask & volume.isna() & raw.notna(), 1.7)

    # 4. Volkswagen Polo: 8.7 и 2.0 при модификации MPI — это 1.6 л.
    polo_mask = (df["brand"].str.strip() == "Volkswagen") & (
        df["model"].str.strip() == "Polo"
    )
    volume = volume.mask(polo_mask & volume.isin([8.7, 2.0]), 1.6)

    # 5. Нулевые значения считаем пропуском.
    volume = volume.mask(volume <= 0)
    return volume.round(3)


def _repair_renault_shifted_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Исправляет сдвиг значений в строках Renault Duster/Sandero.

    В исходнике у части этих строк объём двигателя попал в столбец топлива,
    тип коробки — в столбец объёма, а привод — в столбец коробки.
    """
    df = df.copy()
    fuel_num = df["fuel_type"].astype("string").str.strip()
    mask = df["brand"].str.strip().eq("Renault") & fuel_num.isin(["1,6", "2"])
    if not mask.any():
        return df

    idx = df.index[mask]
    for i in idx:
        numeric_volume = str(df.at[i, "fuel_type"]).strip().replace(",", ".")
        raw_transmission = str(df.at[i, "engine_volume"]).strip()
        raw_box_or_drive = str(df.at[i, "transmission"]).strip()
        old_drive = str(df.at[i, "drive_type"]).strip()

        df.at[i, "fuel_type"] = "Бензин"
        df.at[i, "engine_volume"] = numeric_volume
        # В столбце объёма лежала коробка (AT/MT) либо 0.
        df.at[i, "transmission"] = (
            raw_transmission if raw_transmission.upper() in {"AT", "MT"} else pd.NA
        )
        # В столбце коробки лежал привод (Передний/4WD) либо 0.
        if raw_box_or_drive.upper() in DRIVE_4WD | DRIVE_FWD | DRIVE_RWD:
            df.at[i, "drive_type"] = raw_box_or_drive
        else:
            df.at[i, "drive_type"] = old_drive if old_drive != "0" else pd.NA
    return df


def _normalize_title_case(series: pd.Series) -> pd.Series:
    """Нормальный регистр: каждое слово с заглавной буквы."""
    cleaned = _clean_text(series)
    return cleaned.str.title()


# ---------------------------------------------------------------------------
# Основной конвейер очистки
# ---------------------------------------------------------------------------


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Читает исходный CSV с учётом разделителя ; и десятичной запятой."""
    return pd.read_csv(
        path,
        sep=";",
        decimal=",",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
    )


def clean_data(raw: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Выполняет полный цикл очистки и возвращает (датасет, сводка)."""
    if raw is None:
        raw = load_raw()

    summary: dict[str, object] = {"raw_rows": int(len(raw)), "raw_columns": int(raw.shape[1])}

    # --- Шаг 1. Удаление неинформативных столбцов и переименование ---------
    df = raw.drop(columns=[c for c in COLUMNS_TO_DROP if c in raw.columns]).copy()
    df = df.rename(columns=RENAME_COLUMNS)

    # Удаление полностью пустых строк и явных дубликатов.
    rows_before_drop = len(df)
    df = df.dropna(how="all")
    summary["empty_rows_removed"] = int(rows_before_drop - len(df))
    rows_before_dedup = len(df)
    df = df.drop_duplicates()
    summary["duplicates_removed"] = int(rows_before_dedup - len(df))
    summary["rows_after_dedup"] = int(len(df))

    # --- Шаг 2. Приведение строковых значений ------------------------------
    for col in [
        "company",
        "brand",
        "model",
        "country",
        "fuel_type",
        "engine_volume",
        "transmission",
        "drive_type",
        "region",
        "area",
        "segment_2013",
        "class_2013",
    ]:
        df[col] = _clean_text(df[col])

    df["company"] = df["company"].map(normalize_company)

    # Восстановление сдвинутых строк Renault до нормализации топлива/привода.
    df = _repair_renault_shifted_rows(df)

    df["country"] = df["country"].map(normalize_country)
    df["fuel_type"] = df["fuel_type"].map(normalize_fuel)
    df["drive_type"] = [
        normalize_drive(v, seg)
        for v, seg in zip(df["drive_type"], df["segment_2013"])
    ]
    df["transmission"] = df["transmission"].map(normalize_transmission)
    df["engine_volume"] = clean_engine_volume(df)

    df["region"] = _normalize_title_case(df["region"])
    df["area"] = _normalize_title_case(df["area"])

    # --- Шаг 3. Числовые столбцы -------------------------------------------
    df["quantity"] = _to_numeric(df["quantity"])
    df["price_usd"] = _to_numeric(df["price_usd"])
    df["sale_usd"] = _to_numeric(df["sale_usd"])
    df["model_year"] = _to_numeric(
        df["model_year"].astype("string").str.replace(r"\s+", "", regex=True)
    )

    # Аномальные/некорректные записи: возврат (quantity = -1) и незавершённые
    # продажи без количества и с нулевой суммой.
    invalid_qty = df["quantity"].isna() & df["sale_usd"].eq(0)
    negative_qty = df["quantity"].lt(0)
    summary["negative_quantity_rows_removed"] = int(negative_qty.sum())
    summary["missing_quantity_zero_sale_rows_removed"] = int(invalid_qty.sum())
    df = df.loc[~(negative_qty | invalid_qty)].copy()

    # --- Шаг 4. Дата продажи (последний день месяца) -----------------------
    month_num = (
        df["sale_month"].astype("string").str.strip().str.lower().map(MONTHS_RU)
    )
    year_num = pd.to_numeric(df["sale_year"], errors="coerce")
    month_start = pd.to_datetime(
        dict(year=year_num, month=month_num, day=1), errors="coerce"
    )
    df["sale_date"] = month_start + pd.offsets.MonthEnd(0)
    df = df.drop(columns=["sale_year", "sale_month"])

    # --- Шаг 5. Финальные типы данных --------------------------------------
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df["model_year"] = df["model_year"].astype("Int64")
    for col in ["fuel_type", "transmission", "drive_type", "segment_2013", "class_2013"]:
        df[col] = df[col].astype("category")

    column_order = [
        "sale_date",
        "company",
        "brand",
        "model",
        "model_year",
        "country",
        "fuel_type",
        "engine_volume",
        "transmission",
        "drive_type",
        "region",
        "area",
        "quantity",
        "price_usd",
        "sale_usd",
        "segment_2013",
        "class_2013",
    ]
    df = df[column_order]

    # После нормализации часть строк могла стать полностью идентичной —
    # устраняем появившиеся неявные дубликаты.
    before_final_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    summary["post_cleaning_duplicates_removed"] = int(before_final_dedup - len(df))
    summary["clean_rows"] = int(len(df))
    summary["clean_columns"] = int(df.shape[1])
    summary["missing_after_cleaning"] = {
        col: int(df[col].isna().sum()) for col in df.columns
    }
    summary["dtypes"] = {col: str(dtype) for col, dtype in df.dtypes.items()}
    summary["unique_values"] = {
        col: sorted(map(str, df[col].dropna().astype(str).unique()))
        for col in ["country", "fuel_type", "transmission", "drive_type", "company"]
    }
    summary["sales_rows_total"] = int(len(df))
    summary["units_sold_total"] = float(df["quantity"].sum())
    summary["revenue_total_usd"] = float(df["sale_usd"].sum())

    return df, summary


def save_clean(df: pd.DataFrame, path: Path = CLEAN_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    df, summary = clean_data()
    save_clean(df)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CLEANING_SUMMARY_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Очищено строк: {len(df)} (исходно {summary['raw_rows']})")
    print(f"Сохранено: {CLEAN_CSV}")
    print(f"Сводка: {CLEANING_SUMMARY_JSON}")


if __name__ == "__main__":
    main()
