"""Точка входа: запускает очистку данных и затем анализ.

Запуск из корня проекта: python main.py
"""

from analyze_data import main as run_analysis
from clean_data import main as run_cleaning


def main() -> None:
    run_cleaning()
    run_analysis()


if __name__ == "__main__":
    main()
