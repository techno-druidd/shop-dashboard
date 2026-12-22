from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REQUIRED_COLUMNS = {
    "orders": {"order_id", "user_id", "order_date", "item_id", "quantity", "price_per_unit"},
    "users": {"user_id", "user_name", "registration_date", "city", "user_segment"},
    "items": {"item_id", "item_name", "category", "supplier", "base_price"},
}
WEEKDAY_NAMES = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]


@st.cache_data(show_spinner="Загружаю CSV-файлы…")
def load_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Загружает три исходные таблицы. Результат кэшируется Streamlit."""
    folder = Path(data_dir)
    files = {
        "orders": folder / "orders.csv",
        "users": folder / "users.csv",
        "items": folder / "items.csv",
    }

    missing_files = [str(path) for path in files.values() if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Не найдены CSV-файлы: " + ", ".join(missing_files)
            + ". Поместите orders.csv, users.csv и items.csv в папку data рядом с app.py."
        )

    data = {
        name: pd.read_csv(path, encoding="utf-8-sig")
        for name, path in files.items()
    }

    for name, required in REQUIRED_COLUMNS.items():
        absent = required - set(data[name].columns)
        if absent:
            raise ValueError(
                f"В файле {name}.csv отсутствуют обязательные столбцы: {', '.join(sorted(absent))}"
            )

    return data["orders"], data["users"], data["items"]


def prepare_data(
    orders_raw: pd.DataFrame,
    users_raw: pd.DataFrame,
    items_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Очищает, объединяет таблицы и рассчитывает выручку по строкам заказа."""
    orders = orders_raw.copy()
    users = users_raw.copy()
    items = items_raw.copy()

    # Справочники должны иметь уникальные ключи: иначе merge размножит строки заказов.
    duplicate_user_keys = int(users["user_id"].duplicated(keep=False).sum())
    duplicate_item_keys = int(items["item_id"].duplicated(keep=False).sum())
    if duplicate_user_keys:
        raise ValueError(
            f"В users.csv обнаружены повторяющиеся user_id ({duplicate_user_keys} строк). "
            "Сначала устраните неоднозначность справочника пользователей."
        )
    if duplicate_item_keys:
        raise ValueError(
            f"В items.csv обнаружены повторяющиеся item_id ({duplicate_item_keys} строк). "
            "Сначала устраните неоднозначность справочника товаров."
        )

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    users["registration_date"] = pd.to_datetime(users["registration_date"], errors="coerce")
    orders["quantity"] = pd.to_numeric(orders["quantity"], errors="coerce")
    orders["price_per_unit"] = pd.to_numeric(orders["price_per_unit"], errors="coerce")
    items["base_price"] = pd.to_numeric(items["base_price"], errors="coerce")

    # Без этих полей невозможно определить дату и сумму строки заказа.
    invalid_transaction_mask = (
        orders["order_id"].isna()
        | orders["order_date"].isna()
        | orders["quantity"].isna()
        | orders["price_per_unit"].isna()
    )
    dropped_transaction_rows = int(invalid_transaction_mask.sum())
    orders = orders.loc[~invalid_transaction_mask].copy()

    # LEFT JOIN сохраняет все корректные строки заказов, даже если справочник неполон.
    merged = orders.merge(
        users,
        on="user_id",
        how="left",
        validate="many_to_one",
        indicator="_user_merge",
    )
    unmatched_users = int((merged["_user_merge"] == "left_only").sum())
    merged = merged.drop(columns="_user_merge")

    merged = merged.merge(
        items,
        on="item_id",
        how="left",
        validate="many_to_one",
        indicator="_item_merge",
    )
    unmatched_items = int((merged["_item_merge"] == "left_only").sum())
    merged = merged.drop(columns="_item_merge")

    # Текстовые поля справочников заполняются явно, а не удаляются вместе с заказом.
    text_columns = [
        "user_name", "city", "user_segment", "item_name", "category", "supplier"
    ]
    for column in text_columns:
        merged[column] = merged[column].fillna("Unknown").astype(str)

    # Фактическая выручка рассчитывается по цене в заказе, а не по базовой цене каталога.
    merged["line_revenue"] = merged["quantity"] * merged["price_per_unit"]
    merged["order_date"] = pd.to_datetime(merged["order_date"], errors="coerce")
    merged["registration_date"] = pd.to_datetime(merged["registration_date"], errors="coerce")

    quality = {
        "orders_rows_input": int(len(orders_raw)),
        "orders_rows_after_cleaning": int(len(orders)),
        "dropped_transaction_rows": dropped_transaction_rows,
        "unmatched_users": unmatched_users,
        "unmatched_items": unmatched_items,
        "duplicate_user_keys": duplicate_user_keys,
        "duplicate_item_keys": duplicate_item_keys,
    }
    return merged, quality


def format_integer(value: int) -> str:
    return f"{int(value):,}".replace(",", " ")


def format_money(value: float) -> str:
    return f"{float(value):,.2f}".replace(",", " ").replace(".", ",")


def calculate_kpis(data: pd.DataFrame) -> Dict[str, float]:
    order_count = int(data["order_id"].nunique())
    revenue = float(data["line_revenue"].sum())
    unique_users = int(data["user_id"].nunique())
    average_check = revenue / order_count if order_count else 0.0
    return {
        "orders": order_count,
        "revenue": revenue,
        "users": unique_users,
        "average_check": average_check,
    }


def apply_filters(
    data: pd.DataFrame,
    date_range: Tuple[pd.Timestamp, pd.Timestamp],
    category: str,
) -> pd.DataFrame:
    start_date, end_date = date_range
    mask = data["order_date"].dt.date.between(start_date.date(), end_date.date())
    if category != "Все категории":
        mask &= data["category"].eq(category)
    return data.loc[mask].copy()


st.set_page_config(
    page_title="Аналитика интернет-магазина",
    page_icon="📊",
    layout="wide",
)
st.title("Анализ эффективности интернет-магазина")
st.caption(
    "Интерактивный дашборд по заказам, пользователям и товарам. "
    "Выручка = количество × цена за единицу из orders.csv."
)

if all((DATA_DIR / filename).is_file() for filename in ("orders.csv", "users.csv", "items.csv")):
    resolved_data_dir = DATA_DIR
elif all((BASE_DIR / filename).is_file() for filename in ("orders.csv", "users.csv", "items.csv")):
    resolved_data_dir = BASE_DIR
else:
    st.error(
        "Не найдены все три CSV-файла. Распакуйте архив в папку data рядом с app.py "
        "или поместите orders.csv, users.csv и items.csv в корень проекта."
    )
    st.stop()

try:
    orders_df, users_df, items_df = load_data(str(resolved_data_dir))
    full_data, data_quality = prepare_data(orders_df, users_df, items_df)
except Exception as error:
    st.error(f"Не удалось подготовить данные: {error}")
    st.stop()

if full_data.empty:
    st.error("После очистки не осталось корректных строк заказов. Проверьте исходные CSV-файлы.")
    st.stop()

min_date = full_data["order_date"].min().date()
max_date = full_data["order_date"].max().date()

# Единые фильтры применяются ко всем вкладкам дашборда.
st.sidebar.header("Фильтры")
selected_range = st.sidebar.date_input(
    "Период заказов",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(selected_range, (tuple, list)):
    if len(selected_range) == 2:
        start_date, end_date = selected_range
    elif len(selected_range) == 1:
        start_date = end_date = selected_range[0]
    else:
        start_date, end_date = min_date, max_date
else:
    start_date = end_date = selected_range

if start_date > end_date:
    start_date, end_date = end_date, start_date

categories = sorted(full_data["category"].dropna().astype(str).unique().tolist())
selected_category = st.sidebar.selectbox(
    "Категория товара",
    options=["Все категории"] + categories,
    index=0,
)
filtered_data = apply_filters(
    full_data,
    (pd.Timestamp(start_date), pd.Timestamp(end_date)),
    selected_category,
)

st.sidebar.caption(f"Строк после фильтрации: {len(filtered_data)}")
st.caption(
    f"Период в исходных данных: {min_date.strftime('%d.%m.%Y')} — "
    f"{max_date.strftime('%d.%m.%Y')}. "
    f"Текущий выбор: {start_date.strftime('%d.%m.%Y')} — {end_date.strftime('%d.%m.%Y')}."
)

raw_tab, kpi_tab, charts_tab, insights_tab = st.tabs(
    ["Сырые данные", "Ключевые показатели", "Визуализация", "Аналитические выводы"]
)

# Сырые данные
with raw_tab:
    st.subheader("Объединённые данные о заказах, пользователях и товарах")
    st.write(
        "Таблицы объединены по `user_id` и `item_id`. Фильтры периода и категории "
        "находятся слева и действуют на весь дашборд."
    )
    display_columns = [
        "order_id", "order_date", "user_id", "user_name", "city", "user_segment",
        "registration_date", "item_id", "item_name", "category", "quantity", "price_per_unit",
        "line_revenue", "supplier", "base_price",
    ]
    st.dataframe(
        filtered_data[display_columns].sort_values(["order_date", "order_id"]),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Скачать отфильтрованные данные (CSV)",
        data=filtered_data[display_columns].to_csv(index=False).encode("utf-8-sig"),
        file_name="filtered_orders.csv",
        mime="text/csv",
    )

    with st.expander("Проверка качества и структуры данных"):
        quality_cols = st.columns(4)
        quality_cols[0].metric("Строк в orders.csv", format_integer(data_quality["orders_rows_input"]))
        quality_cols[1].metric("Строк после очистки", format_integer(data_quality["orders_rows_after_cleaning"]))
        quality_cols[2].metric("Несопоставленных пользователей", format_integer(data_quality["unmatched_users"]))
        quality_cols[3].metric("Несопоставленных товаров", format_integer(data_quality["unmatched_items"]))
        st.write("Количество пропусков в итоговом DataFrame до фильтрации:")
        null_summary = full_data.isna().sum().rename("Количество пропусков").to_frame()
        st.dataframe(null_summary, use_container_width=True)
        st.write("Типы данных итогового DataFrame:")
        dtype_summary = full_data.dtypes.astype(str).rename("Тип данных").to_frame()
        st.dataframe(dtype_summary, use_container_width=True)
        if data_quality["dropped_transaction_rows"]:
            st.warning(
                f"Исключено строк с некорректным order_id, датой, количеством или ценой: "
                f"{data_quality['dropped_transaction_rows']}."
            )
        if data_quality["unmatched_users"] or data_quality["unmatched_items"]:
            st.warning(
                "Часть заказов не сопоставилась со справочниками. Такие заказы сохранены; "
                "текстовые атрибуты заменены на Unknown."
            )
        if not data_quality["dropped_transaction_rows"] and not data_quality["unmatched_users"] and not data_quality["unmatched_items"]:
            st.success("Критичных проблем качества данных при загрузке не обнаружено.")

# Ключевые показатели
with kpi_tab:
    st.subheader("Ключевые показатели за выбранный период")
    if filtered_data.empty:
        st.info("По выбранным фильтрам заказов нет.")
    else:
        kpis = calculate_kpis(filtered_data)
        metric_cols = st.columns(4)
        metric_cols[0].metric("Количество заказов", format_integer(kpis["orders"]))
        metric_cols[1].metric("Общая выручка", format_money(kpis["revenue"]))
        metric_cols[2].metric("Уникальные пользователи", format_integer(kpis["users"]))
        metric_cols[3].metric("Средний чек", format_money(kpis["average_check"]))
        st.caption(
            "Выручка и средний чек показаны в денежных единицах исходного набора данных; "
            "валюта в CSV явно не указана. Средний чек = выручка / число уникальных заказов."
        )

# Визуализация
with charts_tab:
    st.subheader("Визуализация продаж")
    if filtered_data.empty:
        st.info("Недостаточно данных для построения графиков по выбранным фильтрам.")
    else:
        left_col, right_col = st.columns(2)

        with left_col:
            st.markdown("**Топ-10 товаров по выручке**")
            top_products = (
                filtered_data.groupby("item_name", as_index=False)["line_revenue"]
                .sum()
                .sort_values("line_revenue", ascending=False)
                .head(10)
                .sort_values("line_revenue", ascending=True)
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(top_products["item_name"], top_products["line_revenue"])
            ax.set_xlabel("Выручка, денежные единицы")
            ax.set_ylabel("Товар")
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            ax.set_axisbelow(True)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with right_col:
            st.markdown("**Выручка по категориям товаров**")
            category_revenue = (
                filtered_data.groupby("category")["line_revenue"]
                .sum()
                .sort_values(ascending=False)
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(category_revenue.index, category_revenue.values)
            ax.set_ylabel("Выручка, денежные единицы")
            ax.set_xlabel("Категория")
            ax.tick_params(axis="x", rotation=35)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.set_axisbelow(True)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown("**Количество заказов по дням недели**")
        weekday_orders = (
            filtered_data.assign(weekday_num=filtered_data["order_date"].dt.dayofweek)
            .groupby("weekday_num")["order_id"]
            .nunique()
            .reindex(range(7), fill_value=0)
        )
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(WEEKDAY_NAMES, weekday_orders.values, marker="o", linewidth=2)
        ax.set_ylabel("Количество заказов")
        ax.set_xlabel("День недели")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# Аналитические выводы
with insights_tab:
    st.subheader("Аналитические выводы")
    if filtered_data.empty:
        st.info("Невозможно сформулировать выводы: по выбранным фильтрам нет заказов.")
    else:
        kpis = calculate_kpis(filtered_data)
        category_revenue = filtered_data.groupby("category")["line_revenue"].sum().sort_values(ascending=False)
        product_revenue = filtered_data.groupby("item_name")["line_revenue"].sum().sort_values(ascending=False)
        weekday_orders = (
            filtered_data.assign(weekday_num=filtered_data["order_date"].dt.dayofweek)
            .groupby("weekday_num")["order_id"]
            .nunique()
            .reindex(range(7), fill_value=0)
        )

        top_category = str(category_revenue.index[0])
        top_category_value = float(category_revenue.iloc[0])
        category_share = top_category_value / kpis["revenue"] * 100 if kpis["revenue"] else 0.0
        top_product = str(product_revenue.index[0])
        top_product_value = float(product_revenue.iloc[0])
        product_share = top_product_value / kpis["revenue"] * 100 if kpis["revenue"] else 0.0
        peak_weekday_num = int(weekday_orders.idxmax())
        peak_weekday = WEEKDAY_NAMES[peak_weekday_num]
        peak_orders = int(weekday_orders.loc[peak_weekday_num])
        peak_share = peak_orders / kpis["orders"] * 100 if kpis["orders"] else 0.0

        st.markdown(
            f"1. **Главная категория по выручке — {top_category}.** "
            f"На неё приходится {category_share:.1f}% выручки "
            f"({format_money(top_category_value)} денежных единиц)."
        )
        st.markdown(
            f"2. **Лидер по выручке среди товаров — {top_product}.** "
            f"Выручка товара составляет {format_money(top_product_value)} "
            f"({product_share:.1f}% общей выручки)."
        )
        st.markdown(
            f"3. **Наибольшее число заказов приходится на день недели «{peak_weekday}».** "
            f"За выбранный период в этот день недели оформлено {peak_orders} заказов "
            f"({peak_share:.1f}% от всех заказов)."
        )

        # Дополнительное сравнение будних и выходных дней с учётом числа календарных дней.
        daily_orders = (
            filtered_data.assign(order_day=filtered_data["order_date"].dt.normalize())
            .groupby("order_day")["order_id"]
            .nunique()
        )
        calendar_days = pd.date_range(
            filtered_data["order_date"].min().normalize(),
            filtered_data["order_date"].max().normalize(),
            freq="D",
        )
        daily_orders = daily_orders.reindex(calendar_days, fill_value=0)
        weekend_mask = daily_orders.index.dayofweek >= 5
        weekend_average = float(daily_orders.loc[weekend_mask].mean()) if weekend_mask.any() else 0.0
        weekday_average = float(daily_orders.loc[~weekend_mask].mean()) if (~weekend_mask).any() else 0.0
        if weekend_mask.any() and (~weekend_mask).any():
            if weekend_average > weekday_average:
                comparison = "В среднем за календарный день выходные активнее будней"
            elif weekend_average < weekday_average:
                comparison = "В среднем за календарный день будни активнее выходных"
            else:
                comparison = "Среднее число заказов за календарный день одинаково в будни и выходные"
            st.markdown(
                f"4. **Сравнение будней и выходных.** {comparison}: "
                f"{weekend_average:.2f} заказа в выходной день против "
                f"{weekday_average:.2f} в будний день."
            )

        if kpis["users"]:
            orders_per_user = kpis["orders"] / kpis["users"]
            st.markdown(
                f"5. **Заказы на пользователя.** На одного уникального пользователя приходится "
                f"в среднем {orders_per_user:.2f} заказа за выбранный период. "
                "Показатель рассчитан для текущей выборки."
            )

        st.caption(
            "Выводы пересчитываются при изменении периода или категории. "
            "Они описывают только строки, попавшие в текущую выборку, и не доказывают причинно-следственные связи."
        )

st.divider()
st.caption(
    "Валюта исходных цен не обозначена. Суммы отображаются без валютного символа."
)
