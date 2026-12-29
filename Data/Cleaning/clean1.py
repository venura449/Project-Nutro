import pandas as pd
import numpy as np
import re
import os
import glob

RAW_DIR = "Data/raw"
OUT_PATH = "Data/processed/integrated_nutrition_db.csv"
os.makedirs("Data/processed", exist_ok=True)


# Helper to clean numeric strings like 'tr', 'nd', '[12.3]', '<0.1', '-'
def clean_numeric(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in ["tr", "nd", "0", "0.0"]:
        return 0.0
    if s in ["-", "na", "n/a", ""]:
        return np.nan
    s = re.sub(r"[\[\]<>]", "", s).replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


# ==========================================
# 1. PROCESS SRI LANKAN FOOD DATABASE
# ==========================================
def process_sri_lankan():
    # Automatically finds 'Sri Lanka FCT 2021(...).csv'
    sl_files = glob.glob(f"{RAW_DIR}/Sri Lanka FCT*.csv")
    if not sl_files:
        raise FileNotFoundError("Sri Lanka FCT CSV not found in Data/raw")

    df = pd.read_csv(sl_files[0], skiprows=3)
    df.columns = [
        "food_id",
        "food_name",
        "energy_kcal",
        "energy_kj",
        "water_g",
        "protein_g",
        "fat_g",
        "carbs_g",
        "fibre_g",
        "fib_sol",
        "fib_ins",
        "ash_g",
    ]
    df = df.dropna(subset=["food_id", "food_name"]).copy()
    df = df[df["food_id"].astype(str).str.startswith("SL", na=False)]

    prefix_map = {
        "SLA": "Cereals",
        "SLB": "Starchy Roots & Tubers",
        "SLC": "Legumes",
        "SLD": "Vegetables",
        "SLE": "Fruits",
        "SLF": "Fish & Seafood",
        "SLG": "Dairy",
        "SLH": "Meat & Eggs",
        "SLI": "Nuts & Seeds",
        "SLJ": "Oils & Fats",
        "SLK": "Herbs & Spices",
        "SLL": "Beverages",
    }
    df["food_category"] = df["food_id"].str[:3].map(prefix_map).fillna("Miscellaneous")
    df["food_id"] = "SL_" + df["food_id"].str.strip()
    df["source"] = "Sri_Lankan_DB"

    cols = ["energy_kcal", "protein_g", "carbs_g", "fat_g", "fibre_g"]
    for c in cols:
        df[c] = df[c].apply(clean_numeric)

    df.loc[
        df["food_category"] == "Oils & Fats", ["protein_g", "carbs_g", "fibre_g"]
    ] = df.loc[
        df["food_category"] == "Oils & Fats", ["protein_g", "carbs_g", "fibre_g"]
    ].fillna(
        0.0
    )

    return df[["food_id", "food_name", "food_category", "source"] + cols]


# ==========================================
# 2. PROCESS USDA FOODDATA CENTRAL
# ==========================================
def process_usda():
    foods = pd.read_csv(
        f"{RAW_DIR}/food.csv",
        usecols=["fdc_id", "data_type", "description", "food_category_id"],
    )
    foods = foods[foods["data_type"].isin(["foundation_food", "sr_legacy_food"])].copy()

    categories = pd.read_csv(
        f"{RAW_DIR}/food_category.csv", usecols=["id", "description"]
    )
    foods["food_category_id"] = foods["food_category_id"].astype("string")
    categories["id"] = categories["id"].astype("string")
    categories.rename(
        columns={"id": "food_category_id", "description": "food_category"}, inplace=True
    )
    foods = foods.merge(categories, on="food_category_id", how="left")

    target_nutrients = {
        1008: "energy_kcal",
        1003: "protein_g",
        1005: "carbs_g",
        1004: "fat_g",
        1079: "fibre_g",
    }
    # The USDA nutrient file is ~1.8 GB. Read it in chunks so cleaning does
    # not require loading the entire raw table into memory.
    food_ids = set(foods["fdc_id"].astype("int64"))
    chunks = []
    for fn_chunk in pd.read_csv(
        f"{RAW_DIR}/food_nutrient.csv",
        usecols=["fdc_id", "nutrient_id", "amount"],
        chunksize=500_000,
    ):
        fn_chunk = fn_chunk[
            fn_chunk["fdc_id"].isin(food_ids)
            & fn_chunk["nutrient_id"].isin(target_nutrients.keys())
        ]
        if not fn_chunk.empty:
            chunks.append(fn_chunk)
    fn = pd.concat(chunks, ignore_index=True)
    fn["nutrient_name"] = fn["nutrient_id"].map(target_nutrients)

    pivoted = fn.pivot_table(
        index="fdc_id", columns="nutrient_name", values="amount", aggfunc="first"
    ).reset_index()
    df = foods.merge(pivoted, on="fdc_id", how="inner")

    df["food_id"] = "USDA_" + df["fdc_id"].astype(str)
    df["food_name"] = df["description"]
    df["food_category"] = df["food_category"].fillna("Miscellaneous")
    df["source"] = "USDA"

    cols = ["energy_kcal", "protein_g", "carbs_g", "fat_g", "fibre_g"]
    return df[["food_id", "food_name", "food_category", "source"] + cols]


# ==========================================
# 3. PROCESS ANFOOD 2.0 (.XLSX MULTI-BLOCK)
# ==========================================
def process_anfood():
    group_map = {
        "01": "Cereals",
        "02": "Starchy Roots & Tubers",
        "03": "Legumes",
        "04": "Nuts & Seeds",
        "05": "Vegetables",
        "06": "Fruits",
        "07": "Meat & Eggs",
        "08": "Meat & Eggs",
        "09": "Fish & Seafood",
        "10": "Dairy",
        "11": "Herbs & Spices",
        "12": "Miscellaneous",
    }
    records = []
    current_headers = None

    # Read all food-group sheets. AnFooD stores one food group per sheet,
    # rather than a single sheet named "AnFooD2.0".
    xl = pd.ExcelFile(f"{RAW_DIR}/AnFooD2.0.xlsx")
    target_sheets = [s for s in xl.sheet_names if re.match(r"^(0[1-9]|1[0-2]) ", s)]

    for target_sheet in target_sheets:
        raw_df = pd.read_excel(xl, sheet_name=target_sheet, header=None)
        current_headers = None
        for _, row in raw_df.iterrows():
            row_vals = [str(x).strip() if pd.notna(x) else "" for x in row.tolist()]
            if not any(row_vals):
                continue
            first_cell = row_vals[0]

            if first_cell == "Food Item ID":
                current_headers = row_vals
                continue

            if current_headers and re.match(r"^(0[1-9]|1[0-2])\d{5}$", first_cell):
                row_dict = dict(zip(current_headers, row_vals))

                def get_first_valid(keys):
                    for k in keys:
                        if k in row_dict:
                            val = clean_numeric(row_dict[k])
                            if not np.isnan(val):
                                return val
                    return np.nan

                name = row_dict.get("Foodname in English") or row_dict.get(
                    "Food name in English", ""
                )
                if not name:
                    continue

                records.append(
                    {
                        "food_id": "FAO_" + first_cell,
                        "food_name": name,
                        "food_category": group_map.get(first_cell[:2], "Miscellaneous"),
                        "source": "AnFooD",
                        "energy_kcal": get_first_valid(["ENERC(kcal) (original)", "ENERA(kcal)"]),
                        "protein_g": get_first_valid(["PROTCNT(g)", "PROTCNP(g)", "PROT-(g)"]),
                        "carbs_g": get_first_valid(["CHOAVLDF(g)", "CHOAVL(g)", "CHOCDF(g)", "CHO-(g)"]),
                        "fat_g": get_first_valid(["FAT(g)", "FATCE(g)", "FAT-(g)"]),
                        "fibre_g": get_first_valid(["FIBTG(g)", "FIB-(g)", "FIBC(g)", "NSP(g)"]),
                    }
                )

    return pd.DataFrame(records)


# ==========================================
# 4. MERGE, CLEAN & EXPORT
# ==========================================
if __name__ == "__main__":
    print("Processing Sri Lankan FCT...")
    sl_df = process_sri_lankan()
    print(f"  -> Loaded {len(sl_df)} Sri Lankan rows")

    print("Processing USDA FoodData Central...")
    usda_df = process_usda()
    print(f"  -> Loaded {len(usda_df)} USDA rows")

    print("Processing AnFooD 2.0...")
    fao_df = process_anfood()
    print(f"  -> Loaded {len(fao_df)} AnFooD rows")

    merged = pd.concat([sl_df, usda_df, fao_df], ignore_index=True)

    # Normalize text fields and enforce a consistent numeric schema.
    merged["food_name"] = merged["food_name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    merged["food_category"] = merged["food_category"].fillna("Miscellaneous").astype(str).str.strip()
    for c in ["energy_kcal", "protein_g", "carbs_g", "fat_g", "fibre_g"]:
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
        merged.loc[merged[c] < 0, c] = np.nan

    # Keep rows with core macros
    merged = merged.dropna(subset=["protein_g", "fat_g"]).copy()

    # Calculate energy_kcal using Atwater factors only where missing
    missing_kcal = merged["energy_kcal"].isna() & merged["carbs_g"].notna()
    merged.loc[missing_kcal, "energy_kcal"] = (
        merged.loc[missing_kcal, "protein_g"] * 4
        + merged.loc[missing_kcal, "carbs_g"] * 4
        + merged.loc[missing_kcal, "fat_g"] * 9
    ).round(1)

    merged = merged.dropna(subset=["energy_kcal", "carbs_g"])
    merged = merged.drop_duplicates(subset=["food_name", "source"])

    # Final integrity checks before writing the combined dataset.
    merged = merged.drop_duplicates(subset=["food_id"])
    assert merged["food_id"].notna().all()
    assert merged["food_name"].str.len().gt(0).all()
    assert merged["source"].isin(["Sri_Lankan_DB", "USDA", "AnFooD"]).all()

    merged.to_csv(OUT_PATH, index=False)
    print(f"\nSuccess! Saved {len(merged)} cleaned food records to {OUT_PATH}")
    print("\nBreakdown by Source:")
    print(merged["source"].value_counts())
