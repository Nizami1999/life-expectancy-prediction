"""Build data/official_data.csv from WHO, World Bank and UNDP figures.

Run from the project folder (needs an internet connection):

    python -m src.data

The finished file is saved in the repository, so this is only needed to update it.
"""

import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
COUNTRIES_PATH = DATA_DIR / "countries.csv"
DATA_PATH = DATA_DIR / "official_data.csv"
YEARS = range(2000, 2024)

WHO_URL = "https://ghoapi.azureedge.net/api/{code}?$filter="
WORLD_BANK_URL = (
    "https://api.worldbank.org/v2/country/all/indicator/{code}"
    f"?date={YEARS[0]}:{YEARS[-1]}&format=json&per_page=20000"
)
UNDP_URL = (
    "https://hdr.undp.org/sites/default/files/2025_HDR/"
    "HDR25_Composite_indices_complete_time_series.csv"
)

# Column name: (WHO indicator, age group or None)
WHO = {
    "Life expectancy": ("WHOSIS_000001", None),
    "Adult mortality": ("WHOSIS_000004", None),
    "Alcohol": ("SA_0000001688", None),
    "Obesity": ("NCD_BMI_30A", "AGEGROUP_YEARS18-PLUS"),
    "Thinness": ("NCD_BMI_MINUS2C", "AGEGROUP_YEARS05-19"),
}
WORLD_BANK = {
    "Under-five mortality": "SH.DYN.MORT",
    "HIV": "SH.DYN.AIDS.ZS",
    "Hepatitis B": "SH.IMM.HEPB",
    "Measles": "SH.IMM.MEAS",
    "Diphtheria": "SH.IMM.IDPT",
    "Health spending": "SH.XPD.CHEX.GD.ZS",
    "Government health spending": "SH.XPD.GHED.GE.ZS",
    "GDP": "NY.GDP.PCAP.PP.KD",
    "Population": "SP.POP.TOTL",
    "Drinking water": "SH.H2O.BASW.ZS",
    "Sanitation": "SH.STA.BASS.ZS",
    "Tuberculosis": "SH.TBS.INCD",
    "Anaemia": "SH.ANM.ALLW.ZS",
    "Fertility": "SP.DYN.TFRT.IN",
    "Teenage births": "SP.ADO.TFRT",
    "Internet": "IT.NET.USER.ZS",
}
UNDP = {"Expected schooling": "eys", "Average schooling": "mys"}


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def to_column(rows, name):
    """Turn (ISO3, year, value) rows into a column, and refuse duplicates."""
    table = pd.DataFrame(rows, columns=["ISO3", "Year", name]).dropna()
    return table.astype({"Year": int}).set_index(["ISO3", "Year"], verify_integrity=True)[name]


def from_who(name):
    code, age = WHO[name]
    query = "Dim1 eq 'SEX_BTSX' and SpatialDimType eq 'COUNTRY'" + (f" and Dim2 eq '{age}'" if age else "")
    rows = json.loads(download(WHO_URL.format(code=code) + quote(query)))["value"]
    return to_column([(r["SpatialDim"], r["TimeDim"], r["NumericValue"]) for r in rows], name)


def from_world_bank(name):
    info, rows = json.loads(download(WORLD_BANK_URL.format(code=WORLD_BANK[name])))
    if info["pages"] != 1:
        raise RuntimeError(f"{name}: the World Bank answer was not complete")
    return to_column([(r["countryiso3code"], r["date"], r["value"]) for r in rows if r["countryiso3code"]], name)


def from_undp():
    table = pd.read_csv(io.BytesIO(download(UNDP_URL)), encoding="latin-1").set_index("iso3")
    return [
        to_column([(iso, year, table.at[iso, f"{code}_{year}"]) for iso in table.index for year in YEARS], name)
        for name, code in UNDP.items()
    ]


def build():
    countries = pd.read_csv(COUNTRIES_PATH)
    index = pd.MultiIndex.from_product([countries["ISO3"], YEARS], names=["ISO3", "Year"])
    with ThreadPoolExecutor(6) as pool:
        columns = [*pool.map(from_who, WHO), *pool.map(from_world_bank, WORLD_BANK)]
    values = pd.concat([column.reindex(index) for column in columns + from_undp()], axis=1).round(4)
    return countries.merge(values.reset_index(), on="ISO3", validate="one_to_many")


if __name__ == "__main__":
    data = build()
    data.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(data)} rows for {data['Country'].nunique()} countries")
    print("Share of missing values:")
    print(data.isna().mean().sort_values(ascending=False).map("{:.1%}".format).to_string())
