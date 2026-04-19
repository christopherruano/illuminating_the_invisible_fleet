"""
PSMA (Port State Measures Agreement) parties with ratification/accession dates.

Sources:
  1. FAO Depositary PDF (Dec 2019):
     https://www.fao.org/fileadmin/user_upload/legal/docs/037s-e.pdf
     -- Exact day-level dates for all 64 parties as of Dec 2019
  2. FAO PSMA news articles:
     https://www.fao.org/port-state-measures/news-events/
     -- Nigeria (Oct 2022), Comoros/PNG (Mar 2024), China (Mar 2025),
        Tanzania/Tuvalu (Jun 2025), Ecuador/Fiji/VietNam (Feb 2019)
  3. Science Advances paper (2025):
     PMC12412647 / doi:10.1126/sciadv.ads1592
     -- Post-2021 parties: Morocco, Angola, Eritrea, Nigeria (2022),
        Timor-Leste, Mexico (2023), Comoros, PNG, Marshall Is. (2024),
        Saudi Arabia, Ukraine, China, Tanzania (2025)
  4. SeafoodSource: Russia ratification Dec 8, 2020
  5. FAO current parties page (85 parties as of mid-2025):
     https://www.fao.org/port-state-measures/background/parties-psma/en/

Date precision:
  - date_exact=True  -> day-level from FAO depositary document
  - date_exact=False -> year or year-month only (from news/papers)

Note: Brazil and Samoa signed the agreement (2009) but have NOT ratified.
      Russian Federation signed (2010) and ratified Dec 2020.
      Angola and Benin signed (2009/2010) and ratified later (~2022/~2020).
"""

# Each entry: (country_name, iso3, deposit_date, action_type, date_exact)
# deposit_date: YYYY-MM-DD where known, YYYY-MM or YYYY where approximate
# action_type: ratification | accession | acceptance | approval
PSMA_PARTIES = [
    # ── Pre-panel (before 2017-01) ──────────────────────────────────────────
    ("Myanmar",                          "MMR", "2010-11-22", "accession",     True),
    ("Sri Lanka",                        "LKA", "2011-01-20", "accession",     True),
    ("European Union",                   "EU",  "2011-07-07", "approval",      True),
    ("Norway",                           "NOR", "2011-07-20", "ratification",  True),
    ("Chile",                            "CHL", "2012-08-28", "ratification",  True),
    ("Uruguay",                          "URY", "2013-02-28", "ratification",  True),
    ("Seychelles",                       "SYC", "2013-06-19", "accession",     True),
    ("Oman",                             "OMN", "2013-08-01", "accession",     True),
    ("Gabon",                            "GAB", "2013-11-15", "acceptance",    True),
    ("New Zealand",                      "NZL", "2014-02-21", "ratification",  True),
    ("Mozambique",                       "MOZ", "2014-08-19", "ratification",  True),
    ("Iceland",                          "ISL", "2015-06-16", "ratification",  True),
    ("Australia",                        "AUS", "2015-07-20", "ratification",  True),
    ("Mauritius",                        "MUS", "2015-08-31", "accession",     True),
    ("Somalia",                          "SOM", "2015-11-09", "accession",     True),
    ("Palau",                            "PLW", "2015-11-30", "accession",     True),
    ("Costa Rica",                       "CRI", "2015-12-04", "accession",     True),
    ("Saint Kitts and Nevis",            "KNA", "2015-12-09", "accession",     True),
    ("Republic of Korea",                "KOR", "2016-01-14", "accession",     True),
    ("Barbados",                         "BRB", "2016-02-02", "accession",     True),
    ("South Africa",                     "ZAF", "2016-02-16", "accession",     True),
    ("United States of America",         "USA", "2016-02-26", "ratification",  True),
    ("Guyana",                           "GUY", "2016-03-07", "accession",     True),
    ("Cuba",                             "CUB", "2016-03-25", "accession",     True),
    ("Dominica",                         "DMA", "2016-05-06", "accession",     True),
    ("Thailand",                         "THA", "2016-05-06", "accession",     True),
    ("Tonga",                            "TON", "2016-05-06", "accession",     True),
    ("Vanuatu",                          "VUT", "2016-05-06", "accession",     True),
    ("Sudan",                            "SDN", "2016-05-12", "accession",     True),
    ("Guinea",                           "GIN", "2016-06-03", "accession",     True),
    ("Grenada",                          "GRD", "2016-06-17", "accession",     True),
    ("Cabo Verde",                       "CPV", "2016-06-23", "accession",     True),
    ("Indonesia",                        "IDN", "2016-06-23", "ratification",  True),
    ("Saint Vincent and the Grenadines", "VCT", "2016-06-23", "accession",     True),
    ("France",                           "FRA", "2016-07-11", "approval",      True),
    ("Gambia",                           "GMB", "2016-07-29", "accession",     True),
    ("Bahamas",                          "BHS", "2016-10-07", "accession",     True),
    ("Panama",                           "PAN", "2016-11-21", "accession",     True),
    ("Sao Tome and Principe",            "STP", "2016-11-22", "accession",     True),
    ("Ghana",                            "GHA", "2016-11-29", "ratification",  True),
    ("Togo",                             "TGO", "2016-12-02", "accession",     True),

    # ── In-panel (2017-01 onward) ───────────────────────────────────────────
    # 2017
    ("Mauritania",                       "MRT", "2017-01-23", "accession",     True),
    ("Maldives",                         "MDV", "2017-03-16", "accession",     True),
    ("Senegal",                          "SEN", "2017-03-23", "accession",     True),
    ("Madagascar",                       "MDG", "2017-03-27", "accession",     True),
    ("Albania",                          "ALB", "2017-04-07", "accession",     True),
    ("Montenegro",                       "MNE", "2017-05-17", "accession",     True),
    ("Japan",                            "JPN", "2017-05-19", "accession",     True),
    ("Namibia",                          "NAM", "2017-07-18", "accession",     True),
    ("Kenya",                            "KEN", "2017-08-23", "ratification",  True),
    ("Peru",                             "PER", "2017-09-27", "ratification",  True),
    ("Djibouti",                         "DJI", "2017-11-27", "accession",     True),
    ("Denmark",                          "DNK", "2017-11-28", "accession",     True),
    # 2018
    ("Turkey",                           "TUR", "2018-03-30", "ratification",  True),
    ("Philippines",                      "PHL", "2018-04-26", "accession",     True),
    ("Sierra Leone",                     "SLE", "2018-09-17", "ratification",  True),
    ("Libya",                            "LBY", "2018-11-05", "accession",     True),
    # 2019
    ("Viet Nam",                         "VNM", "2019-01-03", "accession",     True),
    ("Ecuador",                          "ECU", "2019-02-05", "accession",     True),
    ("Fiji",                             "FJI", "2019-02-13", "accession",     True),
    ("Liberia",                          "LBR", "2019-05-21", "accession",     True),
    ("Canada",                           "CAN", "2019-06-20", "acceptance",    True),
    ("Cote d'Ivoire",                    "CIV", "2019-10-23", "accession",     True),
    ("Cambodia",                         "KHM", "2019-12-06", "accession",     True),
    # 2020 (approximate dates — exact day unknown)
    ("Benin",                            "BEN", "2020",       "ratification",  False),
    ("Bangladesh",                       "BGD", "2020",       "accession",     False),
    ("United Kingdom",                   "GBR", "2020",       "accession",     False),
    ("Russian Federation",               "RUS", "2020-12-08", "ratification",  True),
    # 2021 (approximate)
    ("Nicaragua",                        "NIC", "2021",       "accession",     False),
    ("Trinidad and Tobago",              "TTO", "2021",       "accession",     False),
    ("Equatorial Guinea",                "GNQ", "2021",       "accession",     False),
    # 2022
    ("Angola",                           "AGO", "2022",       "ratification",  False),
    ("Morocco",                          "MAR", "2022",       "accession",     False),
    ("Nigeria",                          "NGA", "2022-10-10", "accession",     True),
    ("Eritrea",                          "ERI", "2022-11",    "accession",     False),
    # 2023
    ("Timor-Leste",                      "TLS", "2023",       "accession",     False),
    ("Mexico",                           "MEX", "2023",       "accession",     False),
    # 2024
    ("Comoros",                          "COM", "2024-03-01", "ratification",  True),
    ("Papua New Guinea",                 "PNG", "2024-03-07", "accession",     True),
    ("Marshall Islands",                 "MHL", "2024-07",    "accession",     False),
    # 2025
    ("Saudi Arabia",                     "SAU", "2025",       "accession",     False),
    ("Ukraine",                          "UKR", "2025",       "accession",     False),
    ("China",                            "CHN", "2025-03-17", "accession",     True),
    ("Tanzania",                         "TZA", "2025-06-30", "accession",     True),
    ("Tuvalu",                           "TUV", "2025-06-30", "accession",     True),
]

# Signatories that have NOT ratified (as of mid-2025)
PSMA_SIGNATORIES_NOT_RATIFIED = [
    ("Brazil",  "BRA", "2009-11-22", "signed"),
    ("Samoa",   "WSM", "2009-11-22", "signed"),
]


def to_dataframe():
    """Return PSMA parties as a pandas DataFrame with parsed dates."""
    import pandas as pd
    import re

    rows = []
    for name, iso3, date_str, action, exact in PSMA_PARTIES:
        # Parse date to at least year-month precision
        if re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            dt = pd.Timestamp(date_str)
            year = dt.year
            month = dt.month
        elif re.match(r"^\d{4}-\d{2}$", date_str):
            dt = pd.Timestamp(date_str + "-15")  # mid-month placeholder
            year = int(date_str[:4])
            month = int(date_str[5:7])
        else:  # year only
            dt = pd.Timestamp(date_str + "-07-01")  # mid-year placeholder
            year = int(date_str)
            month = None

        in_panel = year >= 2017
        rows.append({
            "country": name,
            "iso3": iso3,
            "date_raw": date_str,
            "date": dt,
            "year": year,
            "month": month,
            "action": action,
            "date_exact": exact,
            "in_panel_2017_2025": in_panel,
        })

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


if __name__ == "__main__":
    df = to_dataframe()
    print(f"Total PSMA parties: {len(df)}")
    print(f"  In panel window (2017+): {df.in_panel_2017_2025.sum()}")
    print(f"  Exact dates: {df.date_exact.sum()}")
    print(f"  Approximate dates: {(~df.date_exact).sum()}")
    print()
    print("=== IN-PANEL PARTIES (2017+) ===")
    panel = df[df.in_panel_2017_2025].copy()
    for _, row in panel.iterrows():
        approx = " ~" if not row.date_exact else "  "
        print(f"  {approx}{row.date_raw:<12} {row.iso3}  {row.country:<35} {row.action}")
