#!/usr/bin/env python3
"""
build_iuu_species_map.py
========================
Builds a structured EEZ→IUU species mapping grounded in academic literature,
validated against Sea Around Us (SAU) taxon names for joinability with price data.

Each EEZ gets up to 3 ranked species (primary, secondary, tertiary) reflecting
the most commonly documented IUU-targeted taxa in that jurisdiction.

Output: prices/eez_iuu_species.parquet
  Columns: sau_eez_id, country_name, taxon_name, taxon_rank,
           iuu_type, confidence, source, region

Sources:
  - Agnew et al. (2009) "Estimating the worldwide extent of illegal fishing"
  - Pramod et al. (2014) "Estimates of illegal and unreported fish..."
  - Belhabib et al. (2019) "Trends in IUU fishing in West Africa"
  - Pauly & Zeller (2016) "Catch reconstructions reveal that global..."
  - Petrossian (2015) "Factors affecting IUU fishing patterns"
  - Tickler et al. (2018) "Far from home: DWF fleet expansion"
  - MRAG (2005) "Review of impacts of IUU fishing on developing countries"
  - FAO (2020) "The State of World Fisheries and Aquaculture"
  - Sumaila et al. (2020) "Illicit trade in marine fish catch..."
  - EJF (2020) "Stolen at sea" (Ghana focus)
  - Daniels et al. (2016) "W. Africa IUU fishing"
  - Doumbouya et al. (2017) "Assessing IUU fishing in W. African EEZs"
  - Le Gallic & Cox (2006) "IUU fishing: an analysis of EU context"
  - Antonova (2016) "Eel trafficking"
  - CCAMLR reports on toothfish IUU
  - IOTC & WCPFC compliance reports
  - Mallory (2013) "China's distant water fishing industry"
  - SPC/FFA reports on Pacific tuna IUU

Usage:
    python3 src/build_iuu_species_map.py
    python3 src/build_iuu_species_map.py --dry-run
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SAU_PATH = Path("prices/sau_exvessel_prices.parquet")
OUT_PATH = Path("prices/eez_iuu_species.parquet")
DIST_01DEG_PATH = Path("species_distributions/iuu_species_distributions_01deg.parquet")
EEZ_LOOKUP_PATH = Path("eezs/cell_eez_lookup.parquet")
EEZ_GPKG_PATH = Path("eezs/eez_v12.gpkg")

# ---------------------------------------------------------------------------
# Literature-derived IUU species mapping
# ---------------------------------------------------------------------------
# Each entry: sau_eez_id -> list of (taxon_name, iuu_type, confidence, source)
# taxon_rank is assigned by list order (1=primary, 2=secondary, 3=tertiary)
#
# Taxon names target SAU taxonomy. If exact species unavailable for an EEZ,
# the validation step will fall back to genus or family level.
#
# iuu_type categories:
#   DWF            = distant-water fleet incursion
#   domestic       = domestic unreported/illegal catch
#   transshipment  = at-sea transshipment facilitating unreported catch
#   destructive_gear = bottom trawl in prohibited zones, dynamite, cyanide
#   closed_area    = fishing in closed/protected areas
#   unreported     = systematic underreporting of catch
# ---------------------------------------------------------------------------

# fmt: off

# ── Region assignments ──────────────────────────────────────────────────────
REGION_MAP = {
    # West Africa
    686: "West Africa", 270: "West Africa", 324: "West Africa",
    624: "West Africa", 694: "West Africa", 430: "West Africa",
    384: "West Africa", 288: "West Africa", 768: "West Africa",
    204: "West Africa", 566: "West Africa", 120: "West Africa",
    226: "West Africa", 266: "West Africa", 178: "West Africa",
    180: "West Africa", 24: "West Africa", 478: "West Africa",
    132: "West Africa", 678: "West Africa", 516: "West Africa",
    736: "West Africa", 111: "West Africa", 262: "West Africa",
    723: "West Africa",  # Canary Islands - DWF staging

    # East Africa / Indian Ocean
    706: "East Africa", 404: "East Africa", 834: "East Africa",
    508: "East Africa", 450: "East Africa", 174: "East Africa",
    175: "East Africa", 690: "East Africa", 480: "East Africa",
    638: "East Africa", 251: "East Africa", 252: "East Africa",
    86: "East Africa",   # Chagos
    462: "East Africa",  # Maldives
    144: "East Africa",  # Sri Lanka
    357: "East Africa",  # Andaman

    # South Asia / Southeast Asia
    356: "SE Asia", 50: "SE Asia", 104: "SE Asia",
    956: "SE Asia", 957: "SE Asia", 116: "SE Asia",
    704: "SE Asia", 608: "SE Asia", 361: "SE Asia",
    937: "SE Asia", 938: "SE Asia", 459: "SE Asia",
    460: "SE Asia", 461: "SE Asia", 463: "SE Asia",
    96: "SE Asia", 702: "SE Asia", 626: "SE Asia",
    586: "SE Asia",  # Pakistan

    # Middle East / Gulf
    48: "Middle East", 414: "Middle East", 634: "Middle East",
    784: "Middle East", 968: "Middle East", 512: "Middle East",
    911: "Middle East", 922: "Middle East", 923: "Middle East",
    684: "Middle East", 683: "Middle East", 368: "Middle East",
    400: "Middle East", 422: "Middle East", 760: "Middle East",
    274: "Middle East", 939: "Middle East", 940: "Middle East",
    916: "Middle East", 917: "Middle East", 977: "Middle East",

    # South America
    604: "South America", 218: "South America", 219: "South America",
    152: "South America", 153: "South America", 154: "South America",
    155: "South America", 32: "South America", 76: "South America",
    77: "South America", 969: "South America", 970: "South America",
    858: "South America", 862: "South America", 328: "South America",
    740: "South America", 254: "South America",

    # Central America / Caribbean
    84: "Caribbean", 188: "Caribbean",
    929: "Caribbean", 930: "Caribbean",
    951: "Caribbean", 952: "Caribbean",
    920: "Caribbean", 921: "Caribbean",
    949: "Caribbean", 950: "Caribbean",
    935: "Caribbean", 936: "Caribbean",
    222: "Caribbean", 192: "Caribbean",
    332: "Caribbean", 214: "Caribbean",
    388: "Caribbean", 44: "Caribbean",
    780: "Caribbean", 52: "Caribbean",
    308: "Caribbean", 670: "Caribbean",
    662: "Caribbean", 212: "Caribbean",
    659: "Caribbean", 28: "Caribbean",
    500: "Caribbean", 660: "Caribbean",
    630: "Caribbean", 850: "Caribbean",
    92: "Caribbean", 136: "Caribbean",
    796: "Caribbean", 312: "Caribbean",
    474: "Caribbean", 904: "Caribbean",
    905: "Caribbean", 906: "Caribbean",
    907: "Caribbean", 908: "Caribbean",
    909: "Caribbean", 967: "Caribbean",
    60: "Caribbean",   # Bermuda
    944: "Caribbean", 945: "Caribbean",  # Mexico

    # Pacific Islands
    598: "Pacific Islands", 90: "Pacific Islands",
    548: "Pacific Islands", 242: "Pacific Islands",
    776: "Pacific Islands", 882: "Pacific Islands",
    520: "Pacific Islands", 798: "Pacific Islands",
    583: "Pacific Islands", 584: "Pacific Islands",
    585: "Pacific Islands", 16: "Pacific Islands",
    184: "Pacific Islands", 570: "Pacific Islands",
    772: "Pacific Islands", 258: "Pacific Islands",
    540: "Pacific Islands", 876: "Pacific Islands",
    941: "Pacific Islands", 942: "Pacific Islands",
    943: "Pacific Islands",  # Kiribati
    580: "Pacific Islands",  # N. Marianas
    316: "Pacific Islands",  # Guam
    488: "Pacific Islands",  # Hawaii NW
    842: "Pacific Islands",  # Hawaii main
    844: "Pacific Islands",  # Palmyra
    845: "Pacific Islands",  # Jarvis
    846: "Pacific Islands",  # Howland/Baker
    396: "Pacific Islands",  # Johnston
    872: "Pacific Islands",  # Wake

    # Europe
    826: "Europe", 830: "Europe",  # UK, Channel
    372: "Europe",  # Ireland
    352: "Europe",  # Iceland
    578: "Europe", 579: "Europe", 744: "Europe", 74: "Europe",  # Norway, Jan Mayen, Svalbard, Bouvet
    234: "Europe",  # Faeroe
    304: "Europe",  # Greenland
    277: "Europe", 278: "Europe",  # Germany
    528: "Europe",  # Netherlands
    56: "Europe",   # Belgium
    919: "Europe", 918: "Europe", 899: "Europe",  # France
    666: "Europe",  # St Pierre & Miquelon
    620: "Europe", 621: "Europe", 622: "Europe",  # Portugal
    962: "Europe", 963: "Europe", 903: "Europe",  # Spain
    380: "Europe", 901: "Europe", 902: "Europe",  # Italy
    300: "Europe", 900: "Europe",  # Greece
    470: "Europe",  # Malta
    198: "Europe", 197: "Europe",  # Cyprus
    191: "Europe",  # Croatia
    705: "Europe",  # Slovenia
    70: "Europe",   # Bosnia
    891: "Europe",  # Montenegro
    8: "Europe",    # Albania
    642: "Europe",  # Romania
    100: "Europe",  # Bulgaria
    793: "Europe", 794: "Europe", 966: "Europe",  # Turkey
    804: "Europe",  # Ukraine
    268: "Europe",  # Georgia
    645: "Europe", 647: "Europe", 648: "Europe", 649: "Europe",
    912: "Europe", 913: "Europe",  # Russia
    233: "Europe",  # Estonia
    428: "Europe",  # Latvia
    440: "Europe",  # Lithuania
    616: "Europe",  # Poland
    914: "Europe", 915: "Europe",  # Sweden
    246: "Europe",  # Finland
    931: "Europe", 932: "Europe",  # Denmark
    788: "Europe",  # Tunisia
    12: "Europe",   # Algeria
    434: "Europe",  # Libya
    946: "Europe", 947: "Europe", 948: "Europe",  # Morocco

    # East Asia
    156: "East Asia", 157: "East Asia",  # China, Taiwan
    410: "East Asia",  # S. Korea
    973: "East Asia", 974: "East Asia",  # N. Korea
    390: "East Asia", 393: "East Asia", 971: "East Asia",  # Japan
    344: "East Asia",  # Hong Kong

    # Oceania
    36: "Oceania", 37: "Oceania", 38: "Oceania",  # Australia
    162: "Oceania", 166: "Oceania",  # Christmas, Cocos
    574: "Oceania",  # Norfolk
    334: "Oceania",  # Heard/McDonald
    554: "Oceania", 555: "Oceania",  # NZ, Kermadec
    612: "Oceania",  # Pitcairn

    # Sub-Antarctic / Remote
    238: "Sub-Antarctic", 239: "Sub-Antarctic",  # Falklands, S Georgia
    910: "Sub-Antarctic",  # S Orkney
    711: "Sub-Antarctic",  # Prince Edward
    895: "Sub-Antarctic", 896: "Sub-Antarctic", 897: "Sub-Antarctic",  # French sub-Antarctic
    654: "Sub-Antarctic",  # St Helena
    855: "Sub-Antarctic",  # Ascension
    856: "Sub-Antarctic",  # Tristan da Cunha
    898: "Sub-Antarctic",  # Clipperton
    972: "Sub-Antarctic",  # Glorieuse

    # North America
    848: "North America", 851: "North America", 852: "North America",  # USA
    958: "North America", 959: "North America",  # USA Alaska
    924: "North America", 925: "North America", 926: "North America",  # Canada

    # South Africa
    953: "South Africa", 954: "South Africa",

    # South America (extras)
    927: "South America", 928: "South America",  # Colombia

    # Middle East (extras)
    933: "Middle East", 934: "Middle East",  # Egypt
}


IUU_MAP = {
    # ═══════════════════════════════════════════════════════════════════════
    # WEST AFRICA
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: Belhabib et al. (2019), Doumbouya et al. (2017),
    # Daniels et al. (2016), EJF (2020), MRAG (2005)

    686: [  # Senegal
        ("Sardinella aurita", "DWF", "high", "Belhabib et al. 2019"),
        ("Octopus vulgaris", "DWF", "high", "Daniels et al. 2016"),
        ("Penaeidae", "DWF", "medium", "Doumbouya et al. 2017"),
    ],
    270: [  # Gambia
        ("Sardinella", "DWF", "high", "Belhabib et al. 2019"),
        ("Pseudotolithus", "DWF", "medium", "Daniels et al. 2016"),
        ("Penaeidae", "DWF", "medium", "Doumbouya et al. 2017"),
    ],
    324: [  # Guinea
        ("Sardinella aurita", "DWF", "high", "Belhabib et al. 2019"),
        ("Pseudotolithus", "DWF", "high", "Doumbouya et al. 2017"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    624: [  # Guinea-Bissau
        ("Sardinella", "DWF", "high", "Belhabib et al. 2019"),
        ("Penaeidae", "DWF", "high", "Doumbouya et al. 2017"),
        ("Octopus vulgaris", "DWF", "medium", "Daniels et al. 2016"),
    ],
    694: [  # Sierra Leone
        ("Sardinella", "DWF", "high", "Belhabib et al. 2019"),
        ("Sciaenidae", "DWF", "medium", "Daniels et al. 2016"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    430: [  # Liberia
        ("Sardinella", "DWF", "high", "Belhabib et al. 2019"),
        ("Pseudotolithus", "DWF", "medium", "Daniels et al. 2016"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    384: [  # Cote d'Ivoire
        ("Sardinella aurita", "DWF", "high", "Belhabib et al. 2019"),
        ("Thunnus albacares", "DWF", "medium", "Daniels et al. 2016"),
        ("Penaeidae", "DWF", "medium", "Doumbouya et al. 2017"),
    ],
    288: [  # Ghana
        ("Sardinella aurita", "DWF", "high", "EJF 2020"),
        ("Engraulis encrasicolus", "domestic", "high", "EJF 2020"),
        ("Thunnus albacares", "DWF", "medium", "Daniels et al. 2016"),
    ],
    768: [  # Togo
        ("Sardinella", "DWF", "high", "Belhabib et al. 2019"),
        ("Sciaenidae", "DWF", "medium", "Daniels et al. 2016"),
    ],
    204: [  # Benin
        ("Sardinella", "DWF", "high", "Belhabib et al. 2019"),
        ("Sciaenidae", "DWF", "medium", "Daniels et al. 2016"),
    ],
    566: [  # Nigeria
        ("Sardinella", "DWF", "high", "Belhabib et al. 2019"),
        ("Penaeidae", "DWF", "high", "Pramod et al. 2014"),
        ("Pseudotolithus", "domestic", "medium", "Daniels et al. 2016"),
    ],
    120: [  # Cameroon
        ("Sardinella", "DWF", "medium", "Belhabib et al. 2019"),
        ("Penaeidae", "DWF", "medium", "Doumbouya et al. 2017"),
    ],
    226: [  # Equatorial Guinea
        ("Thunnus albacares", "DWF", "medium", "Pramod et al. 2014"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    266: [  # Gabon
        ("Thunnus albacares", "DWF", "medium", "Pramod et al. 2014"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    178: [  # Congo R.
        ("Sardinella", "DWF", "medium", "Belhabib et al. 2019"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    180: [  # Congo (ex-Zaire)
        ("Sardinella", "DWF", "medium", "Belhabib et al. 2019"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    24: [  # Angola
        ("Sardinella", "DWF", "high", "Belhabib et al. 2019"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
        ("Thunnus albacares", "DWF", "medium", "Pramod et al. 2014"),
    ],
    478: [  # Mauritania
        ("Octopus vulgaris", "DWF", "high", "Belhabib et al. 2019"),
        ("Sardinella aurita", "DWF", "high", "Doumbouya et al. 2017"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    132: [  # Cape Verde
        ("Thunnus albacares", "DWF", "medium", "Pramod et al. 2014"),
        ("Katsuwonus pelamis", "DWF", "medium", "MRAG 2005"),
    ],
    678: [  # Sao Tome & Principe
        ("Thunnus albacares", "DWF", "medium", "Pramod et al. 2014"),
    ],
    516: [  # Namibia
        ("Merluccius capensis", "DWF", "high", "Pramod et al. 2014"),
        ("Trachurus capensis", "domestic", "medium", "MRAG 2005"),
    ],
    723: [  # Canary Islands
        ("Thunnus thynnus", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Octopus vulgaris", "DWF", "medium", "Pramod et al. 2014"),
    ],
    736: [  # Sudan
        ("Penaeidae", "domestic", "medium", "MRAG 2005"),
    ],
    111: [  # Eritrea
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    262: [  # Djibouti
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # EAST AFRICA / INDIAN OCEAN
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: MRAG (2005), IOTC compliance reports,
    # Le Manach et al. (2012), Agnew et al. (2009)

    706: [  # Somalia
        ("Thunnus albacares", "DWF", "high", "Agnew et al. 2009"),
        ("Penaeidae", "DWF", "high", "MRAG 2005"),
        ("Elasmobranchii", "DWF", "medium", "Pramod et al. 2014"),
    ],
    404: [  # Kenya
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    834: [  # Tanzania
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
        ("Holothuroidea", "domestic", "medium", "Eriksson et al. 2015"),
    ],
    508: [  # Mozambique
        ("Penaeidae", "DWF", "high", "MRAG 2005"),
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    450: [  # Madagascar
        ("Penaeidae", "DWF", "high", "Le Manach et al. 2012"),
        ("Thunnus albacares", "DWF", "high", "IOTC 2020"),
        ("Holothuroidea", "domestic", "medium", "Eriksson et al. 2015"),
    ],
    174: [  # Comoros
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    175: [  # Mayotte
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    690: [  # Seychelles
        ("Thunnus albacares", "transshipment", "high", "IOTC 2020"),
        ("Katsuwonus pelamis", "transshipment", "high", "Tickler et al. 2018"),
    ],
    480: [  # Mauritius
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
        ("Katsuwonus pelamis", "DWF", "medium", "MRAG 2005"),
    ],
    638: [  # Reunion
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    251: [  # Mozambique Channel Isl.
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    252: [  # Tromelin
        ("Thunnus albacares", "DWF", "low", "IOTC 2020"),
    ],
    86: [  # Chagos
        ("Thunnus albacares", "closed_area", "high", "Tickler et al. 2018"),
        ("Katsuwonus pelamis", "closed_area", "medium", "Tickler et al. 2018"),
    ],
    462: [  # Maldives
        ("Katsuwonus pelamis", "DWF", "medium", "IOTC 2020"),
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    144: [  # Sri Lanka
        ("Thunnus albacares", "domestic", "high", "IOTC 2020"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    357: [  # Andaman & Nicobar
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
        ("Penaeidae", "DWF", "medium", "Pramod et al. 2014"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # SE ASIA / SOUTH ASIA
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: Agnew et al. (2009), Pramod et al. (2014),
    # Petrossian (2015), Mallory (2013)

    356: [  # India (mainland)
        ("Rastrelliger kanagurta", "domestic", "high", "Pramod et al. 2014"),
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Trichiurus lepturus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    50: [  # Bangladesh
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    104: [  # Myanmar
        ("Penaeidae", "DWF", "high", "Pramod et al. 2014"),
        ("Trichiurus lepturus", "DWF", "medium", "Petrossian 2015"),
        ("Rastrelliger kanagurta", "DWF", "medium", "Agnew et al. 2009"),
    ],
    956: [  # Thailand (Andaman)
        ("Penaeidae", "destructive_gear", "high", "Pramod et al. 2014"),
        ("Rastrelliger kanagurta", "domestic", "high", "Petrossian 2015"),
        ("Trichiurus lepturus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    957: [  # Thailand (Gulf)
        ("Penaeidae", "destructive_gear", "high", "Pramod et al. 2014"),
        ("Rastrelliger kanagurta", "domestic", "high", "Petrossian 2015"),
        ("Trichiurus lepturus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    116: [  # Cambodia
        ("Penaeidae", "DWF", "high", "Pramod et al. 2014"),
        ("Rastrelliger kanagurta", "DWF", "medium", "Petrossian 2015"),
    ],
    704: [  # Vietnam
        ("Penaeidae", "DWF", "high", "Pramod et al. 2014"),
        ("Trichiurus lepturus", "domestic", "high", "Petrossian 2015"),
        ("Decapterus", "DWF", "medium", "Mallory 2013"),
    ],
    608: [  # Philippines
        ("Decapterus macrosoma", "DWF", "high", "Pramod et al. 2014"),
        ("Thunnus albacares", "DWF", "high", "Petrossian 2015"),
        ("Penaeidae", "domestic", "medium", "Agnew et al. 2009"),
    ],
    361: [  # Indonesia (Eastern)
        ("Thunnus albacares", "domestic", "high", "Pramod et al. 2014"),
        ("Penaeidae", "DWF", "high", "Petrossian 2015"),
        ("Epinephelus", "destructive_gear", "high", "Pramod et al. 2014"),
    ],
    937: [  # Indonesia (Central)
        ("Thunnus albacares", "domestic", "high", "Pramod et al. 2014"),
        ("Penaeidae", "DWF", "high", "Petrossian 2015"),
        ("Rastrelliger kanagurta", "domestic", "medium", "Pramod et al. 2014"),
    ],
    938: [  # Indonesia (Indian Ocean)
        ("Thunnus albacares", "domestic", "high", "Pramod et al. 2014"),
        ("Penaeidae", "DWF", "high", "Petrossian 2015"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    459: [  # Malaysia (Peninsula West)
        ("Penaeidae", "DWF", "high", "Pramod et al. 2014"),
        ("Rastrelliger kanagurta", "domestic", "medium", "Petrossian 2015"),
        ("Trichiurus lepturus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    460: [  # Malaysia (Peninsula East)
        ("Penaeidae", "DWF", "high", "Pramod et al. 2014"),
        ("Rastrelliger kanagurta", "domestic", "medium", "Petrossian 2015"),
    ],
    461: [  # Malaysia (Sabah)
        ("Penaeidae", "DWF", "high", "Pramod et al. 2014"),
        ("Epinephelus", "destructive_gear", "medium", "Petrossian 2015"),
    ],
    463: [  # Malaysia (Sarawak)
        ("Penaeidae", "DWF", "high", "Pramod et al. 2014"),
        ("Trichiurus lepturus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    96: [  # Brunei
        ("Penaeidae", "DWF", "medium", "Pramod et al. 2014"),
    ],
    702: [  # Singapore
        ("Penaeidae", "transshipment", "medium", "Pramod et al. 2014"),
    ],
    626: [  # Timor Leste
        ("Thunnus albacares", "DWF", "medium", "Pramod et al. 2014"),
        ("Penaeidae", "DWF", "medium", "Pramod et al. 2014"),
    ],
    586: [  # Pakistan
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
        ("Trichiurus lepturus", "domestic", "medium", "Pramod et al. 2014"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # MIDDLE EAST / GULF
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: Pramod et al. (2014), Agnew et al. (2009)

    48: [  # Bahrain
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Epinephelus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    414: [  # Kuwait
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Scomberomorus commerson", "domestic", "medium", "Pramod et al. 2014"),
    ],
    634: [  # Qatar
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Epinephelus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    784: [  # UAE
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Epinephelus", "domestic", "medium", "Pramod et al. 2014"),
        ("Scomberomorus commerson", "domestic", "medium", "Pramod et al. 2014"),
    ],
    968: [  # UAE (Fujairah)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    512: [  # Oman
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    911: [  # Musandam
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    922: [  # Iran (Persian Gulf)
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
        ("Scomberomorus commerson", "domestic", "medium", "Pramod et al. 2014"),
    ],
    923: [  # Iran (Sea of Oman)
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    684: [  # Saudi Arabia (Persian Gulf)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Epinephelus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    683: [  # Saudi Arabia (Red Sea)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    368: [  # Iraq
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    400: [  # Jordan
        ("Penaeidae", "domestic", "low", "Pramod et al. 2014"),
    ],
    422: [  # Lebanon
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    760: [  # Syria
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    274: [  # Gaza
        ("Sardinella aurita", "closed_area", "medium", "Pramod et al. 2014"),
    ],
    939: [  # Israel (Med)
        ("Penaeidae", "domestic", "low", "Pramod et al. 2014"),
    ],
    940: [  # Israel (Red Sea)
        ("Penaeidae", "domestic", "low", "Pramod et al. 2014"),
    ],
    916: [  # Yemen (Red Sea)
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    917: [  # Yemen (Arabian Sea)
        ("Thunnus albacares", "DWF", "high", "IOTC 2020"),
        ("Penaeidae", "DWF", "medium", "MRAG 2005"),
    ],
    977: [  # Yemen (Socotra)
        ("Thunnus albacares", "DWF", "medium", "IOTC 2020"),
    ],
    933: [  # Egypt (Mediterranean)
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    934: [  # Egypt (Red Sea)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Elasmobranchii", "domestic", "medium", "Pramod et al. 2014"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # SOUTH AMERICA
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: Pramod et al. (2014), Sumaila et al. (2020),
    # Tickler et al. (2018), Pauly & Zeller (2016)

    604: [  # Peru
        ("Engraulis ringens", "domestic", "high", "Pramod et al. 2014"),
        ("Dosidicus gigas", "DWF", "high", "Tickler et al. 2018"),
        ("Merluccius gayi peruanus", "domestic", "medium", "Pauly & Zeller 2016"),
    ],
    218: [  # Ecuador (mainland)
        ("Thunnus albacares", "transshipment", "high", "Sumaila et al. 2020"),
        ("Dosidicus gigas", "DWF", "high", "Tickler et al. 2018"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    219: [  # Galapagos
        ("Thunnus albacares", "DWF", "high", "Tickler et al. 2018"),
        ("Dosidicus gigas", "DWF", "high", "Tickler et al. 2018"),
    ],
    152: [  # Chile (mainland)
        ("Trachurus murphyi", "domestic", "high", "Pramod et al. 2014"),
        ("Dosidicus gigas", "DWF", "medium", "Tickler et al. 2018"),
        ("Merluccius gayi gayi", "domestic", "medium", "Pauly & Zeller 2016"),
    ],
    153: [  # Easter Island
        ("Thunnus albacares", "DWF", "medium", "Tickler et al. 2018"),
    ],
    154: [  # Desventuradas
        ("Thunnus albacares", "DWF", "low", "Tickler et al. 2018"),
    ],
    155: [  # Juan Fernandez
        ("Jasus frontalis", "domestic", "medium", "Pauly & Zeller 2016"),
    ],
    32: [  # Argentina
        ("Illex argentinus", "DWF", "high", "Tickler et al. 2018"),
        ("Merluccius hubbsi", "domestic", "high", "Pramod et al. 2014"),
        ("Engraulis anchoita", "domestic", "medium", "Pauly & Zeller 2016"),
    ],
    76: [  # Brazil (mainland)
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
        ("Epinephelus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    77: [  # Trindade
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    969: [  # Fernando de Noronha
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    970: [  # St Paul/Peter Arch.
        ("Thunnus albacares", "DWF", "low", "Sumaila et al. 2020"),
    ],
    858: [  # Uruguay
        ("Illex argentinus", "DWF", "medium", "Tickler et al. 2018"),
        ("Merluccius hubbsi", "domestic", "medium", "Pramod et al. 2014"),
    ],
    862: [  # Venezuela
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Thunnus albacares", "unreported", "medium", "Sumaila et al. 2020"),
    ],
    328: [  # Guyana
        ("Penaeidae", "DWF", "medium", "Pramod et al. 2014"),
    ],
    740: [  # Suriname
        ("Penaeidae", "DWF", "medium", "Pramod et al. 2014"),
    ],
    254: [  # French Guiana
        ("Penaeidae", "DWF", "medium", "Pramod et al. 2014"),
    ],

    927: [  # Colombia (Caribbean)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    928: [  # Colombia (Pacific)
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # CENTRAL AMERICA / CARIBBEAN
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: Agnew et al. (2009), Sumaila et al. (2020)

    84: [  # Belize
        ("Panulirus argus", "domestic", "high", "Agnew et al. 2009"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    929: [  # Costa Rica (Caribbean)
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    930: [  # Costa Rica (Pacific)
        ("Thunnus albacares", "DWF", "high", "Tickler et al. 2018"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    951: [  # Panama (Caribbean)
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    952: [  # Panama (Pacific)
        ("Thunnus albacares", "transshipment", "high", "Sumaila et al. 2020"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    920: [  # Honduras (Pacific)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    921: [  # Honduras (Caribbean)
        ("Panulirus argus", "domestic", "high", "Agnew et al. 2009"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    949: [  # Nicaragua (Caribbean)
        ("Panulirus argus", "domestic", "high", "Agnew et al. 2009"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    950: [  # Nicaragua (Pacific)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    935: [  # Guatemala (Caribbean)
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    936: [  # Guatemala (Pacific)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    222: [  # El Salvador
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    192: [  # Cuba
        ("Panulirus argus", "domestic", "high", "Agnew et al. 2009"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    332: [  # Haiti
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    214: [  # Dominican Republic
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    388: [  # Jamaica
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    44: [  # Bahamas
        ("Panulirus argus", "domestic", "high", "Agnew et al. 2009"),
        ("Epinephelus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    780: [  # Trinidad & Tobago
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    52: [  # Barbados
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    308: [  # Grenada
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    670: [  # St Vincent
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    662: [  # Saint Lucia
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    212: [  # Dominica
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    659: [  # Saint Kitts
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    28: [  # Antigua & Barbuda
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    500: [  # Montserrat
        ("Panulirus argus", "domestic", "low", "Agnew et al. 2009"),
    ],
    660: [  # Anguilla
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    630: [  # Puerto Rico
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    850: [  # US Virgin Islands
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    92: [  # British Virgin Islands
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    136: [  # Cayman Islands
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    796: [  # Turks & Caicos
        ("Panulirus argus", "domestic", "high", "Agnew et al. 2009"),
        ("Strombus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    312: [  # Guadeloupe
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    474: [  # Martinique
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    904: [  # St Barthelemy
        ("Panulirus argus", "domestic", "low", "Agnew et al. 2009"),
    ],
    905: [  # St Martin
        ("Panulirus argus", "domestic", "low", "Agnew et al. 2009"),
    ],
    906: [  # Curacao
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    907: [  # Bonaire
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    908: [  # Saba/Sint Eustatius
        ("Panulirus argus", "domestic", "low", "Agnew et al. 2009"),
    ],
    909: [  # Sint Maarten
        ("Panulirus argus", "domestic", "low", "Agnew et al. 2009"),
    ],
    967: [  # Aruba
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    60: [  # Bermuda
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
    ],
    944: [  # Mexico (Atlantic)
        ("Penaeidae", "domestic", "high", "Pramod et al. 2014"),
        ("Panulirus argus", "domestic", "medium", "Agnew et al. 2009"),
        ("Thunnus albacares", "DWF", "medium", "Sumaila et al. 2020"),
    ],
    945: [  # Mexico (Pacific)
        ("Thunnus albacares", "DWF", "high", "Sumaila et al. 2020"),
        ("Dosidicus gigas", "DWF", "medium", "Tickler et al. 2018"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # PACIFIC ISLANDS
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: SPC/FFA reports, WCPFC compliance reports,
    # Tickler et al. (2018)

    598: [  # Papua New Guinea
        ("Katsuwonus pelamis", "transshipment", "high", "SPC/FFA 2019"),
        ("Thunnus albacares", "transshipment", "high", "SPC/FFA 2019"),
        ("Thunnus obesus", "unreported", "medium", "WCPFC 2020"),
    ],
    90: [  # Solomon Islands
        ("Katsuwonus pelamis", "DWF", "high", "SPC/FFA 2019"),
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
    ],
    548: [  # Vanuatu
        ("Katsuwonus pelamis", "DWF", "medium", "SPC/FFA 2019"),
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
    ],
    242: [  # Fiji
        ("Thunnus albacares", "DWF", "high", "SPC/FFA 2019"),
        ("Katsuwonus pelamis", "DWF", "medium", "SPC/FFA 2019"),
        ("Thunnus alalunga", "DWF", "medium", "WCPFC 2020"),
    ],
    776: [  # Tonga
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
        ("Katsuwonus pelamis", "DWF", "medium", "SPC/FFA 2019"),
    ],
    882: [  # Samoa
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
        ("Katsuwonus pelamis", "DWF", "medium", "SPC/FFA 2019"),
    ],
    16: [  # American Samoa
        ("Thunnus alalunga", "transshipment", "high", "WCPFC 2020"),
        ("Katsuwonus pelamis", "transshipment", "medium", "SPC/FFA 2019"),
    ],
    520: [  # Nauru
        ("Katsuwonus pelamis", "DWF", "medium", "SPC/FFA 2019"),
    ],
    798: [  # Tuvalu
        ("Katsuwonus pelamis", "DWF", "medium", "SPC/FFA 2019"),
    ],
    583: [  # Micronesia
        ("Katsuwonus pelamis", "DWF", "high", "SPC/FFA 2019"),
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
    ],
    584: [  # Marshall Islands
        ("Katsuwonus pelamis", "transshipment", "high", "SPC/FFA 2019"),
        ("Thunnus albacares", "transshipment", "medium", "SPC/FFA 2019"),
    ],
    585: [  # Palau
        ("Thunnus albacares", "DWF", "high", "SPC/FFA 2019"),
        ("Katsuwonus pelamis", "DWF", "medium", "SPC/FFA 2019"),
    ],
    184: [  # Cook Islands
        ("Thunnus alalunga", "DWF", "medium", "SPC/FFA 2019"),
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
    ],
    570: [  # Niue
        ("Thunnus albacares", "DWF", "low", "SPC/FFA 2019"),
    ],
    772: [  # Tokelau
        ("Katsuwonus pelamis", "DWF", "medium", "SPC/FFA 2019"),
    ],
    258: [  # French Polynesia
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
        ("Thunnus alalunga", "DWF", "medium", "WCPFC 2020"),
    ],
    540: [  # New Caledonia
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
    ],
    876: [  # Wallis & Futuna
        ("Thunnus albacares", "DWF", "low", "SPC/FFA 2019"),
    ],
    941: [  # Kiribati (Gilbert)
        ("Katsuwonus pelamis", "DWF", "high", "SPC/FFA 2019"),
        ("Thunnus albacares", "DWF", "medium", "SPC/FFA 2019"),
    ],
    942: [  # Kiribati (Line)
        ("Katsuwonus pelamis", "DWF", "high", "SPC/FFA 2019"),
    ],
    943: [  # Kiribati (Phoenix)
        ("Katsuwonus pelamis", "closed_area", "high", "SPC/FFA 2019"),
    ],
    580: [  # Northern Marianas
        ("Thunnus albacares", "DWF", "medium", "WCPFC 2020"),
    ],
    316: [  # Guam
        ("Thunnus albacares", "DWF", "medium", "WCPFC 2020"),
    ],
    488: [  # Hawaii NW
        ("Thunnus albacares", "closed_area", "medium", "WCPFC 2020"),
    ],
    842: [  # Hawaii main
        ("Thunnus albacares", "DWF", "medium", "WCPFC 2020"),
    ],
    844: [  # Palmyra
        ("Thunnus albacares", "closed_area", "low", "WCPFC 2020"),
    ],
    845: [  # Jarvis
        ("Thunnus albacares", "closed_area", "low", "WCPFC 2020"),
    ],
    846: [  # Howland/Baker
        ("Thunnus albacares", "closed_area", "low", "WCPFC 2020"),
    ],
    396: [  # Johnston Atoll
        ("Thunnus albacares", "closed_area", "low", "WCPFC 2020"),
    ],
    872: [  # Wake Island
        ("Thunnus albacares", "DWF", "low", "WCPFC 2020"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # EUROPE
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: Le Gallic & Cox (2006), Antonova (2016),
    # ICCAT (2020), CCAMLR reports, EU IUU Regulation assessments

    826: [  # UK
        ("Gadus morhua", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Anguilla anguilla", "domestic", "high", "Antonova 2016"),
    ],
    830: [  # Channel Islands
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    372: [  # Ireland
        ("Gadus morhua", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    352: [  # Iceland
        ("Gadus morhua", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    578: [  # Norway
        ("Gadus morhua", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Pandalus borealis", "unreported", "medium", "Agnew et al. 2009"),
    ],
    579: [  # Jan Mayen
        ("Gadus morhua", "unreported", "low", "Le Gallic & Cox 2006"),
    ],
    744: [  # Svalbard
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    234: [  # Faeroe Islands
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    304: [  # Greenland
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Pandalus borealis", "unreported", "medium", "Agnew et al. 2009"),
    ],
    277: [  # Germany (North Sea)
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    278: [  # Germany (Baltic)
        ("Gadus morhua", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Anguilla anguilla", "domestic", "high", "Antonova 2016"),
    ],
    528: [  # Netherlands
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Anguilla anguilla", "domestic", "medium", "Antonova 2016"),
    ],
    56: [  # Belgium
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    919: [  # France (Atlantic)
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
        ("Anguilla anguilla", "domestic", "high", "Antonova 2016"),
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    918: [  # France (Mediterranean)
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
        ("Anguilla anguilla", "domestic", "high", "Antonova 2016"),
    ],
    899: [  # Corsica
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    666: [  # St Pierre & Miquelon
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    620: [  # Portugal (mainland)
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
        ("Merluccius merluccius", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Anguilla anguilla", "domestic", "medium", "Antonova 2016"),
    ],
    621: [  # Madeira
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    622: [  # Azores
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    962: [  # Spain (Med + Cadiz)
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
        ("Merluccius merluccius", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Anguilla anguilla", "domestic", "medium", "Antonova 2016"),
    ],
    963: [  # Spain (Northwest)
        ("Merluccius merluccius", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    903: [  # Balearic Islands
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    380: [  # Italy (mainland)
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
        ("Anguilla anguilla", "domestic", "high", "Antonova 2016"),
        ("Merluccius merluccius", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    901: [  # Sicily
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
    ],
    902: [  # Sardinia
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    300: [  # Greece
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
        ("Merluccius merluccius", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    900: [  # Crete
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    470: [  # Malta
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
    ],
    198: [  # Cyprus (South)
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    197: [  # Cyprus (North)
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    191: [  # Croatia
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    705: [  # Slovenia
        ("Merluccius merluccius", "unreported", "low", "Le Gallic & Cox 2006"),
    ],
    70: [  # Bosnia
        ("Merluccius merluccius", "unreported", "low", "Le Gallic & Cox 2006"),
    ],
    891: [  # Montenegro
        ("Merluccius merluccius", "unreported", "low", "Le Gallic & Cox 2006"),
    ],
    8: [  # Albania
        ("Merluccius merluccius", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    642: [  # Romania
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    100: [  # Bulgaria
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    793: [  # Turkey (Med)
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
        ("Merluccius merluccius", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    794: [  # Turkey (Black Sea)
        ("Engraulis encrasicolus", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    966: [  # Turkey (Marmara)
        ("Engraulis encrasicolus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    804: [  # Ukraine
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Engraulis encrasicolus", "unreported", "medium", "Agnew et al. 2009"),
    ],
    268: [  # Georgia
        ("Engraulis encrasicolus", "unreported", "medium", "Agnew et al. 2009"),
    ],
    645: [  # Russia (Barents)
        ("Gadus morhua", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    647: [  # Russia (Black Sea)
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    648: [  # Russia (Baltic)
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    649: [  # Russia (Far East)
        ("Gadus chalcogrammus", "unreported", "high", "Pramod et al. 2014"),
        ("Paralithodes camtschaticus", "domestic", "high", "Agnew et al. 2009"),
        ("Clupea pallasii pallasii", "unreported", "medium", "Pramod et al. 2014"),
    ],
    912: [  # Russia (Kara)
        ("Boreogadus saida", "unreported", "low", "Le Gallic & Cox 2006"),  # Arctic polar cod, not Atlantic cod
    ],
    913: [  # Russia (Laptev to Chukchi)
        ("Boreogadus saida", "unreported", "low", "Le Gallic & Cox 2006"),  # Arctic polar cod, not Atlantic cod
    ],
    233: [  # Estonia
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    428: [  # Latvia
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    440: [  # Lithuania
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    616: [  # Poland
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Sprattus sprattus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    914: [  # Sweden (Baltic)
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Anguilla anguilla", "domestic", "medium", "Antonova 2016"),
    ],
    915: [  # Sweden (West)
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    246: [  # Finland
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    931: [  # Denmark (Baltic)
        ("Gadus morhua", "unreported", "high", "Le Gallic & Cox 2006"),
        ("Anguilla anguilla", "domestic", "medium", "Antonova 2016"),
    ],
    932: [  # Denmark (North Sea)
        ("Gadus morhua", "unreported", "medium", "Le Gallic & Cox 2006"),
        ("Clupea harengus", "unreported", "medium", "Le Gallic & Cox 2006"),
    ],
    788: [  # Tunisia
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
    ],
    12: [  # Algeria
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
        ("Sardina pilchardus", "unreported", "medium", "Pramod et al. 2014"),
    ],
    434: [  # Libya
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
    ],
    946: [  # Morocco (Central)
        ("Sardina pilchardus", "DWF", "high", "Pramod et al. 2014"),
        ("Octopus vulgaris", "DWF", "high", "Belhabib et al. 2019"),
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    947: [  # Morocco (Med)
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
        ("Sardina pilchardus", "unreported", "medium", "Pramod et al. 2014"),
    ],
    948: [  # Morocco (South)
        ("Sardina pilchardus", "DWF", "high", "Pramod et al. 2014"),
        ("Octopus vulgaris", "DWF", "high", "Belhabib et al. 2019"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # EAST ASIA
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: Mallory (2013), Pramod et al. (2014),
    # Sumaila et al. (2020)

    156: [  # China
        ("Trichiurus lepturus", "domestic", "high", "Mallory 2013"),
        ("Todarodes pacificus", "DWF", "high", "Mallory 2013"),
        ("Larimichthys crocea", "domestic", "high", "Pramod et al. 2014"),
    ],
    157: [  # Taiwan
        ("Thunnus obesus", "unreported", "high", "Sumaila et al. 2020"),
        ("Katsuwonus pelamis", "DWF", "high", "Tickler et al. 2018"),
        ("Trichiurus lepturus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    410: [  # South Korea
        ("Todarodes pacificus", "DWF", "high", "Mallory 2013"),
        ("Trichiurus lepturus", "domestic", "medium", "Pramod et al. 2014"),
        ("Thunnus obesus", "unreported", "medium", "Sumaila et al. 2020"),
    ],
    973: [  # North Korea (Yellow Sea)
        ("Todarodes pacificus", "DWF", "medium", "Mallory 2013"),
        ("Trichiurus lepturus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    974: [  # North Korea (Sea of Japan)
        ("Todarodes pacificus", "DWF", "high", "Mallory 2013"),
    ],
    390: [  # Japan (main)
        ("Thunnus thynnus", "unreported", "high", "ICCAT 2020"),
        ("Todarodes pacificus", "domestic", "medium", "Pramod et al. 2014"),
        ("Anguilla japonica", "domestic", "high", "Antonova 2016"),  # Japanese eel, not European
    ],
    393: [  # Japan (Daito)
        ("Thunnus albacares", "DWF", "medium", "WCPFC 2020"),
    ],
    971: [  # Japan (Ogasawara)
        ("Thunnus albacares", "DWF", "medium", "WCPFC 2020"),
    ],
    344: [  # Hong Kong
        ("Epinephelus", "transshipment", "high", "Pramod et al. 2014"),
        ("Elasmobranchii", "transshipment", "high", "Sumaila et al. 2020"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # OCEANIA
    # ═══════════════════════════════════════════════════════════════════════
    # Key references: Agnew et al. (2009), CCAMLR, Pramod et al. (2014)

    36: [  # Australia
        ("Thunnus maccoyii", "unreported", "high", "Agnew et al. 2009"),
        ("Haliotis rubra", "domestic", "high", "Pramod et al. 2014"),
        ("Panulirus cygnus", "domestic", "medium", "Pramod et al. 2014"),
    ],
    37: [  # Macquarie Island
        ("Dissostichus eleginoides", "DWF", "high", "CCAMLR 2020"),
    ],
    38: [  # Lord Howe
        ("Thunnus maccoyii", "unreported", "low", "Agnew et al. 2009"),
    ],
    162: [  # Christmas Island
        ("Thunnus albacares", "DWF", "low", "IOTC 2020"),
    ],
    166: [  # Cocos
        ("Thunnus albacares", "DWF", "low", "IOTC 2020"),
    ],
    574: [  # Norfolk Island
        ("Thunnus maccoyii", "unreported", "low", "Agnew et al. 2009"),
    ],
    334: [  # Heard & McDonald
        ("Dissostichus eleginoides", "DWF", "high", "CCAMLR 2020"),
    ],
    554: [  # New Zealand
        ("Thunnus maccoyii", "unreported", "medium", "Agnew et al. 2009"),
        ("Jasus edwardsii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    555: [  # Kermadec
        ("Thunnus albacares", "DWF", "low", "WCPFC 2020"),
    ],
    612: [  # Pitcairn
        ("Thunnus albacares", "DWF", "low", "WCPFC 2020"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # SUB-ANTARCTIC / REMOTE
    # ═══════════════════════════════════════════════════════════════════════
    238: [  # Falkland Islands
        ("Illex argentinus", "DWF", "high", "Tickler et al. 2018"),
        ("Dissostichus eleginoides", "DWF", "high", "CCAMLR 2020"),
    ],
    239: [  # South Georgia
        ("Dissostichus eleginoides", "DWF", "high", "CCAMLR 2020"),
    ],
    910: [  # South Orkney
        ("Dissostichus eleginoides", "DWF", "high", "CCAMLR 2020"),
    ],
    711: [  # Prince Edward (SA)
        ("Dissostichus eleginoides", "DWF", "high", "CCAMLR 2020"),
    ],
    895: [  # St Paul & Amsterdam (France)
        ("Dissostichus eleginoides", "DWF", "medium", "CCAMLR 2020"),
    ],
    896: [  # Crozet (France)
        ("Dissostichus eleginoides", "DWF", "high", "CCAMLR 2020"),
    ],
    897: [  # Kerguelen (France)
        ("Dissostichus eleginoides", "DWF", "high", "CCAMLR 2020"),
    ],
    654: [  # St Helena
        ("Thunnus albacares", "DWF", "medium", "Pramod et al. 2014"),
    ],
    855: [  # Ascension
        ("Thunnus albacares", "DWF", "medium", "Pramod et al. 2014"),
    ],
    856: [  # Tristan da Cunha
        ("Dissostichus eleginoides", "DWF", "medium", "CCAMLR 2020"),
        ("Jasus tristani", "domestic", "medium", "Pramod et al. 2014"),
    ],
    898: [  # Clipperton
        ("Thunnus albacares", "DWF", "low", "WCPFC 2020"),
    ],
    972: [  # Glorieuse
        ("Thunnus albacares", "DWF", "low", "IOTC 2020"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # USA (continental)
    # ═══════════════════════════════════════════════════════════════════════
    848: [  # USA (West Coast)
        ("Thunnus alalunga", "unreported", "medium", "Pramod et al. 2014"),
    ],
    851: [  # USA (East Coast)
        ("Homarus americanus", "domestic", "medium", "Pramod et al. 2014"),
        ("Gadus morhua", "unreported", "medium", "Agnew et al. 2009"),
    ],
    852: [  # USA (Gulf of Mexico)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Thunnus thynnus", "unreported", "medium", "ICCAT 2020"),
    ],
    958: [  # USA (Alaska Arctic)
        ("Gadus chalcogrammus", "unreported", "low", "Pramod et al. 2014"),
    ],
    959: [  # USA (Alaska Subarctic)
        ("Gadus chalcogrammus", "unreported", "medium", "Pramod et al. 2014"),
        ("Paralithodes camtschaticus", "domestic", "medium", "Pramod et al. 2014"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # CANADA
    # ═══════════════════════════════════════════════════════════════════════
    924: [  # Canada (Arctic)
        ("Gadus morhua", "unreported", "low", "Agnew et al. 2009"),
    ],
    925: [  # Canada (Pacific)
        ("Gadus chalcogrammus", "unreported", "medium", "Pramod et al. 2014"),
    ],
    926: [  # Canada (East Coast)
        ("Gadus morhua", "unreported", "high", "Agnew et al. 2009"),
        ("Homarus americanus", "domestic", "medium", "Pramod et al. 2014"),
        ("Pandalus borealis", "unreported", "medium", "Agnew et al. 2009"),
    ],

    # ═══════════════════════════════════════════════════════════════════════
    # SOUTH AFRICA
    # ═══════════════════════════════════════════════════════════════════════
    953: [  # South Africa (Atlantic)
        ("Merluccius capensis", "DWF", "high", "Pramod et al. 2014"),
        ("Haliotis midae", "domestic", "high", "Pramod et al. 2014"),
        ("Jasus lalandii", "domestic", "medium", "Pramod et al. 2014"),
    ],
    954: [  # South Africa (Indian Ocean)
        ("Penaeidae", "domestic", "medium", "Pramod et al. 2014"),
        ("Haliotis midae", "domestic", "high", "Pramod et al. 2014"),
    ],
}

# fmt: on


def load_sau_taxa(sau_path: Path) -> pd.DataFrame:
    """Load SAU data and build per-EEZ taxon lookup."""
    log.info("Loading SAU data from %s", sau_path)
    df = pd.read_parquet(sau_path)
    # Keep only rows with positive catch (taxa actually observed)
    df = df[df["catch_tonnes"] > 0].copy()
    log.info(
        "  %d rows, %d EEZs, %d taxa (with catch > 0)",
        len(df),
        df["sau_eez_id"].nunique(),
        df["taxon_name"].nunique(),
    )
    return df


def validate_taxon(
    taxon_name: str,
    eez_id: int,
    sau_df: pd.DataFrame,
    all_taxa: set,
) -> tuple[str, str]:
    """
    Validate a taxon name against SAU data for a specific EEZ.

    Returns (validated_taxon_name, match_level) where match_level is one of:
      "exact"  — taxon_name found in SAU data for this EEZ
      "genus"  — genus-level match found for this EEZ
      "family" — family-level match found for this EEZ
      "exact_global"  — taxon_name found in SAU globally (not this specific EEZ)
      "genus_global"  — genus match found in SAU globally
      "family_global" — family match found in SAU globally
      "unmatched" — no match found at any level
    """
    eez_taxa = set(
        sau_df.loc[sau_df["sau_eez_id"] == eez_id, "taxon_name"].unique()
    )

    # 1) Exact match in this EEZ
    if taxon_name in eez_taxa:
        return taxon_name, "exact"

    # 2) Genus match in this EEZ (first word of binomial)
    genus = taxon_name.split()[0] if " " in taxon_name else None
    if genus:
        genus_matches = [t for t in eez_taxa if t == genus or t.startswith(genus + " ")]
        if genus_matches:
            # Prefer the genus-level name if available, else first species
            if genus in genus_matches:
                return genus, "genus"
            return genus_matches[0], "genus"

    # 3) Family match — taxon_name itself might be a family (e.g., "Penaeidae")
    # Check if this family name exists in the EEZ
    if taxon_name in eez_taxa:
        return taxon_name, "exact"

    # 4) Global exact match
    if taxon_name in all_taxa:
        return taxon_name, "exact_global"

    # 5) Global genus match
    if genus:
        genus_matches_global = [
            t for t in all_taxa if t == genus or t.startswith(genus + " ")
        ]
        if genus_matches_global:
            if genus in genus_matches_global:
                return genus, "genus_global"
            return genus_matches_global[0], "genus_global"

    return taxon_name, "unmatched"


def compute_sau_verification(df: pd.DataFrame, sau_df: pd.DataFrame) -> pd.DataFrame:
    """Add SAU catch verification columns to the IUU species map.

    For each (sau_eez_id, taxon_name), computes:
      - sau_catch_rank: species rank by cumulative catch in that EEZ (1 = top)
      - sau_catch_share_pct: % of total EEZ catch
      - sau_top20: whether species is in top 20 by catch
      - sau_years_present: number of years with positive catch
    """
    # Cumulative catch per (EEZ, taxon) across all years
    eez_taxon = (
        sau_df.groupby(["sau_eez_id", "taxon_name"])
        .agg(
            total_catch=("catch_tonnes", "sum"),
            years_present=("year", "nunique"),
        )
        .reset_index()
    )
    # Rank within each EEZ
    eez_taxon["sau_catch_rank"] = (
        eez_taxon.groupby("sau_eez_id")["total_catch"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    # EEZ total catch for share computation
    eez_total = eez_taxon.groupby("sau_eez_id")["total_catch"].sum().rename("eez_total")
    eez_taxon = eez_taxon.merge(eez_total, on="sau_eez_id", how="left")
    eez_taxon["sau_catch_share_pct"] = (
        100.0 * eez_taxon["total_catch"] / eez_taxon["eez_total"]
    ).round(2)
    eez_taxon["sau_top20"] = eez_taxon["sau_catch_rank"] <= 20

    # Rename for merge
    verify = eez_taxon[
        ["sau_eez_id", "taxon_name", "sau_catch_rank", "sau_catch_share_pct",
         "sau_top20", "years_present"]
    ].rename(columns={"years_present": "sau_years_present"})

    # Left-join to IUU map
    result = df.merge(verify, on=["sau_eez_id", "taxon_name"], how="left")

    n_verified = result["sau_catch_rank"].notna().sum()
    n_total = len(result[result["match_level"] != "fallback"])
    log.info("")
    log.info("=== SAU Verification ===")
    log.info("Verified (SAU catch data found): %d / %d literature entries", n_verified, n_total)
    log.info("Unverified (no SAU catch): %d", n_total - n_verified)

    # Flag high-confidence entries outside top 20
    high_not_top20 = result[
        (result["confidence"] == "high")
        & (result["sau_top20"] == False)
        & (result["match_level"].isin(["exact", "genus"]))
    ]
    if len(high_not_top20) > 0:
        log.warning("High-confidence entries NOT in SAU top 20:")
        for _, r in high_not_top20.iterrows():
            log.warning(
                "  EEZ %d (%s): %s — rank %s, share %.1f%%",
                r.sau_eez_id, r.country_name, r.taxon_name,
                int(r.sau_catch_rank) if pd.notna(r.sau_catch_rank) else "N/A",
                r.sau_catch_share_pct if pd.notna(r.sau_catch_share_pct) else 0,
            )

    return result


def _build_sau_to_mrgid_crosswalk(df: pd.DataFrame) -> dict[int, list[int]]:
    """Build SAU EEZ ID → MRGID(s) crosswalk using eez_v12 GeoPackage.

    SAU EEZ IDs approximate UN territory codes (UN_TER1 in the GeoPackage).
    For sub-EEZs not directly mapped (e.g., "Russia (Kara Sea)"), falls back
    to sovereign-level matching via ISO3 codes derived from SAU country names.

    Returns dict: sau_eez_id → list of MRGID values
    """
    import re

    import geopandas as gpd

    gdf = gpd.read_file(str(EEZ_GPKG_PATH), ignore_geometry=True)

    # Build UN_TER1 → MRGID mapping (direct territory match)
    ter1_map = {}
    for _, row in gdf.iterrows():
        un_ter1 = row.get("UN_TER1")
        if pd.notna(un_ter1):
            ter1 = int(un_ter1)
            ter1_map.setdefault(ter1, []).append(int(row["MRGID"]))

    # Build ISO_SOV1 → MRGID mapping (sovereign fallback)
    sov_map = {}
    for _, row in gdf.iterrows():
        iso_sov = row.get("ISO_SOV1")
        if pd.notna(iso_sov):
            sov_map.setdefault(iso_sov, []).append(int(row["MRGID"]))

    # Country keyword → ISO_SOV1 for sovereign fallback from SAU country names
    _COUNTRY_TO_ISO3 = {
        "australia": "AUS", "brazil": "BRA", "chile": "CHL",
        "china": "CHN", "denmark": "DNK", "ecuador": "ECU",
        "egypt": "EGY", "france": "FRA", "germany": "DEU",
        "greece": "GRC", "honduras": "HND", "india": "IND",
        "indonesia": "IDN", "iran": "IRN", "israel": "ISR",
        "italy": "ITA", "japan": "JPN", "kiribati": "KIR",
        "korea": "KOR", "malaysia": "MYS", "mexico": "MEX",
        "morocco": "MAR", "netherlands": "NLD", "new zealand": "NZL",
        "nicaragua": "NIC", "norway": "NOR", "oman": "OMN",
        "panama": "PAN", "portugal": "PRT", "russia": "RUS",
        "saudi arabia": "SAU", "south africa": "ZAF", "spain": "ESP",
        "sweden": "SWE", "thailand": "THA", "turkey": "TUR",
        "uk": "GBR", "usa": "USA", "yemen": "YEM",
        "canada": "CAN", "colombia": "COL", "costa rica": "CRI",
        "guatemala": "GTM", "eritrea": "ERI", "taiwan": "TWN",
        "cyprus": "CYP", "gaza": "PSE", "palestine": "PSE",
        "hong kong": "CHN", "north korea": "PRK", "north,": "PRK",
        "south korea": "KOR", "south,": "KOR",
        "bosnia": "BIH", "montenegro": "MNE", "sudan": "SDN",
        "united arab emirates": "ARE", "fujairah": "ARE",
        "aruba": "NLD",
    }

    def _extract_iso3(country_name: str) -> str | None:
        name_lower = country_name.lower()
        # Check parenthetical first: "Sub-EEZ (Country)" pattern
        paren = re.search(r"\(([^)]+)\)", name_lower)
        if paren:
            parent = paren.group(1).strip()
            for key, iso3 in _COUNTRY_TO_ISO3.items():
                if key in parent:
                    return iso3
        # Fall back to full name matching
        for key, iso3 in _COUNTRY_TO_ISO3.items():
            if key in name_lower:
                return iso3
        return None

    # Build SAU EEZ ID → country_name from df
    sau_names = df.drop_duplicates("sau_eez_id").set_index("sau_eez_id")["country_name"].to_dict()

    # Build final mapping
    crosswalk = {}
    direct = 0
    sovereign_fb = 0
    unmapped = 0

    sau_eez_ids = sorted(df["sau_eez_id"].unique())
    for sau_id in sau_eez_ids:
        if sau_id in ter1_map:
            crosswalk[sau_id] = ter1_map[sau_id]
            direct += 1
        else:
            # Sovereign fallback: extract ISO3 from SAU country name
            name = sau_names.get(sau_id, "")
            iso3 = _extract_iso3(name)
            if iso3 and iso3 in sov_map:
                crosswalk[sau_id] = sov_map[iso3]
                sovereign_fb += 1
            else:
                unmapped += 1
                log.debug("  No crosswalk for SAU %d (%s), iso3=%s", sau_id, name, iso3)

    log.info("  SAU→MRGID crosswalk: %d direct, %d sovereign fallback, %d unmapped",
             direct, sovereign_fb, unmapped)
    return crosswalk


def add_aquamaps_range_check(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-check each EEZ→species against AquaMaps distributions.

    For each entry, checks whether the species has probability > 0
    in any 0.1° cell within that EEZ. Adds `aquamaps_in_range` (bool)
    and `aquamaps_max_prob` (float) columns.

    Uses eez_v12.gpkg UN_TER1 field to build SAU→MRGID crosswalk,
    since SAU uses UN territory codes while the EEZ lookup uses MRGIDs.

    Requires:
      - species_distributions/iuu_species_distributions_01deg.parquet
      - eezs/cell_eez_lookup.parquet
      - eezs/eez_v12.gpkg
    """
    if not DIST_01DEG_PATH.exists():
        log.info("AquaMaps distributions not found (%s) — skipping range check", DIST_01DEG_PATH)
        return df
    if not EEZ_LOOKUP_PATH.exists():
        log.info("EEZ lookup not found (%s) — skipping range check", EEZ_LOOKUP_PATH)
        return df
    if not EEZ_GPKG_PATH.exists():
        log.info("EEZ GeoPackage not found (%s) — skipping range check", EEZ_GPKG_PATH)
        return df

    log.info("")
    log.info("=== AquaMaps Range Check ===")

    # Build SAU → MRGID crosswalk
    crosswalk = _build_sau_to_mrgid_crosswalk(df)

    dist = pd.read_parquet(DIST_01DEG_PATH)
    log.info("  Distributions: %d rows, %d taxa", len(dist), dist["taxon_name"].nunique())

    eez_lookup = pd.read_parquet(EEZ_LOOKUP_PATH, columns=["cell_ll_lat", "cell_ll_lon", "eez_id"])
    log.info("  EEZ lookup: %d cells, %d EEZs (MRGID)", len(eez_lookup), eez_lookup["eez_id"].nunique())

    # Use integer keys for precision
    dist["i_lat"] = (dist["cell_ll_lat"] * 10).round(0).astype(int)
    dist["i_lon"] = (dist["cell_ll_lon"] * 10).round(0).astype(int)
    eez_lookup["i_lat"] = (eez_lookup["cell_ll_lat"] * 10).round(0).astype(int)
    eez_lookup["i_lon"] = (eez_lookup["cell_ll_lon"] * 10).round(0).astype(int)

    # Merge distributions with EEZ cells
    dist_eez = dist.merge(
        eez_lookup[["i_lat", "i_lon", "eez_id"]],
        on=["i_lat", "i_lon"],
        how="inner",
    )
    log.info("  Distribution cells matched to EEZs: %d", len(dist_eez))

    # For each SAU EEZ, check its MRGID(s) for species presence
    range_rows = []
    for sau_id, mrgid_list in crosswalk.items():
        # Get distribution rows for this EEZ's MRGID(s)
        eez_dist = dist_eez[dist_eez["eez_id"].isin(mrgid_list)]
        if len(eez_dist) == 0:
            continue
        # Max probability per taxon in this SAU EEZ
        taxon_max = eez_dist.groupby("taxon_name")["probability"].max()
        for taxon, max_prob in taxon_max.items():
            range_rows.append({
                "sau_eez_id": sau_id,
                "taxon_name": taxon,
                "aquamaps_max_prob": max_prob,
                "aquamaps_in_range": True,
            })

    range_check = pd.DataFrame(range_rows)
    log.info("  Range check entries: %d (taxon × EEZ combinations with presence)",
             len(range_check))

    # Left-join to IUU map
    result = df.merge(
        range_check, on=["taxon_name", "sau_eez_id"], how="left"
    )
    result["aquamaps_in_range"] = result["aquamaps_in_range"].fillna(False)
    # Ensure bool dtype
    result["aquamaps_in_range"] = result["aquamaps_in_range"].astype(bool)

    # Only flag entries that have a match_level other than fallback
    checkable = result["match_level"].isin(["exact", "genus", "exact_global", "genus_global"])
    has_dist = result["taxon_name"].isin(dist["taxon_name"].unique())
    has_crosswalk = result["sau_eez_id"].isin(crosswalk.keys())
    flaggable = checkable & has_dist & has_crosswalk

    n_in_range = result.loc[flaggable, "aquamaps_in_range"].sum()
    n_flaggable = flaggable.sum()
    pct = 100 * n_in_range / n_flaggable if n_flaggable > 0 else 0

    log.info("  In-range: %d / %d checkable entries (%.1f%%)", n_in_range, n_flaggable, pct)

    # Report out-of-range entries
    out_of_range = result[flaggable & ~result["aquamaps_in_range"]]
    if len(out_of_range) > 0:
        log.warning("  OUT OF RANGE entries (%d):", len(out_of_range))
        for _, r in out_of_range.iterrows():
            log.warning(
                "    EEZ %d (%s): %s [%s, %s]",
                r.sau_eez_id, r.country_name, r.taxon_name,
                r.confidence, r.match_level,
            )

    return result


def build_iuu_species_map(sau_df: pd.DataFrame) -> pd.DataFrame:
    """Build the EEZ→IUU species mapping with SAU validation."""
    all_taxa = set(sau_df["taxon_name"].unique())
    eez_names = (
        sau_df.groupby("sau_eez_id")["country_name"]
        .first()
        .to_dict()
    )
    all_sau_eez_ids = set(sau_df["sau_eez_id"].unique())

    rows = []
    match_stats = {"exact": 0, "genus": 0, "family": 0,
                   "exact_global": 0, "genus_global": 0, "family_global": 0,
                   "unmatched": 0}
    unmatched_log = []

    # Process EEZs with literature-derived species
    for eez_id, species_list in IUU_MAP.items():
        country = eez_names.get(eez_id, f"Unknown (SAU ID {eez_id})")
        region = REGION_MAP.get(eez_id, "Unknown")

        for rank, (taxon, iuu_type, confidence, source) in enumerate(
            species_list, start=1
        ):
            validated_taxon, match_level = validate_taxon(
                taxon, eez_id, sau_df, all_taxa
            )
            match_stats[match_level] += 1

            if match_level == "unmatched":
                unmatched_log.append(
                    f"  {eez_id} ({country}): {taxon} — no SAU match"
                )

            rows.append(
                {
                    "sau_eez_id": eez_id,
                    "country_name": country,
                    "taxon_name": validated_taxon,
                    "taxon_rank": rank,
                    "iuu_type": iuu_type,
                    "confidence": confidence,
                    "source": source,
                    "region": region,
                    "match_level": match_level,
                }
            )

    # Add fallback rows for SAU EEZs not in the literature map
    mapped_eez_ids = set(IUU_MAP.keys())
    unmapped_eez_ids = all_sau_eez_ids - mapped_eez_ids

    for eez_id in sorted(unmapped_eez_ids):
        country = eez_names.get(eez_id, f"Unknown (SAU ID {eez_id})")
        region = REGION_MAP.get(eez_id, "Unknown")
        rows.append(
            {
                "sau_eez_id": eez_id,
                "country_name": country,
                "taxon_name": "Others",
                "taxon_rank": 1,
                "iuu_type": "unreported",
                "confidence": "low",
                "source": "no species-specific IUU literature found",
                "region": region,
                "match_level": "fallback",
            }
        )

    df = pd.DataFrame(rows)

    # Print summary
    log.info("")
    log.info("=== IUU Species Map Summary ===")
    log.info("Total rows: %d", len(df))
    log.info("EEZs with literature species: %d", len(mapped_eez_ids & all_sau_eez_ids))
    log.info("EEZs with fallback 'Others': %d", len(unmapped_eez_ids))
    log.info("Total EEZs covered: %d / %d SAU EEZs", df["sau_eez_id"].nunique(), len(all_sau_eez_ids))
    log.info("")
    log.info("Taxon validation:")
    for level, count in sorted(match_stats.items()):
        log.info("  %-15s: %d", level, count)
    log.info("")
    log.info("Confidence distribution:")
    for conf, count in df["confidence"].value_counts().items():
        log.info("  %-8s: %d", conf, count)
    log.info("")
    log.info("Region distribution:")
    for region, count in df["region"].value_counts().sort_index().items():
        log.info("  %-20s: %d rows", region, count)

    if unmatched_log:
        log.warning("")
        log.warning("Unmatched taxa (%d):", len(unmatched_log))
        for line in unmatched_log:
            log.warning(line)

    # Add SAU catch verification columns
    df = compute_sau_verification(df, sau_df)

    # Add AquaMaps range check if distributions are available
    df = add_aquamaps_range_check(df)

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Build EEZ-level IUU species mapping"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print summary but do not write output file",
    )
    args = parser.parse_args()

    if not SAU_PATH.exists():
        log.error("SAU data not found at %s. Run fetch_sau_prices.py first.", SAU_PATH)
        sys.exit(1)

    sau_df = load_sau_taxa(SAU_PATH)
    df = build_iuu_species_map(sau_df)

    if args.dry_run:
        log.info("[DRY RUN] Would write %d rows to %s", len(df), OUT_PATH)
        print(df.head(20).to_string(index=False))
    else:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(OUT_PATH, index=False)
        log.info("Wrote %d rows to %s", len(df), OUT_PATH)

    # Spot-check
    log.info("")
    log.info("=== Spot Checks ===")
    for eid, name in [(604, "Peru"), (686, "Senegal"), (156, "China"), (36, "Australia")]:
        sub = df[df["sau_eez_id"] == eid].sort_values("taxon_rank")
        taxa = ", ".join(f"{r.taxon_name} (rank {r.taxon_rank})" for _, r in sub.iterrows())
        log.info("  %s: %s", name, taxa)


if __name__ == "__main__":
    main()
