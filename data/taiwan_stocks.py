"""
Taiwan 50 constituent stocks used in AGBCPT experiments.
These 44 stocks represent the most commonly included Taiwan 50 constituents
with sufficiently complete daily price histories over 2009-2020.
Format: ticker code (int) -> Yahoo Finance symbol (e.g., '1101.TW')
Paper reference: 44 stocks drawn from Taiwan 50 Index.
"""
from typing import Dict, List

# 44 Taiwan stocks selected from Taiwan 50 Index (2009-2020 era)
# Format matches Yahoo Finance: '{code}.TW'
TAIWAN_STOCKS: Dict[str, str] = {
    'S1101': '1101.TW',  # Taiwan Cement
    'S1102': '1102.TW',  # Asia Cement
    'S1216': '1216.TW',  # Uni-President
    'S1301': '1301.TW',  # Formosa Plastics
    'S1303': '1303.TW',  # Nan Ya Plastics
    'S1326': '1326.TW',  # Formosa Chemicals
    'S1402': '1402.TW',  # Far Eastern New Century
    'S2002': '2002.TW',  # China Steel
    'S2105': '2105.TW',  # Cheng Shin Rubber
    'S2207': '2207.TW',  # Hotai Motor
    'S2301': '2301.TW',  # Lite-On Technology
    'S2303': '2303.TW',  # UMC
    'S2308': '2308.TW',  # Delta Electronics
    'S2317': '2317.TW',  # Hon Hai (Foxconn)
    'S2324': '2324.TW',  # Compal Electronics
    'S2330': '2330.TW',  # TSMC
    'S2347': '2347.TW',  # Synnex Technology
    'S2352': '2352.TW',  # Qisda
    'S2357': '2357.TW',  # Asustek
    'S2382': '2382.TW',  # Quanta Computer
    'S2395': '2395.TW',  # Advantech
    'S2408': '2408.TW',  # Nanya Technology
    'S2409': '2409.TW',  # AU Optronics (AUO)
    'S2412': '2412.TW',  # Chunghwa Telecom
    'S2454': '2454.TW',  # MediaTek
    'S2474': '2474.TW',  # Catcher Technology
    'S2498': '2498.TW',  # HTC
    'S2603': '2603.TW',  # Evergreen Marine
    'S2610': '2610.TW',  # China Airlines
    'S2615': '2615.TW',  # Wan Hai Lines
    'S2801': '2801.TW',  # Chang Hwa Bank
    'S2880': '2880.TW',  # Hua Nan Financial
    'S2881': '2881.TW',  # Fubon Financial
    'S2882': '2882.TW',  # Cathay Financial
    'S2884': '2884.TW',  # E.Sun Financial
    'S2885': '2885.TW',  # Yuanta Financial
    'S2886': '2886.TW',  # Mega Financial
    'S2887': '2887.TW',  # Taishin Financial
    'S2891': '2891.TW',  # CTBC Financial
    'S2892': '2892.TW',  # First Financial
    'S2912': '2912.TW',  # President Chain Store
    'S3045': '3045.TW',  # Taiwan Mobile
    'S4904': '4904.TW',  # Far EasTone
    'S6505': '6505.TW',  # Formosa Petrochemical
}

STOCK_CODES: List[str] = list(TAIWAN_STOCKS.keys())
YF_SYMBOLS: List[str] = list(TAIWAN_STOCKS.values())

# Reverse map: Yahoo Finance symbol -> paper stock code
YF_TO_CODE: Dict[str, str] = {v: k for k, v in TAIWAN_STOCKS.items()}
