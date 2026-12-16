# -*- coding: utf-8 -*-
"""통합 백테스트 엔진: backtester.py / backtester_v1.py / backtester_v2.py를 하나로 합친 모듈.

세 파일의 차이는 '로열티 가산' 방식뿐이므로 BacktestConfig.loyalty_mode 옵션으로 합쳤다.
  - "off"    : backtester.py (원본, 로열티 없음)
  - "hold"   : backtester_v1.py (보유 기간만큼 z 가산)
  - "streak" : backtester_v2.py (N분기 연속 업종 상위권이면 누진 가산)
VERSION_PRESETS / make_config()로 각 버전의 기본값을 불러온 뒤 원하는 값만 덮어쓰면 된다.
loyalty_mode="off"이면 원본 backtester.py와 같은 종목을 고른다.

실행 방법
  streamlit run app.py   -> 포트폴리오 비중 변화 페이지 (섹터 원그래프 + 날짜 슬라이더 + 클릭 시 종목 원그래프)
  python app.py --version v2 --start 2020-01-01 --end 2024-12-31   -> 명령줄 백테스트
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd

import factor_function as ff
import financial_factor_analysis as fin_fa
import holding_factor_analysis as hold_fa
import scoring
from kospi_weight import SECTOR_MERGE, get_sector_weights

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
LogFn = Callable[[str], None]

# =============================================================================
# 1. 기본 설정값 (backtester.py와 동일)
# =============================================================================
FACTOR_NAMES = ["Quality", "Momentum", "Value", "Growth", "Low_Volatility", "Volume_Flow", "Liquidity"]

DEFAULT_FACTOR_WEIGHTS: dict[str, float] = {
    "Value": 0.20, "Quality": 0.30, "Momentum": 0.10, "Growth": 0.20,
    "Low_Volatility": 0.20, "Volume_Flow": 0.00, "Liquidity": 0.00,
}

# 팩터별 세부지표: True = 점수에 포함. 팩터 점수 = 켜진 세부지표 Z의 단순평균.
DEFAULT_FACTOR_INDICATORS: dict[str, dict[str, bool]] = {
    "Quality": {
        "gross_profitability": True, "op_margin": True, "roa": True, "roe": True,
        "earnings_vol_12q": True, "roe_vol_12q": True, "sga_ratio": False, "asset_turnover": False,
        "ar_turnover": False, "inv_turnover": False, "current_ratio": True, "debt_ratio": True,
        "interest_coverage": False, "net_debt_to_ebitda": False, "cash_conversion": False,
        "cfo_to_assets": False,
    },
    "Momentum": {
        "excess_ret_vs_sector": False, "mom_12_1m": True, "mom_1m": False, "mom_3m": True,
        "mom_6m": False, "sue_op_income": True,
    },
    "Value": {
        "psr": True, "earnings_yield": True, "ev_ebit": True, "ev_ebitda": True, "pbr": True,
        "fcf_proxy_억원": True, "fcf_yield": True, "pcr": True,
    },
    "Growth": {
        "op_growth_accel": False, "rev_growth_accel": False, "ebitda_growth_yoy": True,
        "ni_growth_yoy": True, "op_growth_yoy": True, "op_income_cagr_3y": False,
        "rev_growth_yoy": True, "revenue_cagr_3y": False,
    },
    "Low_Volatility": {
        "gap_down_freq_60d": False, "gap_down_magnitude_60d": False, "residual_vol_120d": True,
        "expected_shortfall_252d": False, "mdd_252d": True, "vol_120d": False, "vol_60d": False,
        "downside_vol_60d": True,
    },
    "Volume_Flow": {
        "price_volume_corr_60d": True, "ad_slope_60d": True, "obv_slope_60d": True,
        "trdval_momentum_20_60": True,
    },
    "Liquidity": {"trdval_cv_60d": True, "avg_trdval_20d": True},
}

# 세부지표 한글 설명 (UI 표시용)
INDICATOR_LABELS: dict[str, str] = {
    "gross_profitability": "매출총이익(TTM)/자산", "op_margin": "영업이익률", "roa": "ROA", "roe": "ROE",
    "earnings_vol_12q": "12분기 영업이익률 변동성", "roe_vol_12q": "12분기 ROE 변동성", "sga_ratio": "판관비율",
    "asset_turnover": "총자산회전율", "ar_turnover": "매출채권회전율", "inv_turnover": "재고자산회전율",
    "current_ratio": "유동비율", "debt_ratio": "부채비율", "interest_coverage": "이자보상배율",
    "net_debt_to_ebitda": "순차입금/EBITDA", "cash_conversion": "CFO/순이익", "cfo_to_assets": "CFO/평균자산",
    "excess_ret_vs_sector": "업종 대비 초과수익", "mom_12_1m": "12-1개월 모멘텀", "mom_1m": "1개월 모멘텀",
    "mom_3m": "3개월 모멘텀", "mom_6m": "6개월 모멘텀", "sue_op_income": "영업이익 SUE",
    "psr": "PSR", "earnings_yield": "이익수익률", "ev_ebit": "EV/EBIT", "ev_ebitda": "EV/EBITDA", "pbr": "PBR",
    "fcf_proxy_억원": "FCF 대용치", "fcf_yield": "FCF 수익률", "pcr": "PCR",
    "op_growth_accel": "영업이익 성장 가속", "rev_growth_accel": "매출 성장 가속",
    "ebitda_growth_yoy": "EBITDA 증가율", "ni_growth_yoy": "순이익 증가율", "op_growth_yoy": "영업이익 증가율",
    "op_income_cagr_3y": "영업이익 3년 CAGR", "rev_growth_yoy": "매출 증가율", "revenue_cagr_3y": "매출 3년 CAGR",
    "gap_down_freq_60d": "60일 갭하락 빈도", "gap_down_magnitude_60d": "60일 갭하락 크기",
    "residual_vol_120d": "업종 대비 잔차 변동성", "expected_shortfall_252d": "기대손실(하위 5%)",
    "mdd_252d": "252일 MDD", "vol_120d": "120일 변동성", "vol_60d": "60일 변동성", "downside_vol_60d": "60일 하방 변동성",
    "price_volume_corr_60d": "수익률-거래량 상관", "ad_slope_60d": "A/D선 기울기", "obv_slope_60d": "OBV 기울기",
    "trdval_momentum_20_60": "거래대금 모멘텀", "trdval_cv_60d": "거래대금 변동계수",
    "avg_trdval_20d": "20일 평균 거래대금",
}

DEFAULT_FINANCIAL_FACTOR_WEIGHTS = {"Quality": 0.20, "Value": 0.40, "Growth": 0.40, "Momentum": 0.0}
DEFAULT_HOLDING_FACTOR_WEIGHTS = {"Value": 0.40, "Growth": 0.40, "Momentum": 0.20, "Low_Volatility": 0.00}

SECTOR_COL = "업종명"
SECTOR_NAME_MAP: dict[str, str] = {"IT 서비스": "IT_서비스", **SECTOR_MERGE}

_FACTOR_ALIASES = {
    "low_vol": "Low_Volatility", "lowvol": "Low_Volatility", "lv": "Low_Volatility",
    "mom": "Momentum", "volume": "Volume_Flow", "flow": "Volume_Flow",
}
EXTRA_LOG_TRANSFORM = {"avg_trdval_20d": "log1p", "amihud_illiq_60d": "log1p"}
EXTRA_WINSOR_OVERRIDE = {
    name: (0.025, 0.975)
    for name in (
        "op_growth_yoy", "ni_ctrl_growth_yoy", "ebitda_growth_yoy",
        "rev_growth_accel", "op_growth_accel", "revenue_cagr_3y", "op_income_cagr_3y",
        "inventory_vs_sales_growth", "asset_growth_yoy", "sales_vs_ppe_growth",
        "asset_turnover_chg_yoy", "sue_net_income", "sue_op_income",
    )
}

BOND_SECTOR = "채권"
WEIGHT_COLS = ["일자", SECTOR_COL, "종목코드", "종목명", "비중"]
WEIGHTS_CSV = "포트폴리오_일별비중.csv"
REGULAR_EVENTS = ("최초 편입", "분기 리밸런싱", "정기대체 리밸런싱")
LoyaltyMode = Literal["off", "hold", "streak"]


@dataclass
class BacktestConfig:
    """백테스트 설정 전체. 기본값 = backtester.py."""

    # --- 버전 / 로열티 가산 ---
    loyalty_mode: LoyaltyMode = "off"
    loyalty_per_quarter: float = 0.05            # [hold] 보유 1분기당 가산점(σ)
    loyalty_streak_top_rank: int = 6             # [streak] 업종 내 기본 순위가 이 이내면 그 분기 '상위권'
    loyalty_streak_bonus: dict[int, float] = field(default_factory=lambda: {2: 0.10, 3: 0.20, 4: 0.30})
    loyalty_warmup_quarters: int = 4             # [streak] 첫 선정 전 과거 N분기로 연속 기록 사전 계산
    loyalty_cap: float = 0.30                    # 가산점 상한(σ)
    loyalty_cutoff_rank: int | None = 6          # 업종 내 기본 순위가 이보다 나쁘면 가산 0
    loyalty_min_pct: float | None = 0.50         # 업종 내 기본 백분위가 이 미만이면 가산 0
    loyalty_min_sector_size: int | None = None   # 거래 가능 종목 수가 이 미만인 업종은 가산 0

    # --- 팩터 ---
    active_factors: list[str] | None = None
    factor_weights: dict[str, float] | None = field(default_factory=lambda: dict(DEFAULT_FACTOR_WEIGHTS))
    factor_indicators: dict[str, dict[str, bool]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_FACTOR_INDICATORS))
    indicator_direction_override: dict[str, int] = field(default_factory=dict)

    # --- 금융·지주 전용 점수 ---
    special_sector_scoring: bool = True
    financial_sectors: frozenset[str] = frozenset({"금융", "기타금융", "보험", "은행", "증권"})
    holding_sectors: frozenset[str] = frozenset({"지주회사"})
    financial_factor_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FINANCIAL_FACTOR_WEIGHTS))
    holding_factor_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HOLDING_FACTOR_WEIGHTS))
    holding_require_nav: bool = True

    # --- 경로 ---
    df_input_dir: str = str(BASE_DIR / "df_input2")
    daily_dir: str = str(BASE_DIR / "KOSPI_기업별")
    corporate_actions_csv: str | None = str(BASE_DIR / "corporate_actions.csv")
    bond_ret_csv: str = str(BASE_DIR / "채권" / "한국" / "국고채_2_3_10년_일별수익률.csv")
    kospi_csv: str | None = str(BASE_DIR / "코스피.csv")
    daily_sector_weight_csv: str | None = None
    output_dir: str = str(BASE_DIR / "포트폴리오_백테스트결과")

    # --- 기간 / 리밸런싱 / 종목 구성 ---
    start_date: str = "2018-01-01"
    end_date: str | None = None
    min_sector_weight: float = 0.01
    rebalance_months: int = 3
    pre_rebal_replace_days: int = 10
    pre_rebal_replace_unit: Literal["calendar", "trading"] = "calendar"
    top_n_per_sector: int = 3
    sector_stock_weighting: Literal["score", "equal"] = "equal"
    score_floor_ratio: float = 1.0

    # --- 자산배분 / 밴드 ---
    stock_weight: float = 0.90
    bond_weight: float = 0.10
    asset_drift_threshold: float = 0.05
    drift_threshold: float = 0.05
    bond_tenor_weights: dict[str, float] = field(default_factory=lambda: {"국고채(3년)": 0.5, "국고채(10년)": 0.5})

    # --- 비용 / 유동성 ---
    buy_cost: float = 0.002
    sell_cost: float = 0.004
    slippage: float = 0.001
    initial_capital: float = 10_000_000
    max_participation: float | None = 0.10
    liquidity_window: int = 20
    risk_free_rate: float = 0.0

    # --- 데이터 처리 ---
    snapshot_max_stale_days: int = 10
    price_ffill_limit: int = 20
    suspicious_return: float = 0.30

    def to_dict(self) -> dict:
        d = asdict(self)
        d["financial_sectors"] = sorted(self.financial_sectors)
        d["holding_sectors"] = sorted(self.holding_sectors)
        return d


VERSION_PRESETS: dict[str, dict] = {
    "v0": {
        "label": "v0 기본 (backtester.py)",
        "desc": "로열티 가산 없음. 매 분기 기본 점수 상위 N종목을 그대로 고른다.",
        "values": {"loyalty_mode": "off", "output_dir": str(BASE_DIR / "포트폴리오_백테스트결과")},
    },
    "v1": {
        "label": "v1 보유 가산 (backtester_v1.py)",
        "desc": "현재 보유 종목의 점수에 보유 분기 수 × 가산점을 더해 교체를 줄인다 (하드컷오프·상한).",
        "values": {
            "loyalty_mode": "hold", "loyalty_per_quarter": 0.05, "loyalty_cap": 0.30,
            "loyalty_cutoff_rank": 6, "loyalty_min_pct": 0.50, "loyalty_min_sector_size": None,
            "output_dir": str(BASE_DIR / "포트폴리오_백테스트결과_v1"),
        },
    },
    "v2": {
        "label": "v2 연속 상위 누진 (backtester_v2.py)",
        "desc": "보유 여부와 무관하게 N분기 연속 업종 상위권인 종목에 누진 가산점을 준다.",
        "values": {
            "loyalty_mode": "streak", "loyalty_streak_top_rank": 6,
            "loyalty_streak_bonus": {2: 0.10, 3: 0.20, 4: 0.30}, "loyalty_cap": 0.30,
            "loyalty_cutoff_rank": 6, "loyalty_min_pct": 0.50, "loyalty_min_sector_size": 11,
            "loyalty_warmup_quarters": 4, "output_dir": str(BASE_DIR / "포트폴리오_백테스트결과_v2"),
        },
    },
}


def make_config(version: str = "v0", **overrides) -> BacktestConfig:
    """버전 프리셋 + 덮어쓸 값으로 설정을 만든다."""
    values = {**VERSION_PRESETS[version]["values"], **overrides}
    return BacktestConfig(**values)


# =============================================================================
# 2. 공통 유틸 / 설정 검증
# =============================================================================
def _read_csv_auto(path: str, **kwargs) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"CSV 인코딩을 확인할 수 없습니다: {path}")


def _to_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def _parse_date_series(col: pd.Series) -> pd.Series:
    raw = col.astype(str).str.replace(r"\.0$", "", regex=True).str.replace("-", "", regex=False).str.strip()
    dt = pd.to_datetime(raw, format="%Y%m%d", errors="coerce")
    if dt.isna().mean() > 0.5:
        dt = pd.to_datetime(col, errors="coerce")
    return dt


def _map_sector_name(raw_name: object) -> str:
    cleaned = str(raw_name).strip()
    return SECTOR_NAME_MAP.get(cleaned, cleaned)


def _norm_factor_key(name: object) -> str:
    key = str(name).strip().lower()
    for ch in (" ", "-", "/"):
        key = key.replace(ch, "_")
    while "__" in key:
        key = key.replace("__", "_")
    return key


def resolve_factor(name: object, factor_indicators: dict | None = None) -> str:
    names = list(factor_indicators or DEFAULT_FACTOR_INDICATORS)
    key = _norm_factor_key(name)
    for factor in names:
        if _norm_factor_key(factor) == key:
            return factor
    if key in _FACTOR_ALIASES:
        return _FACTOR_ALIASES[key]
    raise ValueError(f"알 수 없는 팩터 이름입니다: {name!r} (사용 가능: {names})")


def _scoring_spec_lookup() -> dict[str, tuple[bool, bool]]:
    return {col: (hib, pos) for specs in scoring.FACTOR_SPEC.values() for col, hib, pos in specs}


def indicator_direction(name: str, override: dict[str, int] | None = None) -> int:
    """1 = 높을수록 우수, -1 = 낮을수록 우수, 0 = 판단보류."""
    if override and name in override:
        return int(override[name])
    if name in ff.ADDED_INDICATOR_DIRECTIONS:
        return ff.ADDED_INDICATOR_DIRECTIONS[name]
    base = _scoring_spec_lookup().get(name)
    if base is not None:
        return 1 if base[0] else -1
    if name == "op_growth_yoy":
        return 1
    return 0


def build_factor_spec(cfg: BacktestConfig, log: LogFn = print) -> dict[str, list[tuple[str, bool, bool]]]:
    known = set(ff.INDICATOR_FUNCTIONS)
    base = _scoring_spec_lookup()
    spec, unknown, no_direction, seen = {}, [], [], {}
    for factor, indicators in cfg.factor_indicators.items():
        subs = []
        for name, enabled in indicators.items():
            if name not in known:
                unknown.append(f"{factor}.{name}")
                continue
            if not enabled:
                continue
            direction = indicator_direction(name, cfg.indicator_direction_override)
            if direction == 0:
                no_direction.append(f"{factor}.{name}")
                continue
            if name in seen:
                log(f"[안내] {name} 지표가 {seen[name]}와 {factor} 두 팩터에 모두 포함됩니다.")
            seen[name] = factor
            subs.append((name, direction > 0, base[name][1] if name in base else False))
        spec[factor] = subs
    if unknown:
        raise ValueError(f"factor_function에 없는 지표가 있습니다: {unknown}")
    if no_direction:
        raise ValueError(f"평가 방향이 '판단보류'인 지표를 켰습니다. 방향(1/-1)을 지정하거나 끄세요: {no_direction}")
    return spec


def get_score_config(cfg: BacktestConfig, log: LogFn = print) -> scoring.ScoreConfig:
    all_spec = build_factor_spec(cfg, log)
    fw = cfg.factor_weights
    source = list(cfg.active_factors) if cfg.active_factors is not None else (list(fw) if fw else list(scoring.FACTOR_SPEC))
    selected = list(dict.fromkeys(resolve_factor(f, cfg.factor_indicators) for f in source))
    if not selected:
        raise ValueError("최소 1개 이상의 활성 팩터를 지정해야 합니다.")
    if fw is None:
        raw_w = {f: 1.0 for f in selected}
    else:
        raw_w = {f: 0.0 for f in selected}
        for k, v in fw.items():
            canon = resolve_factor(k, cfg.factor_indicators)
            if canon not in raw_w:
                continue
            num = float(v) if v is not None else 0.0
            raw_w[canon] += max(num, 0.0) if np.isfinite(num) else 0.0
    empty = [f for f, w in raw_w.items() if w > 0 and not all_spec.get(f)]
    if empty:
        log(f"[안내] 켜진 세부지표가 없어 점수 계산에서 제외되는 팩터: {empty}")
    raw_w = {f: w for f, w in raw_w.items() if w > 0 and all_spec.get(f)}
    if not raw_w:
        raise ValueError("비중이 0보다 크고 세부지표가 켜진 활성 팩터가 없습니다.")
    total = sum(raw_w.values())
    weights = {f: w / total for f, w in raw_w.items()}
    return scoring.ScoreConfig(
        factor_spec={f: copy.deepcopy(all_spec[f]) for f in weights},
        factor_weights=weights,
        log_transform={**scoring.LOG_TRANSFORM, **EXTRA_LOG_TRANSFORM},
        winsor_override={**scoring.WINSOR_OVERRIDE, **EXTRA_WINSOR_OVERRIDE},
    )


def normalized_asset_weights(cfg: BacktestConfig) -> tuple[float, float]:
    sw, bw = max(float(cfg.stock_weight), 0.0), max(float(cfg.bond_weight), 0.0)
    if sw + bw <= 0:
        raise ValueError("주식·채권 비중의 합이 0보다 커야 합니다.")
    return sw / (sw + bw), bw / (sw + bw)


def normalized_tenor_weights(cfg: BacktestConfig) -> dict[str, float]:
    active = {str(k).strip(): float(v) for k, v in cfg.bond_tenor_weights.items() if float(v) > 0}
    if not active:
        raise ValueError("채권 만기 비중이 최소 1개 이상 0보다 커야 합니다.")
    tot = sum(active.values())
    return {k: v / tot for k, v in active.items()}


# =============================================================================
# 3. 데이터 로드
# =============================================================================
def special_indicator_cols() -> set[str]:
    """전용 점수에 필요한 df_input2 컬럼 (NAV·금융패널에서 따로 붙이는 지표 제외)."""
    fin = {i for ind in fin_fa.FACTORS.values() for i in ind} | {"pbr_ctrl", "roe"}
    fin -= {"earnings_yield_ctrl", "roe_pbr_spread"}
    hold = {i for ind in hold_fa.FACTORS.values() for i in ind} - hold_fa.NAV_INDICATORS
    return fin | hold


def needed_columns(cfg: BacktestConfig, score_cfg: scoring.ScoreConfig) -> frozenset[str]:
    cols = {"BAS_DD", "ISU_CD", "ISU_NM", "MKT_NM", "TDD_CLSPRC", "MKTCAP", "ACC_TRDVOL", "FLUC_RT", SECTOR_COL}
    cols |= score_cfg.indicator_cols
    if cfg.special_sector_scoring:
        cols |= special_indicator_cols()
    return frozenset(cols)


def load_panel(df_input_dir: str, needed: frozenset[str], log: LogFn = print) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(df_input_dir, "*_병합.csv")))
    if not files:
        raise FileNotFoundError(f"*_병합.csv 파일이 없습니다: {df_input_dir}")
    frames = []
    for f in files:
        try:
            df = _read_csv_auto(f, dtype={"BAS_DD": str, "ISU_CD": str}, usecols=lambda c: c in needed)
        except Exception as e:
            log(f"[경고] 파일 읽기 실패 ({os.path.basename(f)}): {e}")
            continue
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError("읽을 수 있는 종목 데이터가 없습니다.")
    panel = pd.concat(frames, ignore_index=True)
    missing = sorted(needed - set(panel.columns) - {"ACC_TRDVOL"})
    if missing:
        log(f"[경고] df_input2에 없는 컬럼 {len(missing)}개: {missing} (build_df_input2.py 재실행 필요)")
    if SECTOR_COL not in panel.columns:
        raise ValueError(f"업종 컬럼 '{SECTOR_COL}'이(가) df_input2에 없습니다.")
    panel["BAS_DD"] = pd.to_datetime(panel["BAS_DD"].astype(str).str.replace("-", "", regex=False),
                                     format="%Y%m%d", errors="coerce")
    panel = panel.dropna(subset=["BAS_DD", "ISU_CD"])
    sector = panel[SECTOR_COL].astype("string").str.strip()
    panel[SECTOR_COL] = sector.map(lambda x: _map_sector_name(x) if pd.notna(x) else x)
    panel = panel.drop_duplicates(["ISU_CD", "BAS_DD"], keep="last")
    return panel.sort_values("BAS_DD", kind="stable").reset_index(drop=True)


def attach_daily_columns(panel: pd.DataFrame, daily_dir: str, log: LogFn = print) -> pd.DataFrame:
    """일봉 파일의 ACC_TRDVOL, ACC_TRDVAL, FLUC_RT를 (종목코드, 일자) 기준으로 붙인다."""
    files = sorted(Path(daily_dir).rglob("*_일봉.csv"))
    if not files:
        raise FileNotFoundError(f"일봉 파일이 없습니다: {daily_dir}")
    cols = ["BAS_DD", "ISU_CD", "ACC_TRDVOL", "ACC_TRDVAL", "FLUC_RT"]
    daily = pd.concat([_read_csv_auto(str(f), usecols=cols, dtype=str) for f in files], ignore_index=True)
    daily["BAS_DD"] = _parse_date_series(daily["BAS_DD"])
    daily["_code"] = daily["ISU_CD"].str.strip().str.zfill(6)
    daily = daily.drop(columns="ISU_CD").drop_duplicates(["_code", "BAS_DD"], keep="last")

    out = panel.rename(columns={"FLUC_RT": "_FLUC_RT_BASE"}) if "FLUC_RT" in panel.columns else panel
    out = out.drop(columns=["ACC_TRDVOL", "ACC_TRDVAL"], errors="ignore")
    out = out.assign(_code=out["ISU_CD"].astype(str).str.strip().str.zfill(6))
    out = out.merge(daily, on=["_code", "BAS_DD"], how="left").drop(columns="_code")
    if "_FLUC_RT_BASE" in out.columns:
        out["FLUC_RT"] = _to_number(out["FLUC_RT"]).fillna(_to_number(out["_FLUC_RT_BASE"]))
        out = out.drop(columns="_FLUC_RT_BASE")
    matched = out["ACC_TRDVOL"].notna()
    log(f"      일봉 {len(files)}개 파일 병합: 일치율 {matched.mean():.1%}, "
        f"일봉이 전혀 없는 종목 {len(set(out['ISU_CD']) - set(out.loc[matched, 'ISU_CD']))}개")
    if matched.mean() < 0.9:
        log("[경고] 일치율이 낮아 거래정지 종목을 놓칠 수 있습니다.")
    if not matched.any():
        raise ValueError("panel과 일봉이 하나도 일치하지 않습니다.")
    return out


def apply_corporate_actions(ret: pd.DataFrame, panel: pd.DataFrame, csv_path: str | None, log: LogFn = print) -> pd.DataFrame:
    """주식교환 -> 승계종목 수익률 연결, 부실상장폐지 -> 가치 0, 그 외 상장폐지 -> 마지막 가격으로 현금화."""
    if not csv_path or not Path(csv_path).exists():
        log("[안내] 기업 이벤트 표가 없어 상장폐지 종목은 마지막 가격으로 현금화합니다.")
        return ret
    ca = _read_csv_auto(csv_path, dtype=str)
    ca["종목코드"] = ca["종목코드"].str.strip().str.zfill(6)
    ca["승계종목코드"] = ca["승계종목코드"].fillna("").str.strip()
    ret = ret.copy()
    vol = panel.assign(_v=_to_number(panel["ACC_TRDVOL"])).pivot(
        index="BAS_DD", columns="ISU_CD", values="_v").reindex(index=ret.index, columns=ret.columns)
    last_row = panel.groupby("ISU_CD")["BAS_DD"].max()

    def last_trade_date(code: str):
        if code in vol.columns:
            traded = vol[code][vol[code] > 0]
            if not traded.empty:
                return traded.index.max()
        moved = ret[code][ret[code].fillna(0) != 0] if code in ret.columns else pd.Series(dtype=float)
        return moved.index.max() if not moved.empty else None

    n_swap = n_bad = 0
    for _, r in ca[ca["유형"] == "주식교환"].sort_values("상장폐지일", ascending=False).iterrows():
        t, s = r["종목코드"], r["승계종목코드"].zfill(6)
        if t not in ret.columns or s not in ret.columns:
            continue
        cut = last_trade_date(t)
        if cut is None:
            continue
        after = ret.index > cut
        ret.loc[after, t] = ret.loc[after, s]
        n_swap += 1
    for _, r in ca[ca["유형"] == "부실상장폐지"].iterrows():
        t = r["종목코드"]
        if t not in ret.columns or t not in last_row.index:
            continue
        nxt = ret.index[ret.index > last_row[t]]
        if len(nxt):
            ret.loc[nxt[0], t] = -1.0
            ret.loc[nxt[1:], t] = np.nan
            n_bad += 1
    log(f"      기업 이벤트 반영: 주식교환 {n_swap}종목, 부실상장폐지 {n_bad}종목(가치 0)")
    return ret


@dataclass
class MarketData:
    """한 번 읽어 여러 백테스트에서 재사용하는 데이터 (Streamlit 캐시 단위)."""
    panel: pd.DataFrame
    px: pd.DataFrame
    ret: pd.DataFrame
    halted: pd.DataFrame
    present: pd.DataFrame
    trade_amt: pd.DataFrame
    names: pd.Series
    columns: frozenset[str]


def load_market_data(
    df_input_dir: str, daily_dir: str, corporate_actions_csv: str | None,
    needed: frozenset[str], price_ffill_limit: int = 20, suspicious_return: float = 0.30,
    log: LogFn = print,
) -> MarketData:
    log(f"[데이터] 종목 데이터 로드: {df_input_dir} (컬럼 {len(needed)}개)")
    panel = load_panel(df_input_dir, needed, log)
    panel = attach_daily_columns(panel, daily_dir, log)

    px = panel.pivot(index="BAS_DD", columns="ISU_CD", values="TDD_CLSPRC").sort_index()
    px = px.where(px > 0).ffill(limit=price_ffill_limit)
    ret = panel.assign(_r=_to_number(panel["FLUC_RT"]) / 100.0).pivot(
        index="BAS_DD", columns="ISU_CD", values="_r").reindex(index=px.index, columns=px.columns)
    ret = ret.fillna(px.pct_change(fill_method=None))
    n_sus = int((ret.abs() > suspicious_return).sum().sum())
    if n_sus:
        log(f"[경고] 일간 수익률 |{suspicious_return:.0%}| 초과 관측치 {n_sus}건 (수정주가 미반영 가능성)")
    ret = apply_corporate_actions(ret, panel, corporate_actions_csv, log)

    vol = panel.assign(_v=_to_number(panel["ACC_TRDVOL"])).pivot(index="BAS_DD", columns="ISU_CD", values="_v").sort_index()
    present = panel.assign(_p=1).pivot(index="BAS_DD", columns="ISU_CD", values="_p").sort_index().notna()
    trade_amt = panel.assign(_a=_to_number(panel["ACC_TRDVAL"])).pivot(index="BAS_DD", columns="ISU_CD", values="_a").sort_index()
    names = panel.drop_duplicates("ISU_CD", keep="last").set_index("ISU_CD")["ISU_NM"]
    log(f"      {panel['ISU_CD'].nunique()}개 종목, {panel['BAS_DD'].min().date()} ~ {panel['BAS_DD'].max().date()}")
    return MarketData(panel, px, ret, vol.eq(0), present, trade_amt, names, needed)


def load_bond_returns(csv_path: str, tenor_weights: dict[str, float]) -> pd.Series:
    df = _read_csv_auto(csv_path)
    date_col = "TIME" if "TIME" in df.columns else df.columns[0]
    dt = _parse_date_series(df[date_col])
    missing = [c for c in tenor_weights if c not in df.columns]
    if missing:
        raise ValueError(f"국고채 수익률 CSV에 없는 만기 컬럼: {missing} (현재: {df.columns.tolist()})")
    tenor_df = pd.DataFrame(index=dt)
    for col, w in tenor_weights.items():
        tenor_df[col] = _to_number(df[col]).to_numpy() * w
    tenor_df = tenor_df[~tenor_df.index.isna()]
    tenor_df = tenor_df[~tenor_df.index.duplicated(keep="last")].sort_index()
    avail = sum(tenor_df[c].notna().astype(float) * w for c, w in tenor_weights.items())
    return (tenor_df.sum(axis=1, skipna=True) / avail.replace(0.0, np.nan)).rename("BOND_RET").dropna()


def bond_tenor_columns(csv_path: str) -> list[str]:
    try:
        cols = list(_read_csv_auto(csv_path, nrows=0).columns)
    except Exception:
        return []
    return [c for c in cols if c != "TIME" and c != cols[0]]


def load_kospi_series(csv_path: str | None) -> pd.Series | None:
    if not csv_path or not Path(csv_path).is_file():
        return None
    df = _read_csv_auto(csv_path)
    if df.empty:
        return None
    date_col = next((c for c in ["기준일", "BAS_DD", "일자", "날짜", "Date", "date", "거래일", "기준일자"] if c in df.columns), df.columns[0])
    val_col = next((c for c in ["종가지수", "CLSPRC_IDX", "종가", "지수", "Close", "close", "TDD_CLSPRC", "KOSPI"]
                    if c in df.columns and c != date_col), df.columns[1] if len(df.columns) > 1 else None)
    if val_col is None:
        return None
    s = pd.Series(_to_number(df[val_col]).values, index=_parse_date_series(df[date_col]), name="KOSPI").dropna()
    s = s[~s.index.isna()]
    s = s[s > 0]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s if not s.empty else None


def _coerce_sector_weights(raw_obj) -> dict[str, float]:
    if raw_obj is None:
        return {}
    if isinstance(raw_obj, dict):
        cleaned: dict[str, float] = {}
        for k, v in raw_obj.items():
            if pd.notna(v) and float(v) > 0:
                name = _map_sector_name(k)
                cleaned[name] = cleaned.get(name, 0.0) + float(v)
        tot = sum(cleaned.values())
        return {k: v / tot for k, v in cleaned.items()} if tot > 0 else {}
    if isinstance(raw_obj, pd.DataFrame) and not raw_obj.empty:
        sec_col = next((c for c in ["산업명", "업종명", "sector", "Sector"] if c in raw_obj.columns), None)
        w_col = next((c for c in ["비중", "산업비중", "업종비중", "분기비중", "최종비중", "weight", "Weight"] if c in raw_obj.columns), None)
        if sec_col and w_col:
            grouped = _to_number(raw_obj[w_col]).groupby(raw_obj[sec_col].map(_map_sector_name)).sum()
            grouped = grouped[grouped > 0]
            tot = float(grouped.sum())
            if tot > 0:
                return {str(k): float(v / tot) for k, v in grouped.items()}
    return {}


def load_daily_sector_weights_csv(csv_path: str | None) -> dict[pd.Timestamp, dict[str, float]]:
    """일별 산업 비중 CSV(롱/와이드)를 {일자: {산업명: 비중}}으로. kospi_weight 계산이 비었을 때 대체용."""
    if not csv_path or not Path(csv_path).is_file():
        return {}
    df = _read_csv_auto(csv_path)
    if df.empty:
        return {}
    date_col = next((c for c in ["기준일자", "일자", "BAS_DD", "날짜", "기준일", "Date", "date"] if c in df.columns), df.columns[0])
    work = df.copy()
    work["_dt"] = _parse_date_series(work[date_col]).dt.normalize()
    work = work.dropna(subset=["_dt"])
    if any(c in df.columns for c in ["산업명", "업종명"]):
        return {pd.Timestamp(dt): _coerce_sector_weights(g) for dt, g in work.groupby("_dt") if _coerce_sector_weights(g)}
    sector_cols = [c for c in work.columns if c not in {date_col, "_dt"}]
    out = {}
    for _, row in work.iterrows():
        w = _coerce_sector_weights({c: pd.to_numeric(str(row[c]).replace(",", ""), errors="coerce") for c in sector_cols})
        if w:
            out[pd.Timestamp(row["_dt"])] = w
    return out


# =============================================================================
# 4. 종목 선정 (점수 / 거래 가능 필터 / 로열티 가산)
# =============================================================================
@dataclass
class _Ctx:
    cfg: BacktestConfig
    data: MarketData
    score_cfg: scoring.ScoreConfig
    daily_csv_map: dict
    log: LogFn


_SPECIAL_DATA: dict[str, object] = {}


def load_special_data(log: LogFn = print) -> None:
    """금융 패널(지배주주순이익 TTM)과 지주 NAV 지표를 한 번만 읽어 둔다."""
    if _SPECIAL_DATA:
        return
    fp = fin_fa.load_fin_panel()
    _SPECIAL_DATA["fin_ni"] = (fp.drop_duplicates(["BAS_DD", "ISU_CD"], keep="last")
                               .pivot(index="BAS_DD", columns="ISU_CD", values="ni_ctrl_ttm_억원").sort_index())
    nav = hold_fa.nav_indicator_frames()
    _SPECIAL_DATA["nav"] = nav
    _SPECIAL_DATA["nav_codes"] = set(next(iter(nav.values())).columns)
    log(f"      전용 점수 데이터: 금융 패널 {_SPECIAL_DATA['fin_ni'].shape[1]}종목, 지주 NAV {len(_SPECIAL_DATA['nav_codes'])}종목")


def _asof_row(frame: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    pos = frame.index.searchsorted(date, side="right") - 1
    return frame.iloc[pos] if pos >= 0 else pd.Series(dtype=float)


def sector_weights_for(ctx: _Ctx, date: pd.Timestamp) -> dict[str, float]:
    """kospi_weight.py 업종 비중 우선, 비어 있으면 일별 비중 CSV."""
    w = _coerce_sector_weights(get_sector_weights(date, ctx.data.panel, min_weight=ctx.cfg.min_sector_weight))
    if w:
        return w
    if ctx.daily_csv_map:
        d = date.normalize()
        if d in ctx.daily_csv_map:
            return ctx.daily_csv_map[d]
        prior = [x for x in ctx.daily_csv_map if x <= d]
        if prior:
            return ctx.daily_csv_map[max(prior)]
    ctx.log(f"[경고] {date.date()} 기준 업종 비중이 비어 있습니다.")
    return {}


def special_sector_scores(ctx: _Ctx, snap: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    cfg = ctx.cfg
    load_special_data(ctx.log)
    parts = []
    fin = snap[snap[SECTOR_COL].isin(cfg.financial_sectors)].set_index("ISU_CD")
    if not fin.empty:
        fin = fin.assign(ni_ctrl_ttm_억원=_asof_row(_SPECIAL_DATA["fin_ni"], date).reindex(fin.index))
        parts.append(fin_fa.score_snapshot(fin, weights=cfg.financial_factor_weights))
    hold = snap[snap[SECTOR_COL].isin(cfg.holding_sectors)].set_index("ISU_CD")
    if cfg.holding_require_nav:
        hold = hold[hold.index.isin(_SPECIAL_DATA["nav_codes"])]
    if not hold.empty:
        hold = hold.assign(**{k: _asof_row(v, date).reindex(hold.index) for k, v in _SPECIAL_DATA["nav"].items()})
        parts.append(hold_fa.score_snapshot(hold, weights=cfg.holding_factor_weights))
    cols = [SECTOR_COL, "ISU_CD", "ISU_NM", "MKTCAP", "z_total", "total_rank"]
    if not parts:
        return pd.DataFrame(columns=cols)
    out = pd.concat(parts).rename(columns={"F_Composite": "z_total"}).rename_axis("ISU_CD").reset_index()
    out = out.dropna(subset=["z_total"])
    out["total_rank"] = out.groupby(SECTOR_COL)["z_total"].rank(method="min", ascending=False)
    return out[cols]


def get_snapshot(ctx: _Ctx, date: pd.Timestamp) -> pd.DataFrame:
    panel = ctx.data.panel
    idx = np.searchsorted(panel["BAS_DD"].values, np.datetime64(date), side="right")
    sub = panel.iloc[:idx]
    if sub.empty:
        return sub
    snap = sub.drop_duplicates("ISU_CD", keep="last")
    return snap[(date - snap["BAS_DD"]).dt.days <= ctx.cfg.snapshot_max_stale_days].reset_index(drop=True)


def score_universe(ctx: _Ctx, date: pd.Timestamp) -> pd.DataFrame:
    """신호일 기준 전 종목 점수 (금융·지주 전용 점수 포함). z_total 내림차순."""
    snap = get_snapshot(ctx, date)
    if snap.empty:
        return pd.DataFrame()
    scored = scoring.compute_scores(snap, ctx.score_cfg).dropna(subset=["z_total"])
    if ctx.cfg.special_sector_scoring:
        special = special_sector_scores(ctx, snap, date)
        keep = [SECTOR_COL, "ISU_CD", "ISU_NM", "MKTCAP", "z_total", "total_rank"]
        general = scored[~scored[SECTOR_COL].isin(ctx.cfg.financial_sectors | ctx.cfg.holding_sectors)]
        scored = pd.concat([general.reindex(columns=keep), special], ignore_index=True)
        scored = scored.sort_values(["z_total", "MKTCAP"], ascending=[False, False], kind="stable")
    return scored


def filter_tradable(ctx: _Ctx, scored: pd.DataFrame, date: pd.Timestamp, exec_date: pd.Timestamp | None,
                    use_present: bool = True) -> pd.DataFrame:
    """업종 비중 대상 업종 + 신호일·체결일 모두 거래 가능한 종목만."""
    px, halted, present = ctx.data.px, ctx.data.halted, ctx.data.present
    sec_w = sector_weights_for(ctx, date)
    tradable = px.loc[date].notna() if date in px.index else pd.Series(dtype=bool)
    if date in halted.index:
        tradable = tradable & ~halted.loc[date].reindex(tradable.index, fill_value=False)
    if exec_date is not None:
        tradable = tradable & px.loc[exec_date].reindex(tradable.index).notna()
        tradable = tradable & ~halted.loc[exec_date].reindex(tradable.index, fill_value=False)
        if use_present and exec_date in present.index:
            tradable = tradable & present.loc[exec_date].reindex(tradable.index, fill_value=False)
    return scored[scored[SECTOR_COL].isin(list(sec_w)) & scored["ISU_CD"].isin(tradable[tradable].index)]


def sector_base_stats(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return scored.assign(base_rank=np.nan, base_pct=np.nan, sector_std=np.nan)
    g = scored.groupby(SECTOR_COL)["z_total"]
    return scored.assign(
        base_rank=g.rank(method="min", ascending=False),
        base_pct=g.rank(method="average", pct=True),
        sector_std=g.transform(lambda s: float(s.std(ddof=0)) if len(s) > 1 else np.nan),
    )


def loyalty_eligible(cfg: BacktestConfig, scored: pd.DataFrame) -> pd.Series:
    """하드컷오프: 기본 점수만으로 기준을 넘는 종목만 가산 대상."""
    ok = scored["sector_std"].gt(0)
    if cfg.loyalty_min_sector_size is not None:
        ok &= scored.groupby(SECTOR_COL)["z_total"].transform("size") >= cfg.loyalty_min_sector_size
    if cfg.loyalty_cutoff_rank is not None:
        ok &= scored["base_rank"] <= cfg.loyalty_cutoff_rank
    if cfg.loyalty_min_pct is not None:
        ok &= scored["base_pct"] >= cfg.loyalty_min_pct
    return ok


def streak_units(cfg: BacktestConfig, n: int) -> float:
    best = max([float(v) for k, v in cfg.loyalty_streak_bonus.items() if n >= int(k)], default=0.0)
    return min(best, cfg.loyalty_cap)


def update_streaks(cfg: BacktestConfig, state: dict, scored: pd.DataFrame) -> None:
    """이번 분기 상위권이면 연속 분기 +1, 아니면(또는 업종 변경) 0."""
    counts, new = state["counts"], {}
    for code, sec, rank in zip(scored["ISU_CD"], scored[SECTOR_COL], scored["base_rank"]):
        if rank <= cfg.loyalty_streak_top_rank:
            prev_n, prev_sec = counts.get(code, (0, None))
            new[code] = ((prev_n if prev_sec == sec else 0) + 1, sec)
    state["counts"] = new


def warm_up_streaks(ctx: _Ctx, state: dict, date: pd.Timestamp) -> None:
    """첫 정기 선정 전, 신호일보다 앞선 분기들의 점수로 연속 기록을 쌓는다 (미래 정보 미사용)."""
    state["warmed"] = True
    px, done = ctx.data.px, []
    for k in range(ctx.cfg.loyalty_warmup_quarters, 0, -1):
        wd = date - pd.DateOffset(months=ctx.cfg.rebalance_months * k)
        pos = px.index.searchsorted(wd, side="right") - 1
        if pos < 0:
            continue
        wd = px.index[pos]
        past = score_universe(ctx, wd)
        if past.empty:
            continue
        past = sector_base_stats(filter_tradable(ctx, past, wd, None, use_present=False))
        if past.empty:
            continue
        update_streaks(ctx.cfg, state, past)
        done.append(str(wd.date()))
    ctx.log(f"      [로열티 v2] 연속 기록 사전 계산: {', '.join(done) if done else '가능한 과거 분기 없음'}")


PICK_COLS = [SECTOR_COL, "ISU_CD", "ISU_NM", "z_total", "total_rank",
             "base_rank", "hold_q", "streak", "loyalty", "z_adj", "loyalty_pick"]


def select_portfolio(ctx: _Ctx, date: pd.Timestamp, exec_date: pd.Timestamp | None,
                     held_since: dict | None, streak_state: dict | None, update_streak: bool) -> pd.DataFrame:
    """업종별 Top-N 선정. loyalty_mode에 따라 기본 z에 가산점을 더한 z_adj로 순위를 매긴다."""
    cfg = ctx.cfg
    empty = pd.DataFrame(columns=PICK_COLS)
    scored = score_universe(ctx, date)
    if scored.empty:
        return empty
    scored = sector_base_stats(filter_tradable(ctx, scored, date, exec_date))
    if scored.empty:
        return empty

    hold_q = pd.Series(0, index=scored.index, dtype=int)
    streak = pd.Series(0, index=scored.index, dtype=int)
    units = pd.Series(0.0, index=scored.index)
    if cfg.loyalty_mode == "hold":
        if held_since:
            since = pd.to_datetime(scored["ISU_CD"].map(held_since))
            days = (date - since).dt.days
            hold_q = (days / (cfg.rebalance_months * 30.4375)).round().fillna(0).clip(lower=0).astype(int)
        units = (cfg.loyalty_per_quarter * hold_q).clip(upper=cfg.loyalty_cap)
    elif cfg.loyalty_mode == "streak" and streak_state is not None:
        if update_streak:  # 정기 선정일에만 갱신 (수시 리밸런싱은 직전 기록 사용)
            if not streak_state.get("warmed"):
                warm_up_streaks(ctx, streak_state, date)
            update_streaks(cfg, streak_state, scored)
        counts = streak_state["counts"]
        streak = pd.Series([counts[c][0] if c in counts and counts[c][1] == s else 0
                            for c, s in zip(scored["ISU_CD"], scored[SECTOR_COL])], index=scored.index, dtype=int)
        units = streak.map(lambda n: streak_units(cfg, n)).astype(float)

    if cfg.loyalty_mode == "off":
        loyalty = pd.Series(0.0, index=scored.index)
    else:
        loyalty = (units.where(loyalty_eligible(cfg, scored), 0.0) * scored["sector_std"]).fillna(0.0)
    scored = scored.assign(hold_q=hold_q, streak=streak, loyalty=loyalty)
    scored["z_adj"] = scored["z_total"] + scored["loyalty"]

    base_top = scored.groupby(SECTOR_COL, sort=False)["z_total"].rank(method="first", ascending=False)
    scored = scored.assign(base_top=base_top <= cfg.top_n_per_sector)
    scored = scored.sort_values("z_adj", ascending=False, kind="stable")  # 가산 0이면 원래 순서
    picks = scored.groupby(SECTOR_COL, sort=False).head(cfg.top_n_per_sector)
    picks = picks.assign(loyalty_pick=~picks["base_top"])
    return picks[PICK_COLS].reset_index(drop=True)


# =============================================================================
# 5. 비중 배분 / 리밸런싱 보조
# =============================================================================
def target_sector_weights(sectors: list[str], sec_w: dict[str, float]) -> dict[str, float]:
    w = {s: float(sec_w.get(s, 0.0)) for s in sectors}
    total = sum(w.values())
    return {s: 1.0 / len(sectors) for s in sectors} if total <= 0 else {s: v / total for s, v in w.items()}


def sector_score_shares(cfg: BacktestConfig, scores: pd.Series) -> np.ndarray:
    n = len(scores)
    s = pd.to_numeric(scores, errors="coerce").to_numpy(dtype=float)
    if n == 0:
        return np.array([], dtype=float)
    if np.isnan(s).any() or float(np.max(s) - np.min(s)) <= 1e-12:
        return np.full(n, 1.0 / n)
    span = float(np.max(s) - np.min(s))
    shifted = (s - np.min(s)) + cfg.score_floor_ratio * span
    total = float(np.sum(shifted))
    return shifted / total if np.isfinite(total) and total > 0 else np.full(n, 1.0 / n)


def allocate_stocks(cfg: BacktestConfig, picks: pd.DataFrame, sector_targets: dict[str, float], stock_budget: float):
    holdings, sector_of = {}, {}
    for sector, g in picks.groupby(SECTOR_COL, sort=False):
        sec_budget = stock_budget * float(sector_targets[sector])
        shares = (sector_score_shares(cfg, g["z_total"]) if cfg.sector_stock_weighting == "score"
                  else np.full(len(g), 1.0 / len(g)))
        for code, share in zip(g["ISU_CD"], shares):
            holdings[code] = sec_budget * float(share)
            sector_of[code] = sector
    return holdings, sector_of


def find_next_scheduled_date(dates: pd.DatetimeIndex, current_pos: int, next_rebal: pd.Period):
    for idx in range(current_pos, len(dates)):
        if pd.Period(dates[idx], "M") >= next_rebal:
            return dates[idx]
    return None


def is_within_pre_rebal_window(cfg: BacktestConfig, current_date, current_pos, scheduled_date, dates) -> bool:
    if scheduled_date is None or cfg.pre_rebal_replace_days < 0 or scheduled_date < current_date:
        return False
    if cfg.pre_rebal_replace_unit == "trading":
        sched_pos = int(np.searchsorted(dates.values, np.datetime64(scheduled_date), side="left"))
        return max(0, sched_pos - current_pos) <= cfg.pre_rebal_replace_days
    return (scheduled_date.normalize() - current_date.normalize()).days <= cfg.pre_rebal_replace_days


def rebalance_cost_breakdown(cfg: BacktestConfig, old: dict, new: dict) -> dict[str, float]:
    buy = sell = slip = 0.0
    for k in set(old) | set(new):
        diff = float(new.get(k, 0.0)) - float(old.get(k, 0.0))
        if diff > 0:
            buy += diff * cfg.buy_cost
            slip += diff * cfg.slippage
        elif diff < 0:
            sell += -diff * cfg.sell_cost
            slip += -diff * cfg.slippage
    return {"buy_fee": buy, "sell_fee": sell, "slippage_fee": slip, "total_cost": buy + sell + slip}


def apply_liquidity_limit(old: dict, new: dict, limits: dict, value: float):
    """주문금액(new - old)을 종목별 한도로 자른다. (체결 후 보유, 제한 종목수, 미체결 금액)"""
    out, count, unfilled = {}, 0, 0.0
    for t in set(old) | set(new):
        before, target = old.get(t, 0.0), new.get(t, 0.0)
        diff = target - before
        limit = limits.get(t, np.inf)
        if abs(diff) > limit:
            count += 1
            unfilled += abs(diff) - limit
            target = before + float(np.sign(diff)) * limit
        if target > 1e-12:
            out[t] = target
    over = sum(out.values()) - value
    buys = {t: v - old.get(t, 0.0) for t, v in out.items() if v > old.get(t, 0.0)}
    if over > 0 and buys:
        keep = max(1.0 - over / sum(buys.values()), 0.0)
        for t, amt in buys.items():
            out[t] = old.get(t, 0.0) + amt * keep
    return {t: v for t, v in out.items() if v > 1e-12}, count, unfilled


def stock_status(code: str, date: pd.Timestamp, data: MarketData) -> str:
    if not bool(data.present.at[date, code]):
        return "데이터없음"
    return "거래정지" if bool(data.halted.at[date, code]) else "정상"


def add_holding_period_check(hold_df: pd.DataFrame, data: MarketData, dates: pd.DatetimeIndex) -> pd.DataFrame:
    if hold_df.empty:
        return hold_df
    regular = sorted(hold_df.loc[hold_df["이벤트"].isin(REGULAR_EVENTS), "리밸런싱일"].unique())
    halt_days, missing_days, until = [], [], []
    for d, code in zip(hold_df["리밸런싱일"], hold_df["종목코드"]):
        end = next((pd.Timestamp(x) for x in regular if x > d), dates[-1])
        window = dates[(dates > d) & (dates <= end)]
        halt_days.append(int(data.halted.loc[window, code].sum()))
        missing_days.append(int((~data.present.loc[window, code]).sum()))
        until.append(end)
    return hold_df.assign(확인종료일=until, 보유기간_정지일수=halt_days, 보유기간_일봉없는일수=missing_days)


def build_final_holdings(data: MarketData, last_date, stock_holdings, bond_value, value, held_since) -> pd.DataFrame:
    listed = set(data.panel.loc[data.panel["BAS_DD"] == last_date, "ISU_CD"])
    rows = []
    for code, amt in stock_holdings.items():
        if amt <= 0:
            continue
        status = "데이터없음" if code not in listed else ("거래정지" if bool(data.halted.at[last_date, code]) else "정상")
        rows.append({"기준일": last_date.date(), "종목코드": code, "보유종목": data.names.get(code, code),
                     "비중": amt / value if value > 0 else 0.0, "현재 거래정지 상태": status,
                     "시작 보유일자": held_since[code].date()})
    rows.sort(key=lambda r: r["비중"], reverse=True)
    if bond_value > 0:
        rows.append({"기준일": last_date.date(), "종목코드": "", "보유종목": "국고채", "비중": bond_value / value,
                     "현재 거래정지 상태": "-", "시작 보유일자": ""})
    return pd.DataFrame(rows)


def _pick_val(scores: pd.DataFrame, col: str, code: str):
    return scores[col].get(code, np.nan) if (not scores.empty and col in scores.columns) else np.nan


# =============================================================================
# 6. 백테스트 루프
# =============================================================================
@dataclass
class BacktestResult:
    config: BacktestConfig
    daily: pd.DataFrame
    rebal: pd.DataFrame
    holdings: pd.DataFrame
    final_holdings: pd.DataFrame
    benchmark: pd.Series | None
    stats: pd.DataFrame
    yearly: pd.DataFrame
    score_desc: str = ""
    weights: pd.DataFrame = field(default_factory=pd.DataFrame)  # 일별 종목·채권 비중 이력 (롱 포맷)


def run_backtest(cfg: BacktestConfig, data: MarketData, log: LogFn = print,
                 progress: Callable[[float, str], None] | None = None) -> BacktestResult:
    score_cfg = get_score_config(cfg, log)
    missing = needed_columns(cfg, score_cfg) - data.columns
    if missing:
        raise ValueError(f"불러온 데이터에 없는 컬럼이 있습니다(데이터를 다시 불러오세요): {sorted(missing)}")
    stock_w_target, bond_w_target = normalized_asset_weights(cfg)
    bond_ret_series = load_bond_returns(cfg.bond_ret_csv, normalized_tenor_weights(cfg))
    ctx = _Ctx(cfg, data, score_cfg, load_daily_sector_weights_csv(cfg.daily_sector_weight_csv), log)
    px, ret, halted, present, names = data.px, data.ret, data.halted, data.present, data.names
    avg_amt = data.trade_amt.rolling(cfg.liquidity_window, min_periods=1).mean()

    start = pd.Timestamp(cfg.start_date)
    end = pd.Timestamp(cfg.end_date) if cfg.end_date else ret.index.max()
    dates = ret.index[(ret.index >= start) & (ret.index <= end)]
    if len(dates) == 0:
        raise ValueError(f"{cfg.start_date} 이후 가격 데이터가 없습니다.")
    bond_ret_aligned = bond_ret_series.reindex(dates).fillna(0.0)
    log(f"[백테스트] {dates[0].date()} ~ {dates[-1].date()} | 팩터 {score_cfg.describe()} | 로열티 {cfg.loyalty_mode}")

    stock_holdings: dict[str, float] = {}
    sector_of: dict[str, str] = {}
    stock_share_in_sleeve: dict[str, float] = {}
    sector_targets_in_stock: dict[str, float] = {}
    bond_value, value, started = 0.0, 1.0, False
    next_rebal = pd.Period(dates[0], "M")
    daily, rebal_log, hold_log = [], [], []
    weight_log: list[tuple] = []  # (일자, 업종, 종목코드, 종목명, 비중(전체))
    signal_asset_drift, signal_sector_drift = 0.0, 0.0
    held_since: dict[str, pd.Timestamp] = {}
    streak_state = {"counts": {}, "warmed": cfg.loyalty_warmup_quarters <= 0}

    for pos, d in enumerate(dates):
        if progress and (pos % 20 == 0 or pos == len(dates) - 1):
            progress((pos + 1) / len(dates), f"{d.date()} 처리 중 ({pos + 1}/{len(dates)})")
        full_pos = ret.index.get_loc(d)
        if full_pos == 0:
            continue
        signal_d = ret.index[full_pos - 1]
        prev_value = value
        max_sector_drift = asset_drift = np.nan
        event, replaced_sched_date, turnover = "", pd.NaT, np.nan

        if started:
            r_stk = ret.loc[d].reindex(list(stock_holdings)).fillna(0.0)
            for t in list(stock_holdings):
                stock_holdings[t] *= 1.0 + float(r_stk[t])
            bond_value *= 1.0 + float(bond_ret_aligned.loc[d])
            stock_total = sum(stock_holdings.values())
            value = stock_total + bond_value
            prev_value = daily[-1]["value"]
            asset_drift = abs((stock_total / value if value > 0 else 0.0) - stock_w_target)
            if stock_total > 0 and sector_targets_in_stock:
                sec_val = defaultdict(float)
                for t, v in stock_holdings.items():
                    sec_val[sector_of[t]] += v
                max_sector_drift = max(abs(sec_val.get(s, 0.0) / stock_total - sector_targets_in_stock.get(s, 0.0))
                                       for s in set(sec_val) | set(sector_targets_in_stock))
            else:
                max_sector_drift = 0.0

        old_sector_of = dict(sector_of)
        old_codes = set(stock_holdings)
        selected = pd.DataFrame(columns=["ISU_CD", "z_total", "total_rank"])
        new_stock_hold = new_bond_val = None
        ad_hoc_triggered = started and (signal_asset_drift > cfg.asset_drift_threshold
                                        or signal_sector_drift > cfg.drift_threshold)
        scheduled_due = pd.Period(d, "M") >= next_rebal
        replace_scheduled = False
        if ad_hoc_triggered and not scheduled_due:
            sched_dt = find_next_scheduled_date(dates, pos, next_rebal)
            if is_within_pre_rebal_window(cfg, d, pos, sched_dt, dates):
                replace_scheduled = True
                replaced_sched_date = sched_dt if sched_dt is not None else pd.NaT

        if scheduled_due or replace_scheduled:
            picks = select_portfolio(ctx, signal_d, d, held_since, streak_state, update_streak=True)
            if picks.empty:
                if started:
                    log(f"[경고] {d.date()} 종목 선정 실패 — 기존 보유 유지, 다음 분기로 넘김")
                    next_rebal = pd.Period(d, "M") + cfg.rebalance_months
            else:
                sectors = sorted(picks[SECTOR_COL].unique())
                sector_targets_in_stock = target_sector_weights(sectors, sector_weights_for(ctx, signal_d))
                new_stock_hold, new_sector_of = allocate_stocks(cfg, picks, sector_targets_in_stock, value * stock_w_target)
                new_bond_val = value * bond_w_target
                total_stk = sum(new_stock_hold.values())
                stock_share_in_sleeve = {k: (v / total_stk) if total_stk > 0 else 0.0 for k, v in new_stock_hold.items()}
                sector_of = new_sector_of
                if not started:
                    event = "최초 편입"
                    next_rebal = pd.Period(d, "M") + cfg.rebalance_months
                elif replace_scheduled:
                    event = "정기대체 리밸런싱"
                    next_rebal = next_rebal + cfg.rebalance_months
                else:
                    event = "분기 리밸런싱"
                    next_rebal = pd.Period(d, "M") + cfg.rebalance_months
                selected = picks

        elif ad_hoc_triggered:
            stock_budget = value * stock_w_target
            sec_w = sector_weights_for(ctx, signal_d)
            kept = [t for t in stock_holdings if sector_of[t] in sec_w]
            kept_sectors = {sector_of[t] for t in kept}
            new_picks = pd.DataFrame(columns=[SECTOR_COL, "ISU_CD", "z_total"])
            if set(sec_w) - kept_sectors:  # 보유 종목이 없는 대상 업종은 새로 선정
                picks = select_portfolio(ctx, signal_d, d, held_since, streak_state, update_streak=False)
                new_picks = picks[~picks[SECTOR_COL].isin(kept_sectors)]
                selected = new_picks
            sectors = sorted(kept_sectors | set(new_picks[SECTOR_COL]))
            if sectors:
                sector_targets_in_stock = target_sector_weights(sectors, sec_w)
                sec_share = defaultdict(float)
                for t in kept:
                    sec_share[sector_of[t]] += stock_share_in_sleeve[t]
                new_stock_hold = {t: stock_budget * sector_targets_in_stock[sector_of[t]]
                                  * stock_share_in_sleeve[t] / sec_share[sector_of[t]] for t in kept}
                if not new_picks.empty:
                    added, added_sector_of = allocate_stocks(cfg, new_picks, sector_targets_in_stock, stock_budget)
                    new_stock_hold.update(added)
                    sector_of.update(added_sector_of)
                stock_share_in_sleeve = {t: v / stock_budget for t, v in new_stock_hold.items()}
            new_bond_val = value * bond_w_target
            event = "자산군편차 리밸런싱" if signal_asset_drift > cfg.asset_drift_threshold else "업종편차 리밸런싱"

        # 거래정지 보유 종목은 현재 금액 그대로 고정
        frozen: dict[str, float] = {}
        if new_stock_hold is not None and new_bond_val is not None:
            frozen = {t: v for t, v in stock_holdings.items() if bool(halted.at[d, t])}
            if frozen:
                sector_of.update({t: old_sector_of[t] for t in frozen})
                others = {t: v for t, v in new_stock_hold.items() if t not in frozen}
                for sec in {sector_of[t] for t in frozen}:
                    budget = sum(v for t, v in new_stock_hold.items() if sector_of[t] == sec)
                    stuck = sum(v for t, v in frozen.items() if sector_of[t] == sec)
                    same = [t for t in others if sector_of[t] == sec]
                    cur = sum(others[t] for t in same)
                    for t in same:
                        others[t] *= max(budget - stuck, 0.0) / cur if cur > 0 else 0.0
                others = {t: v for t, v in others.items() if v > 0}
                room = max(sum(new_stock_hold.values()) - sum(frozen.values()), 0.0)
                tot = sum(others.values())
                new_stock_hold = {t: v * room / tot for t, v in others.items()} if tot > 0 else {}
                new_stock_hold.update(frozen)
                new_bond_val = max(min(new_bond_val, value - sum(new_stock_hold.values())), 0.0)

        limited, unfilled = 0, 0.0
        if new_stock_hold is not None and new_bond_val is not None:
            sector_of = {**old_sector_of, **sector_of}
            if cfg.max_participation is not None:
                limits = {}
                for t in (set(stock_holdings) | set(new_stock_hold)) - set(frozen):
                    if bool(present.at[signal_d, t]) and pd.notna(avg_amt.at[signal_d, t]):
                        limits[t] = cfg.max_participation * float(avg_amt.at[signal_d, t]) / cfg.initial_capital
                new_stock_hold, limited, unfilled = apply_liquidity_limit(stock_holdings, new_stock_hold, limits, value)
                if limited:  # 미체결 금액은 채권(대기자금)에
                    new_bond_val = max(value - sum(new_stock_hold.values()), 0.0)
            if frozen or limited:
                total_stk = sum(new_stock_hold.values())
                stock_share_in_sleeve = {t: v / total_stk for t, v in new_stock_hold.items()} if total_stk > 0 else {}
                targets = defaultdict(float)
                for t, share in stock_share_in_sleeve.items():
                    targets[sector_of[t]] += share
                sector_targets_in_stock = dict(targets)

        if new_stock_hold is not None and new_bond_val is not None:
            old_map = {**stock_holdings, "__BOND__": bond_value}
            new_map = {**new_stock_hold, "__BOND__": new_bond_val}
            fees = rebalance_cost_breakdown(cfg, old_map, new_map)
            cost = fees["total_cost"]
            traded_amt = sum(abs(float(new_map.get(k, 0.0)) - float(old_map.get(k, 0.0))) for k in set(old_map) | set(new_map))
            turnover = traded_amt / value if value > 0 else 0.0
            net_value = max(value - cost, 0.0)
            frozen_amt = sum(frozen.values())
            movable = value - frozen_amt
            scale = max(net_value - frozen_amt, 0.0) / movable if movable > 0 else 0.0
            stock_holdings = {t: v if t in frozen else v * scale for t, v in new_stock_hold.items()}
            bond_value = new_bond_val * scale
            value = net_value
            started = True
            held_since = {t: held_since.get(t, d) for t, v in stock_holdings.items() if v > 0}

            total_stk = sum(stock_holdings.values())
            sector_sum = defaultdict(float)
            for t, v in stock_holdings.items():
                sector_sum[sector_of[t]] += v
            scores = selected.set_index("ISU_CD") if not selected.empty else pd.DataFrame()
            for code, amt in sorted(stock_holdings.items(), key=lambda kv: (sector_of[kv[0]], -kv[1])):
                if event not in REGULAR_EVENTS and code in old_codes:
                    continue
                kind = ("정지유지" if code in frozen else "신규" if code not in old_codes
                        else "유지" if code in scores.index else "매도미완료")
                hold_log.append({
                    "리밸런싱일": d, "신호일": signal_d, "분기": str(pd.Period(d, "Q")), "이벤트": event,
                    "편입구분": kind, SECTOR_COL: sector_of[code], "종목코드": code, "종목명": names.get(code, code),
                    "종합Z": _pick_val(scores, "z_total", code), "종합순위": _pick_val(scores, "total_rank", code),
                    "업종내기본순위": _pick_val(scores, "base_rank", code),
                    "보유분기": _pick_val(scores, "hold_q", code), "연속상위분기": _pick_val(scores, "streak", code),
                    "로열티가산": _pick_val(scores, "loyalty", code), "조정Z": _pick_val(scores, "z_adj", code),
                    "로열티편입": _pick_val(scores, "loyalty_pick", code),
                    "업종비중(주식내)": sector_sum[sector_of[code]] / total_stk,
                    "종목비중(주식내)": amt / total_stk, "종목비중(전체)": amt / value,
                    "당일 거래정지 상태": stock_status(code, d, data),
                })
            rebal_log.append({
                "일자": d, "분기": str(pd.Period(d, "Q")), "구분": event, "대체된정기일": replaced_sched_date,
                "신호일": signal_d, "자산군편차": asset_drift, "최대업종편차": max_sector_drift,
                "직전최대편차": max(signal_asset_drift, signal_sector_drift), "회전율": turnover,
                "편입종목수": len(stock_holdings), "편입업종수": len(sector_targets_in_stock),
                "로열티편입수": int(selected["loyalty_pick"].astype(bool).sum())
                if (not selected.empty and "loyalty_pick" in selected.columns) else 0,
                "매수비용": fees["buy_fee"], "매도비용": fees["sell_fee"], "슬리피지비용": fees["slippage_fee"],
                "비용": cost, "유동성제한종목수": limited,
                "미체결비중": unfilled / (value + cost) if value + cost > 0 else 0.0,
            })

        if event:
            signal_asset_drift, signal_sector_drift = 0.0, 0.0
        elif started:
            signal_asset_drift, signal_sector_drift = asset_drift, max_sector_drift

        if started:
            stock_total_now = sum(stock_holdings.values())
            daily.append({
                "일자": d, "value": value,
                "주식비중": stock_total_now / value if value > 0 else np.nan,
                "채권비중": bond_value / value if value > 0 else np.nan,
                "일수익률": value / prev_value - 1.0 if prev_value > 0 else 0.0,
                "자산군편차": asset_drift, "최대업종편차": max_sector_drift, "이벤트": event,
            })
            if value > 0:
                for t, v in stock_holdings.items():
                    if v > 0:
                        weight_log.append((d, sector_of.get(t, "기타"), t, names.get(t, t), v / value))
                if bond_value > 0:
                    weight_log.append((d, BOND_SECTOR, "", "국고채", bond_value / value))

    if not daily:
        raise ValueError("백테스트 기간 동안 편입된 종목이 없습니다. 업종 비중·기간·점수 결측을 확인하세요.")

    daily_df = pd.DataFrame(daily).set_index("일자")
    hold_df = add_holding_period_check(pd.DataFrame(hold_log), data, dates)
    weights_df = pd.DataFrame(weight_log, columns=WEIGHT_COLS)
    final_df = build_final_holdings(data, dates[-1], stock_holdings, bond_value, value, held_since)
    benchmark = build_benchmark_value(cfg, load_kospi_series(cfg.kospi_csv), bond_ret_series, daily_df.index)
    stats = {"포트폴리오": perf_stats(daily_df["value"], cfg.risk_free_rate)}
    if benchmark is not None:
        stats["벤치마크"] = perf_stats(benchmark, cfg.risk_free_rate)
    if progress:
        progress(1.0, "완료")
    return BacktestResult(cfg, daily_df, pd.DataFrame(rebal_log), hold_df, final_df, benchmark,
                          pd.DataFrame(stats), yearly_stats(daily_df["value"], benchmark), score_cfg.describe(),
                          weights_df)


# =============================================================================
# 7. 성과 지표 / 벤치마크 / 저장
# =============================================================================
def perf_stats(value: pd.Series, rf: float = 0.0, initial: float = 1.0) -> dict[str, float]:
    """초기자산 대비 성과. 최초 편입 비용이 수익률과 낙폭에 포함된다."""
    s = value.dropna()
    keys = ["누적수익률", "연환산수익률(CAGR)", "연환산변동성", "샤프", "최대낙폭(MDD)"]
    if len(s) < 2:
        return dict.fromkeys(keys, np.nan)
    r = s / s.shift(1, fill_value=initial) - 1.0
    years = (s.index[-1] - s.index[0]).days / 365.25
    vol = r.std() * np.sqrt(252)
    return {
        "누적수익률": s.iloc[-1] / initial - 1.0,
        "연환산수익률(CAGR)": (s.iloc[-1] / initial) ** (1 / years) - 1.0 if years > 0 else np.nan,
        "연환산변동성": vol,
        "샤프": (r.mean() * 252 - rf) / vol if vol > 0 else np.nan,
        "최대낙폭(MDD)": (s / s.cummax().clip(lower=initial) - 1.0).min(),
    }


def yearly_stats(value: pd.Series, benchmark: pd.Series | None) -> pd.DataFrame:
    series = {"포트폴리오": value}
    if benchmark is not None:
        series["벤치마크"] = benchmark.reindex(value.index)
    table: dict[int, dict] = defaultdict(dict)
    for name, s in series.items():
        base = 1.0
        for year, g in s.groupby(s.index.year):
            path = np.concatenate([[base], g.to_numpy()])
            table[year]["시작일"] = g.index[0].date()
            table[year]["종료일"] = g.index[-1].date()
            table[year][f"{name} 수익률"] = path[-1] / base - 1.0
            table[year][f"{name} MDD"] = (path / np.maximum.accumulate(path) - 1.0).min()
            base = path[-1]
    out = pd.DataFrame.from_dict(table, orient="index").rename_axis("연도")
    if benchmark is not None:
        out["알파"] = out["포트폴리오 수익률"] - out["벤치마크 수익률"]
    return out


def build_benchmark_value(cfg: BacktestConfig, kospi_px, bond_ret_series, index) -> pd.Series | None:
    """KOSPI : 채권을 목표 비중으로 매일 고정한 혼합 벤치마크."""
    if kospi_px is None or kospi_px.empty or len(index) == 0:
        return None
    aligned = kospi_px.reindex(kospi_px.index.union(index)).ffill().reindex(index)
    if aligned.dropna().empty:
        return None
    sw, bw = normalized_asset_weights(cfg)
    rets = sw * aligned.pct_change(fill_method=None).fillna(0.0) + bw * bond_ret_series.reindex(index).fillna(0.0)
    rets.iloc[0] = 0.0
    return (1.0 + rets).cumprod().rename("Benchmark")


def save_result(res: BacktestResult, out_dir: str | None = None) -> Path:
    """원본 backtester.py와 같은 이름으로 CSV를 저장한다."""
    out = Path(out_dir or res.config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = res.daily.copy()
    d["누적수익률"] = d["value"] - 1.0
    if res.benchmark is not None:
        d["벤치마크누적수익률"] = res.benchmark - 1.0
    d.to_csv(out / "포트폴리오_일별성과.csv", encoding="utf-8-sig")
    res.rebal.to_csv(out / "포트폴리오_리밸런싱이력.csv", index=False, encoding="utf-8-sig")
    res.holdings.to_csv(out / "포트폴리오_분기별편입종목.csv", index=False, encoding="utf-8-sig")
    res.stats.to_csv(out / "포트폴리오_성과요약.csv", encoding="utf-8-sig")
    res.yearly.to_csv(out / "포트폴리오_연도별성과.csv", encoding="utf-8-sig")
    res.final_holdings.to_csv(out / "포트폴리오_최종보유종목.csv", index=False, encoding="utf-8-sig")
    if not res.weights.empty:
        res.weights.to_csv(out / WEIGHTS_CSV, index=False, encoding="utf-8-sig")
    pd.Series(res.config.to_dict(), dtype=object).to_csv(out / "설정.csv", encoding="utf-8-sig", header=["값"])
    return out


def run_from_config(cfg: BacktestConfig, log: LogFn = print, progress=None) -> BacktestResult:
    """데이터 로드부터 백테스트까지 한 번에 (명령줄용)."""
    score_cfg = get_score_config(cfg, log)
    data = load_market_data(cfg.df_input_dir, cfg.daily_dir, cfg.corporate_actions_csv,
                            needed_columns(cfg, score_cfg), cfg.price_ffill_limit, cfg.suspicious_return, log)
    return run_backtest(cfg, data, log, progress)


def main() -> None:
    ap = argparse.ArgumentParser(description="통합 백테스트 (v0/v1/v2)")
    ap.add_argument("--version", choices=list(VERSION_PRESETS), default="v0")
    ap.add_argument("--start")
    ap.add_argument("--end")
    args = ap.parse_args()
    overrides = {k: v for k, v in {"start_date": args.start, "end_date": args.end}.items() if v}
    cfg = make_config(args.version, **overrides)
    res = run_from_config(cfg)
    shown = res.stats.copy().astype(object)
    for idx in shown.index:
        shown.loc[idx] = [(f"{v:.2f}" if idx == "샤프" else f"{v:.2%}") if pd.notna(v) else "N/A" for v in res.stats.loc[idx]]
    print(shown.to_string())
    print(f"저장 위치: {save_result(res)}")


# =============================================================================
# 8. Streamlit 페이지: 포트폴리오 비중 변화 (streamlit run app.py)
#    - 섹터 원그래프 + 날짜 슬라이더, 섹터 조각 클릭 시 그 섹터의 종목 원그래프
#    - 데이터: save_result()가 저장한 포트폴리오_일별비중.csv
# =============================================================================
RESULT_DIRS = {
    "v0 기본": BASE_DIR / "포트폴리오_백테스트결과",
    "v1 보유 가산": BASE_DIR / "포트폴리오_백테스트결과_v1",
    "v2 연속 상위 누진": BASE_DIR / "포트폴리오_백테스트결과_v2",
}
VERSION_KEYS = {"v0 기본": "v0", "v1 보유 가산": "v1", "v2 연속 상위 누진": "v2"}
FREQ = {"리밸런싱일만": None, "월말": "ME", "주말": "W-FRI", "매일": "D"}
SECTOR_SEL_KEY = "selected_sector"
_load_weights = None  # streamlit 캐시를 씌운 로더 (render 시 생성)


# -----------------------------------------------------------------------------
def _load_weights_raw(path: str, mtime: float) -> pd.DataFrame:  # mtime: 파일이 바뀌면 캐시 무효화
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"종목코드": str})
    df["일자"] = pd.to_datetime(df["일자"])
    df["종목명"] = df["종목명"].fillna(df["종목코드"])
    return df


def _run_and_save(version: str) -> None:
    """app.py 백테스트를 실행하고 결과를 저장한다 (팩터 모듈·데이터가 있어야 함)."""
    import streamlit as st

    log_box = st.empty()
    bar = st.progress(0.0)
    logs: list[str] = []

    def log(msg: str) -> None:
        logs.append(msg)
        log_box.code("\n".join(logs[-8:]))

    res = run_from_config(make_config(version), log=log,
                                 progress=lambda p, m: bar.progress(min(p, 1.0), text=m))
    save_result(res)


def _snapshot_dates(dates: pd.DatetimeIndex, rebal_dates: pd.DatetimeIndex, freq: str | None) -> list[pd.Timestamp]:
    """슬라이더에 올릴 날짜. 각 구간의 마지막 거래일 + 첫날·마지막날."""
    if freq is None:
        picked = rebal_dates if len(rebal_dates) else dates[:1]
    elif freq == "D":
        picked = dates
    else:
        picked = pd.Series(dates, index=dates).resample(freq).last().dropna()
    return sorted(set(pd.DatetimeIndex(picked)) | {dates[0], dates[-1]})


def _sector_colors(sectors: list[str]) -> dict[str, str]:
    """날짜가 바뀌어도 섹터 색이 그대로 유지되도록 고정 매핑."""
    import plotly.express as px

    palette = px.colors.qualitative.Set3 + px.colors.qualitative.Pastel + px.colors.qualitative.Set2
    others = sorted(s for s in sectors if s != BOND_SECTOR)
    colors = {s: palette[i % len(palette)] for i, s in enumerate(others)}
    colors[BOND_SECTOR] = "#B0B0B0"
    return colors


def _on_sector_click() -> None:
    import streamlit as st

    points = st.session_state["sector_pie"].selection.get("points", [])
    if not points:
        return
    p = points[0]
    label = p.get("label")
    if label is None and p.get("customdata"):
        cd = p["customdata"]
        label = cd[0] if isinstance(cd, list) else cd
    if label is None:
        idx = p.get("point_number", p.get("point_index"))
        sectors = st.session_state.get("_pie_sectors", [])
        label = sectors[idx] if idx is not None and idx < len(sectors) else None
    if label is not None:
        st.session_state[SECTOR_SEL_KEY] = label


def render_portfolio_page() -> None:
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st

    global _load_weights
    if _load_weights is None:
        _load_weights = st.cache_data(show_spinner="비중 이력을 읽는 중...")(_load_weights_raw)
    st.set_page_config(page_title="포트폴리오 비중 변화", page_icon=":material/pie_chart:", layout="wide")



    # -----------------------------------------------------------------------------
    # 사이드바: 데이터 선택
    # -----------------------------------------------------------------------------
    st.title("포트폴리오 비중 변화")

    with st.sidebar:
        st.header("데이터")
        version_label = st.selectbox("백테스트 버전", list(RESULT_DIRS))
        folder = Path(st.text_input("결과 폴더", str(RESULT_DIRS[version_label])))
        csv_path = folder / WEIGHTS_CSV
        if st.button("백테스트 실행 후 저장", icon=":material/play_arrow:",
                     help="app.py로 백테스트를 돌려 비중 이력을 새로 만듭니다. 시간이 걸릴 수 있습니다."):
            try:
                _run_and_save(VERSION_KEYS[version_label])
                st.cache_data.clear()
                st.rerun()
            except Exception as e:  # 모듈·데이터가 없는 환경 등
                st.error(f"백테스트 실행 실패: {e}")

    if not csv_path.is_file():
        st.info(f"`{csv_path}` 파일이 없습니다. 사이드바의 **백테스트 실행 후 저장**을 누르거나, "
                f"app.py의 `save_result()`로 결과를 저장한 폴더를 지정하세요.", icon=":material/info:")
        return

    weights = _load_weights(str(csv_path), csv_path.stat().st_mtime)
    rebal_csv = folder / "포트폴리오_리밸런싱이력.csv"
    rebal_dates = (pd.DatetimeIndex(pd.read_csv(rebal_csv, encoding="utf-8-sig", usecols=["일자"])["일자"])
                   if rebal_csv.is_file() else pd.DatetimeIndex([]))

    with st.sidebar:
        st.header("표시 옵션")
        freq_label = st.segmented_control("슬라이더 간격", list(FREQ), default="월말")
        include_bond = st.toggle("채권 포함", value=True)
        basis_total = st.toggle("종목 그래프를 전체 대비 비중으로", value=False,
                                help="끄면 선택한 섹터 안에서의 비중(합 100%)으로 보여줍니다.")

    all_dates = pd.DatetimeIndex(sorted(weights["일자"].unique()))
    slider_dates = _snapshot_dates(all_dates, rebal_dates[rebal_dates.isin(all_dates)], FREQ[freq_label or "월말"])
    colors = _sector_colors(weights[SECTOR_COL].unique().tolist())

    # -----------------------------------------------------------------------------
    # 시간 슬라이더
    # -----------------------------------------------------------------------------
    date = st.select_slider(
        "기준일 (좌우로 드래그)",
        options=slider_dates,
        value=slider_dates[-1],
        format_func=lambda d: d.strftime("%Y-%m-%d"),
    )

    day = weights[weights["일자"] == date]
    if not include_bond:
        day = day[day[SECTOR_COL] != BOND_SECTOR]
    if day.empty:
        st.warning("이 날짜에는 보유 종목이 없습니다.")
        return

    by_sector = day.groupby(SECTOR_COL, as_index=False).agg(비중=("비중", "sum"), 종목수=("종목코드", "size"))
    # 섹터 순서를 고정(이름순, 채권 맨 뒤)해 슬라이더를 움직여도 조각 위치가 크게 튀지 않게 한다
    by_sector["_order"] = by_sector[SECTOR_COL].eq(BOND_SECTOR)
    by_sector = by_sector.sort_values(["_order", SECTOR_COL]).drop(columns="_order").reset_index(drop=True)
    share = by_sector["비중"] / by_sector["비중"].sum()

    # 선택한 섹터가 이 날짜에 없으면 해제
    if st.session_state.get(SECTOR_SEL_KEY) not in set(by_sector[SECTOR_COL]):
        st.session_state[SECTOR_SEL_KEY] = None
    selected = st.session_state[SECTOR_SEL_KEY]

    # -----------------------------------------------------------------------------
    # 원그래프
    # -----------------------------------------------------------------------------
    st.session_state["_pie_sectors"] = by_sector[SECTOR_COL].tolist()

    c1, c2, c3 = st.columns(3)
    c1.metric("기준일", date.strftime("%Y-%m-%d"))
    c2.metric("보유 섹터 수", f"{(by_sector[SECTOR_COL] != BOND_SECTOR).sum()}개")
    c3.metric("보유 종목 수", f"{(day[SECTOR_COL] != BOND_SECTOR).sum()}개")

    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.subheader("섹터별 비중")
            st.caption("조각을 클릭하면 오른쪽에 그 섹터의 종목 구성이 나옵니다.")
            pulls = [0.08 if s == selected else 0 for s in by_sector[SECTOR_COL]]
            fig = go.Figure(go.Pie(
                labels=by_sector[SECTOR_COL], values=share, customdata=by_sector[[SECTOR_COL, "종목수"]].values,
                sort=False, direction="clockwise", hole=0.35, pull=pulls,
                marker=dict(colors=[colors[s] for s in by_sector[SECTOR_COL]], line=dict(color="white", width=1)),
                textinfo="label+percent", textposition="inside", insidetextorientation="radial",
                hovertemplate="<b>%{label}</b><br>비중 %{percent}<br>종목 %{customdata[1]}개<extra></extra>",
            ))
            fig.update_layout(height=520, margin=dict(t=10, b=10, l=10, r=10), showlegend=False,
                              uniformtext=dict(minsize=10, mode="hide"))
            st.plotly_chart(fig, key="sector_pie", on_select=_on_sector_click, selection_mode="points",
                            width="stretch")

            # 클릭이 잘 안 될 때를 위한 보조 선택
            st.pills("섹터 선택", by_sector[SECTOR_COL].tolist(), key=SECTOR_SEL_KEY)

    with right:
        with st.container(border=True):
            if not selected:
                st.subheader("종목 구성")
                st.info("왼쪽 원그래프에서 섹터를 클릭하세요.", icon=":material/touch_app:")
            else:
                stocks = day[day[SECTOR_COL] == selected].sort_values("비중", ascending=False)
                sec_total = stocks["비중"].sum()
                port_total = day["비중"].sum()
                stocks = stocks.assign(섹터내비중=stocks["비중"] / sec_total, 전체비중=stocks["비중"] / port_total)
                st.subheader(f"{selected} 종목 구성")
                st.caption(f"섹터 비중 {sec_total / port_total:.1%} · {len(stocks)}종목")

                vals = stocks["전체비중"] if basis_total else stocks["섹터내비중"]
                if basis_total:  # 전체 대비로 볼 때는 나머지를 회색 '기타 섹터'로 채운다
                    labels = stocks["종목명"].tolist() + ["(다른 섹터)"]
                    vals = vals.tolist() + [1 - sec_total / port_total]
                    cd = stocks[["종목코드", "섹터내비중", "전체비중"]].values.tolist() + [["", None, 1 - sec_total / port_total]]
                else:
                    labels = stocks["종목명"].tolist()
                    cd = stocks[["종목코드", "섹터내비중", "전체비중"]].values.tolist()
                base = colors[selected]
                stock_colors = px.colors.n_colors(px.colors.hex_to_rgb(base) if base.startswith("#") else
                                                  px.colors.unlabel_rgb(base), (70, 70, 90), max(len(stocks), 2) + 2)
                stock_colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in stock_colors][:len(stocks)]
                if basis_total:
                    stock_colors.append("#EEEEEE")
                sfig = go.Figure(go.Pie(
                    labels=labels, values=vals, customdata=cd, sort=False, direction="clockwise", hole=0.35,
                    marker=dict(colors=stock_colors, line=dict(color="white", width=1)),
                    textinfo="label+percent", textposition="inside",
                    hovertemplate="<b>%{label}</b> %{customdata[0]}<br>섹터 내 %{customdata[1]:.1%}"
                                  "<br>전체 %{customdata[2]:.2%}<extra></extra>",
                ))
                sfig.update_layout(height=520, margin=dict(t=10, b=10, l=10, r=10), showlegend=False,
                                   uniformtext=dict(minsize=10, mode="hide"))
                st.plotly_chart(sfig, key="stock_pie", width="stretch")

                st.dataframe(
                    stocks[["종목코드", "종목명", "섹터내비중", "전체비중"]],
                    hide_index=True, width="stretch",
                    column_config={
                        "섹터내비중": st.column_config.ProgressColumn("섹터 내 비중", format="percent", min_value=0, max_value=1),
                        "전체비중": st.column_config.NumberColumn("전체 비중", format="percent"),
                    },
                )

    # -----------------------------------------------------------------------------
    # 섹터 비중 추이 (현재 기준일 표시)
    # -----------------------------------------------------------------------------
    with st.expander("섹터 비중 추이 전체 보기", icon=":material/stacked_line_chart:"):
        hist = weights if include_bond else weights[weights[SECTOR_COL] != BOND_SECTOR]
        hist = hist[hist["일자"].isin(slider_dates)].groupby(["일자", SECTOR_COL])["비중"].sum().unstack(fill_value=0)
        hist = hist.div(hist.sum(axis=1), axis=0)
        area = px.area(hist, x=hist.index, y=hist.columns, color_discrete_map=colors,
                       labels={"value": "비중", "x": "일자", SECTOR_COL: "섹터"})
        area.add_vline(x=date, line_dash="dash", line_color="black")
        area.update_layout(height=420, yaxis_tickformat=".0%", margin=dict(t=10, b=10), hovermode="x unified")
        st.plotly_chart(area, width="stretch")


def _running_in_streamlit() -> bool:
    try:
        from streamlit import runtime
        return runtime.exists()
    except ImportError:
        return False


if __name__ == "__main__":
    if _running_in_streamlit():
        render_portfolio_page()
    else:
        main()
