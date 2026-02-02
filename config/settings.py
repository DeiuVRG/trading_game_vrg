"""
Configurări globale pentru sistemul de trading competitiv.
Conține toate constantele și parametrii jocului.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
from datetime import date


# =============================================================================
# PARAMETRI JUCĂTORI
# =============================================================================

MIN_PLAYERS = 2
MAX_PLAYERS = 10
INITIAL_CAPITAL = 100_000.0  # $100,000 per jucător


# =============================================================================
# SEGMENTARE DATE (CRUCIAL pentru validare reală)
# =============================================================================

@dataclass
class DataSegments:
    """Definirea segmentelor de date pentru train/validation/test."""
    TRAINING_START: date = date(2015, 1, 1)
    TRAINING_END: date = date(2019, 12, 31)

    VALIDATION_START: date = date(2020, 1, 1)
    VALIDATION_END: date = date(2021, 12, 31)

    TEST_START: date = date(2022, 1, 1)
    TEST_END: date = date(2023, 12, 31)


DATA_SEGMENTS = DataSegments()


# =============================================================================
# COSTURI DE TRANZACȚIONARE (REALISTE)
# =============================================================================

@dataclass
class TransactionCosts:
    """Costuri de tranzacționare realiste."""
    COMMISSION_PERCENT: float = 0.001      # 0.1% per tranzacție
    COMMISSION_FIXED: float = 1.0          # Minim $1 per tranzacție
    SPREAD_PERCENT: float = 0.0005         # 0.05% bid-ask spread
    SLIPPAGE_BASE: float = 0.0003          # 0.03% slippage de bază
    MARKET_IMPACT_FACTOR: float = 0.01     # Factor impact piață


TRANSACTION_COSTS = TransactionCosts()


# =============================================================================
# CONSTRÂNGERI DE LICHIDITATE
# =============================================================================

@dataclass
class LiquidityConstraints:
    """Constrângeri de lichiditate pentru ordine."""
    MAX_PERCENT_DAILY_VOLUME: float = 0.01  # Max 1% din volumul zilnic
    PRICE_DETERIORATION_PER_DAY: float = 0.002  # 0.2% deteriorare preț/zi


LIQUIDITY_CONSTRAINTS = LiquidityConstraints()


# =============================================================================
# REGULI DE TRANZACȚIONARE
# =============================================================================

@dataclass
class TradingRules:
    """Reguli de tranzacționare pentru jucători."""
    MIN_TRADES_PER_MONTH: int = 1          # Minimum 1 tranzacție/lună
    MAX_TRADES_PER_MONTH: int = 50         # Maximum 50 tranzacții/lună (anti-overtrading)
    MAX_POSITIONS: int = 20                # Maximum 20 poziții simultane
    MIN_INDICATORS: int = 3                # Minimum 3 indicatori
    MAX_INDICATORS: int = 20               # Maximum 20 indicatori


TRADING_RULES = TradingRules()


# =============================================================================
# PARAMETRI TEMPORALI JOC
# =============================================================================

@dataclass
class GameParameters:
    """Parametri temporali ai jocului."""
    VALIDATION_MONTHS: int = 24            # 24 luni competiție
    EVALUATION_FREQUENCY: str = "monthly"  # Evaluare lunară
    RECALIBRATION_FREQUENCY: int = 3       # Recalibrare la fiecare 3 luni
    MAX_RECALIBRATIONS: int = 8            # Maximum 8 recalibrări
    MAX_WEIGHT_SHIFT: float = 0.30         # Maximum 30% schimbare pondere


GAME_PARAMETERS = GameParameters()


# =============================================================================
# REGULI DE ELIMINARE
# =============================================================================

@dataclass
class EliminationRules:
    """Reguli pentru eliminarea jucătorilor."""
    ELIMINATION_THRESHOLD: float = 0.20    # 20% distanță față de penultim
    MIN_PLAYERS_FOR_ELIMINATION: int = 3   # Nu elimina dacă rămân doar 2
    CATASTROPHIC_DRAWDOWN: float = 0.50    # Eliminare dacă pierde > 50%
    MIN_EQUITY_THRESHOLD: float = 50_000   # Equity minim $50,000


ELIMINATION_RULES = EliminationRules()


# =============================================================================
# METRICI DE EVALUARE
# =============================================================================

@dataclass
class MetricsConfig:
    """Configurare pentru calculul metricilor."""
    RISK_FREE_RATE: float = 0.02           # 2% rată fără risc anuală
    TRADING_DAYS_PER_YEAR: int = 252       # Zile de trading/an

    # Praguri pentru metrici
    GOOD_SHARPE: float = 1.0
    EXCELLENT_SHARPE: float = 2.0
    GOOD_CALMAR: float = 0.5
    GOOD_PROFIT_FACTOR: float = 1.5
    ACCEPTABLE_MAX_DRAWDOWN: float = -0.25  # -25%

    # Ponderi scor compozit
    SHARPE_WEIGHT: float = 0.25
    SORTINO_WEIGHT: float = 0.25
    CALMAR_WEIGHT: float = 0.20
    WIN_RATE_WEIGHT: float = 0.15
    PROFIT_FACTOR_WEIGHT: float = 0.15

    # Normalizare
    SHARPE_NORMALIZER: float = 2.0
    SORTINO_NORMALIZER: float = 2.5
    CALMAR_NORMALIZER: float = 1.0
    PROFIT_FACTOR_NORMALIZER: float = 2.0


METRICS_CONFIG = MetricsConfig()


# =============================================================================
# PENALIZARE COMPLEXITATE
# =============================================================================

COMPLEXITY_PENALTIES: Dict[Tuple[int, int], float] = {
    (0, 5): 0.00,      # 0-5 indicatori: fără penalizare
    (6, 10): 0.05,     # 6-10 indicatori: 5% penalizare
    (11, 15): 0.10,    # 11-15 indicatori: 10% penalizare
    (16, 20): 0.15,    # 16-20 indicatori: 15% penalizare
}


# =============================================================================
# REGIMURI DE PIAȚĂ
# =============================================================================

@dataclass
class MarketRegimes:
    """Praguri pentru identificarea regimurilor de piață."""
    BULL_MARKET_THRESHOLD: float = 0.15    # Trend > +15% anual
    BEAR_MARKET_THRESHOLD: float = -0.10   # Trend < -10% anual
    HIGH_VOLATILITY_VIX: float = 25        # VIX > 25
    LOW_VOLATILITY_VIX: float = 15         # VIX < 15

    # Ponderi scor multi-regim
    AVERAGE_WEIGHT: float = 0.60
    WORST_CASE_WEIGHT: float = 0.40


MARKET_REGIMES = MarketRegimes()


# =============================================================================
# SCOR FINAL (TEST SET)
# =============================================================================

@dataclass
class FinalScoreWeights:
    """Ponderi pentru scorul final pe test set."""
    TEST_PERFORMANCE: float = 0.40         # 40% performanță test set
    STATISTICAL_SIGNIFICANCE: float = 0.25  # 25% semnificație statistică
    BEATS_MARKET: float = 0.20             # 20% bate piața
    STRESS_TEST: float = 0.15              # 15% supraviețuire stress test


FINAL_SCORE_WEIGHTS = FinalScoreWeights()


# =============================================================================
# VALIDARE STATISTICĂ
# =============================================================================

@dataclass
class StatisticalValidation:
    """Parametri pentru validare statistică."""
    BOOTSTRAP_ITERATIONS: int = 1000       # Număr iterații bootstrap
    CONFIDENCE_LEVEL: float = 0.95         # Nivel de încredere 95%
    P_VALUE_THRESHOLD: float = 0.05        # Prag p-value


STATISTICAL_VALIDATION = StatisticalValidation()


# =============================================================================
# SCENARII STRESS TEST
# =============================================================================

STRESS_SCENARIOS: Dict[str, Dict] = {
    'financial_crisis_2008': {
        'period': '2008-09 to 2009-03',
        'sp500_return': -0.40,
        'duration_months': 6
    },
    'covid_crash_2020': {
        'period': '2020-02 to 2020-03',
        'sp500_return': -0.34,
        'duration_months': 1
    },
    'dot_com_burst_2000': {
        'period': '2000-03 to 2002-10',
        'sp500_return': -0.49,
        'duration_months': 31
    }
}

STRESS_TEST_SURVIVAL_THRESHOLD: float = -0.50  # Max DD < -50% pentru supraviețuire


# =============================================================================
# DATE EXTERNE
# =============================================================================

@dataclass
class ExternalDataLimits:
    """Limite pentru date externe."""
    MAX_SOURCES_PER_PLAYER: int = 10       # Maximum 10 surse externe
    MAX_DATA_SIZE_GB: float = 1.0          # Maximum 1GB date externe


EXTERNAL_DATA_LIMITS = ExternalDataLimits()

ALLOWED_EXTERNAL_SOURCE_TYPES: List[str] = [
    'news',
    'financial_reports',
    'sentiment',
    'economic',
    'other'
]


# =============================================================================
# INDICATORI TEHNICI DISPONIBILI
# =============================================================================

AVAILABLE_INDICATORS: Dict[str, List[str]] = {
    'TREND': [
        'SMA',              # Simple Moving Average
        'EMA',              # Exponential Moving Average
        'MACD',             # Moving Average Convergence Divergence
        'ADX',              # Average Directional Index
        'PARABOLIC_SAR',    # Parabolic SAR
        'AROON',            # Aroon Indicator
    ],
    'MOMENTUM': [
        'RSI',              # Relative Strength Index
        'STOCHASTIC',       # Stochastic Oscillator
        'WILLIAMS_R',       # Williams %R
        'ROC',              # Rate of Change
        'CCI',              # Commodity Channel Index
        'MFI',              # Money Flow Index
    ],
    'VOLATILITY': [
        'BOLLINGER_BANDS',  # Bollinger Bands
        'ATR',              # Average True Range
        'STD_DEV',          # Standard Deviation
        'KELTNER_CHANNELS', # Keltner Channels
    ],
    'VOLUME': [
        'OBV',              # On-Balance Volume
        'VOLUME_SMA',       # Volume SMA
        'VWAP',             # Volume Weighted Average Price
        'CMF',              # Chaikin Money Flow
    ]
}


# =============================================================================
# LOGGING
# =============================================================================

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL = "INFO"
LOG_FILE = "trading_game.log"
