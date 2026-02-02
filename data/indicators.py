"""
Calculator pentru indicatori tehnici.
Implementează toți indicatorii disponibili în joc.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple
from dataclasses import dataclass


@dataclass
class IndicatorParams:
    """Parametri pentru un indicator."""
    name: str
    params: Dict


class TechnicalIndicators:
    """
    Calculator pentru indicatori tehnici.

    Suportă indicatori de:
    - Trend (SMA, EMA, MACD, ADX, etc.)
    - Momentum (RSI, Stochastic, Williams %R, etc.)
    - Volatilitate (Bollinger Bands, ATR, etc.)
    - Volum (OBV, VWAP, CMF, etc.)
    """

    # =========================================================================
    # INDICATORI DE TREND
    # =========================================================================

    @staticmethod
    def sma(data: pd.Series, period: int = 20) -> pd.Series:
        """
        Simple Moving Average.

        Args:
            data: Serie de prețuri (de obicei Close)
            period: Perioada medie mobilă

        Returns:
            Serie cu SMA
        """
        return data.rolling(window=period).mean()

    @staticmethod
    def ema(data: pd.Series, period: int = 20) -> pd.Series:
        """
        Exponential Moving Average.

        Args:
            data: Serie de prețuri
            period: Perioada EMA

        Returns:
            Serie cu EMA
        """
        return data.ewm(span=period, adjust=False).mean()

    @staticmethod
    def macd(
        data: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Moving Average Convergence Divergence.

        Args:
            data: Serie de prețuri
            fast: Perioada EMA rapidă
            slow: Perioada EMA lentă
            signal: Perioada liniei de semnal

        Returns:
            Tuple (macd_line, signal_line, histogram)
        """
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()

        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    @staticmethod
    def adx(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Average Directional Index.

        Măsoară puterea trend-ului (nu direcția).

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            period: Perioada ADX

        Returns:
            Serie cu ADX
        """
        # True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Directional Movement
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

        # Smoothed values
        atr = pd.Series(tr).rolling(window=period).mean()
        plus_di = 100 * pd.Series(plus_dm).rolling(window=period).mean() / atr
        minus_di = 100 * pd.Series(minus_dm).rolling(window=period).mean() / atr

        # ADX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()

        return adx

    @staticmethod
    def parabolic_sar(
        high: pd.Series,
        low: pd.Series,
        af_start: float = 0.02,
        af_increment: float = 0.02,
        af_max: float = 0.2
    ) -> pd.Series:
        """
        Parabolic SAR (Stop and Reverse).

        Args:
            high: Prețuri High
            low: Prețuri Low
            af_start: Acceleration factor inițial
            af_increment: Incrementul AF
            af_max: AF maxim

        Returns:
            Serie cu SAR
        """
        length = len(high)
        sar = np.zeros(length)
        trend = np.zeros(length)  # 1 = up, -1 = down
        ep = np.zeros(length)  # Extreme Point
        af = np.zeros(length)

        # Inițializare
        trend[0] = 1
        sar[0] = low.iloc[0]
        ep[0] = high.iloc[0]
        af[0] = af_start

        for i in range(1, length):
            if trend[i-1] == 1:  # Uptrend
                sar[i] = sar[i-1] + af[i-1] * (ep[i-1] - sar[i-1])
                sar[i] = min(sar[i], low.iloc[i-1], low.iloc[i-2] if i > 1 else low.iloc[i-1])

                if low.iloc[i] < sar[i]:  # Reverse to downtrend
                    trend[i] = -1
                    sar[i] = ep[i-1]
                    ep[i] = low.iloc[i]
                    af[i] = af_start
                else:
                    trend[i] = 1
                    if high.iloc[i] > ep[i-1]:
                        ep[i] = high.iloc[i]
                        af[i] = min(af[i-1] + af_increment, af_max)
                    else:
                        ep[i] = ep[i-1]
                        af[i] = af[i-1]
            else:  # Downtrend
                sar[i] = sar[i-1] + af[i-1] * (ep[i-1] - sar[i-1])
                sar[i] = max(sar[i], high.iloc[i-1], high.iloc[i-2] if i > 1 else high.iloc[i-1])

                if high.iloc[i] > sar[i]:  # Reverse to uptrend
                    trend[i] = 1
                    sar[i] = ep[i-1]
                    ep[i] = high.iloc[i]
                    af[i] = af_start
                else:
                    trend[i] = -1
                    if low.iloc[i] < ep[i-1]:
                        ep[i] = low.iloc[i]
                        af[i] = min(af[i-1] + af_increment, af_max)
                    else:
                        ep[i] = ep[i-1]
                        af[i] = af[i-1]

        return pd.Series(sar, index=high.index)

    @staticmethod
    def aroon(high: pd.Series, low: pd.Series, period: int = 25) -> Tuple[pd.Series, pd.Series]:
        """
        Aroon Indicator.

        Args:
            high: Prețuri High
            low: Prețuri Low
            period: Perioada Aroon

        Returns:
            Tuple (aroon_up, aroon_down)
        """
        aroon_up = pd.Series(index=high.index, dtype=float)
        aroon_down = pd.Series(index=low.index, dtype=float)

        for i in range(period, len(high)):
            high_window = high.iloc[i-period:i+1]
            low_window = low.iloc[i-period:i+1]

            days_since_high = period - high_window.argmax()
            days_since_low = period - low_window.argmin()

            aroon_up.iloc[i] = ((period - days_since_high) / period) * 100
            aroon_down.iloc[i] = ((period - days_since_low) / period) * 100

        return aroon_up, aroon_down

    # =========================================================================
    # INDICATORI DE MOMENTUM
    # =========================================================================

    @staticmethod
    def rsi(data: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index.

        Args:
            data: Serie de prețuri
            period: Perioada RSI

        Returns:
            Serie cu RSI (0-100)
        """
        delta = data.diff()

        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)

        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    @staticmethod
    def stochastic(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        k_period: int = 14,
        d_period: int = 3
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Stochastic Oscillator.

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            k_period: Perioada %K
            d_period: Perioada %D

        Returns:
            Tuple (%K, %D)
        """
        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()

        stoch_k = 100 * (close - lowest_low) / (highest_high - lowest_low)
        stoch_d = stoch_k.rolling(window=d_period).mean()

        return stoch_k, stoch_d

    @staticmethod
    def williams_r(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Williams %R.

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            period: Perioada

        Returns:
            Serie cu Williams %R (-100 to 0)
        """
        highest_high = high.rolling(window=period).max()
        lowest_low = low.rolling(window=period).min()

        wr = -100 * (highest_high - close) / (highest_high - lowest_low)

        return wr

    @staticmethod
    def roc(data: pd.Series, period: int = 12) -> pd.Series:
        """
        Rate of Change.

        Args:
            data: Serie de prețuri
            period: Perioada

        Returns:
            Serie cu ROC (procent)
        """
        return ((data - data.shift(period)) / data.shift(period)) * 100

    @staticmethod
    def cci(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 20
    ) -> pd.Series:
        """
        Commodity Channel Index.

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            period: Perioada

        Returns:
            Serie cu CCI
        """
        typical_price = (high + low + close) / 3
        sma_tp = typical_price.rolling(window=period).mean()
        mean_deviation = typical_price.rolling(window=period).apply(
            lambda x: np.abs(x - x.mean()).mean()
        )

        cci = (typical_price - sma_tp) / (0.015 * mean_deviation)

        return cci

    @staticmethod
    def mfi(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        volume: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Money Flow Index.

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            volume: Volume
            period: Perioada

        Returns:
            Serie cu MFI (0-100)
        """
        typical_price = (high + low + close) / 3
        money_flow = typical_price * volume

        tp_diff = typical_price.diff()
        positive_flow = money_flow.where(tp_diff > 0, 0)
        negative_flow = money_flow.where(tp_diff < 0, 0)

        positive_mf = positive_flow.rolling(window=period).sum()
        negative_mf = negative_flow.rolling(window=period).sum()

        mfi = 100 - (100 / (1 + positive_mf / negative_mf))

        return mfi

    # =========================================================================
    # INDICATORI DE VOLATILITATE
    # =========================================================================

    @staticmethod
    def bollinger_bands(
        data: pd.Series,
        period: int = 20,
        std_dev: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Bollinger Bands.

        Args:
            data: Serie de prețuri
            period: Perioada
            std_dev: Numărul de deviații standard

        Returns:
            Tuple (upper_band, middle_band, lower_band)
        """
        middle = data.rolling(window=period).mean()
        std = data.rolling(window=period).std()

        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)

        return upper, middle, lower

    @staticmethod
    def atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 14
    ) -> pd.Series:
        """
        Average True Range.

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            period: Perioada

        Returns:
            Serie cu ATR
        """
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()

        return atr

    @staticmethod
    def std_dev(data: pd.Series, period: int = 20) -> pd.Series:
        """
        Standard Deviation.

        Args:
            data: Serie de prețuri
            period: Perioada

        Returns:
            Serie cu deviația standard
        """
        return data.rolling(window=period).std()

    @staticmethod
    def keltner_channels(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        period: int = 20,
        multiplier: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Keltner Channels.

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            period: Perioada
            multiplier: Multiplicatorul ATR

        Returns:
            Tuple (upper, middle, lower)
        """
        middle = close.ewm(span=period, adjust=False).mean()
        atr = TechnicalIndicators.atr(high, low, close, period)

        upper = middle + (multiplier * atr)
        lower = middle - (multiplier * atr)

        return upper, middle, lower

    # =========================================================================
    # INDICATORI DE VOLUM
    # =========================================================================

    @staticmethod
    def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """
        On-Balance Volume.

        Args:
            close: Prețuri Close
            volume: Volume

        Returns:
            Serie cu OBV
        """
        direction = np.sign(close.diff())
        obv = (direction * volume).cumsum()

        return obv

    @staticmethod
    def volume_sma(volume: pd.Series, period: int = 20) -> pd.Series:
        """
        Volume Simple Moving Average.

        Args:
            volume: Volume
            period: Perioada

        Returns:
            Serie cu Volume SMA
        """
        return volume.rolling(window=period).mean()

    @staticmethod
    def vwap(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        volume: pd.Series
    ) -> pd.Series:
        """
        Volume Weighted Average Price.

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            volume: Volume

        Returns:
            Serie cu VWAP
        """
        typical_price = (high + low + close) / 3
        vwap = (typical_price * volume).cumsum() / volume.cumsum()

        return vwap

    @staticmethod
    def cmf(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        volume: pd.Series,
        period: int = 20
    ) -> pd.Series:
        """
        Chaikin Money Flow.

        Args:
            high: Prețuri High
            low: Prețuri Low
            close: Prețuri Close
            volume: Volume
            period: Perioada

        Returns:
            Serie cu CMF (-1 to 1)
        """
        mf_multiplier = ((close - low) - (high - close)) / (high - low)
        mf_volume = mf_multiplier * volume

        cmf = mf_volume.rolling(window=period).sum() / volume.rolling(window=period).sum()

        return cmf


class IndicatorCalculator:
    """
    Calculator centralizat pentru indicatori tehnici.
    Folosit de Crupier pentru a furniza indicatori jucătorilor.
    """

    def __init__(self):
        self.ti = TechnicalIndicators()

    def calculeaza_indicator(
        self,
        indicator: str,
        df: pd.DataFrame,
        params: Optional[Dict] = None
    ) -> Union[pd.Series, Tuple[pd.Series, ...]]:
        """
        Calculează un indicator specific.

        Args:
            indicator: Numele indicatorului
            df: DataFrame cu OHLCV
            params: Parametri opționali

        Returns:
            Serie sau tuple de serii cu indicatorul calculat
        """
        params = params or {}

        # Mapare indicatori la funcții
        indicator_map = {
            # Trend
            'SMA': lambda: self.ti.sma(df['close'], params.get('period', 20)),
            'EMA': lambda: self.ti.ema(df['close'], params.get('period', 20)),
            'MACD': lambda: self.ti.macd(
                df['close'],
                params.get('fast', 12),
                params.get('slow', 26),
                params.get('signal', 9)
            ),
            'ADX': lambda: self.ti.adx(
                df['high'], df['low'], df['close'],
                params.get('period', 14)
            ),
            'PARABOLIC_SAR': lambda: self.ti.parabolic_sar(df['high'], df['low']),
            'AROON': lambda: self.ti.aroon(
                df['high'], df['low'],
                params.get('period', 25)
            ),

            # Momentum
            'RSI': lambda: self.ti.rsi(df['close'], params.get('period', 14)),
            'STOCHASTIC': lambda: self.ti.stochastic(
                df['high'], df['low'], df['close'],
                params.get('k_period', 14),
                params.get('d_period', 3)
            ),
            'WILLIAMS_R': lambda: self.ti.williams_r(
                df['high'], df['low'], df['close'],
                params.get('period', 14)
            ),
            'ROC': lambda: self.ti.roc(df['close'], params.get('period', 12)),
            'CCI': lambda: self.ti.cci(
                df['high'], df['low'], df['close'],
                params.get('period', 20)
            ),
            'MFI': lambda: self.ti.mfi(
                df['high'], df['low'], df['close'], df['volume'],
                params.get('period', 14)
            ),

            # Volatilitate
            'BOLLINGER_BANDS': lambda: self.ti.bollinger_bands(
                df['close'],
                params.get('period', 20),
                params.get('std_dev', 2.0)
            ),
            'ATR': lambda: self.ti.atr(
                df['high'], df['low'], df['close'],
                params.get('period', 14)
            ),
            'STD_DEV': lambda: self.ti.std_dev(df['close'], params.get('period', 20)),
            'KELTNER_CHANNELS': lambda: self.ti.keltner_channels(
                df['high'], df['low'], df['close'],
                params.get('period', 20),
                params.get('multiplier', 2.0)
            ),

            # Volum
            'OBV': lambda: self.ti.obv(df['close'], df['volume']),
            'VOLUME_SMA': lambda: self.ti.volume_sma(df['volume'], params.get('period', 20)),
            'VWAP': lambda: self.ti.vwap(df['high'], df['low'], df['close'], df['volume']),
            'CMF': lambda: self.ti.cmf(
                df['high'], df['low'], df['close'], df['volume'],
                params.get('period', 20)
            ),
        }

        if indicator.upper() not in indicator_map:
            raise ValueError(f"Indicator necunoscut: {indicator}")

        return indicator_map[indicator.upper()]()

    def calculeaza_toti_indicatorii(
        self,
        df: pd.DataFrame,
        indicatori: List[str],
        params_dict: Optional[Dict[str, Dict]] = None
    ) -> pd.DataFrame:
        """
        Calculează mai mulți indicatori și returnează un DataFrame.

        Args:
            df: DataFrame cu OHLCV
            indicatori: Lista de indicatori de calculat
            params_dict: Dict cu parametri pentru fiecare indicator

        Returns:
            DataFrame cu toți indicatorii
        """
        params_dict = params_dict or {}
        result = df.copy()

        for indicator in indicatori:
            params = params_dict.get(indicator, {})
            try:
                valori = self.calculeaza_indicator(indicator, df, params)

                if isinstance(valori, tuple):
                    # Indicator cu mai multe output-uri
                    for i, val in enumerate(valori):
                        result[f"{indicator}_{i}"] = val
                else:
                    result[indicator] = valori

            except Exception as e:
                print(f"Eroare la calculul {indicator}: {e}")
                result[indicator] = np.nan

        return result
