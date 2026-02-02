"""
Sistem de scorare compozită pentru evaluarea și clasarea jucătorilor.

Include:
- Scor compozit risk-adjusted
- Penalizare pentru complexitate
- Evaluare pe regimuri de piață
- Scor final lunar (pentru eliminări)
- Scor final test set (pentru câștigător)
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

from config.settings import (
    METRICS_CONFIG,
    COMPLEXITY_PENALTIES,
    MARKET_REGIMES,
    FINAL_SCORE_WEIGHTS
)
from metrics.risk_adjusted import RiskAdjustedMetrics, PerformanceMetrics


@dataclass
class CompositeScore:
    """Container pentru scorul compozit și componentele sale."""
    scor_total: float
    sharpe_component: float
    sortino_component: float
    calmar_component: float
    win_rate_component: float
    profit_factor_component: float
    complexity_penalty: float
    regime_adjustment: float


@dataclass
class RegimePerformance:
    """Performanța pe un regim de piață specific."""
    regime: str
    scor: float
    returns: np.ndarray
    num_periods: int


class ComplexityRegularizer:
    """
    Aplică penalizări pentru complexitate.

    Principiul Occam's Razor: strategiile simple sunt preferabile
    deoarece sunt mai probabil să funcționeze în realitate.
    """

    def __init__(self, penalties: Dict[Tuple[int, int], float] = COMPLEXITY_PENALTIES):
        self.penalties = penalties

    def calculeaza_penalizare(self, numar_indicatori: int) -> float:
        """
        Calculează penalizarea pentru numărul de indicatori.

        Args:
            numar_indicatori: Numărul de indicatori folosiți

        Returns:
            Penalizare ca fracție (ex: 0.05 = 5% penalizare)
        """
        for (min_ind, max_ind), penalty in self.penalties.items():
            if min_ind <= numar_indicatori <= max_ind:
                return penalty

        # Dacă depășește maximul, penalizare maximă
        return max(self.penalties.values())

    def aplica_penalizare(
        self,
        scor: float,
        numar_indicatori: int
    ) -> Tuple[float, float]:
        """
        Aplică penalizarea la un scor.

        Args:
            scor: Scorul înainte de penalizare
            numar_indicatori: Numărul de indicatori

        Returns:
            Tuple (scor_ajustat, penalizare_aplicată)
        """
        penalty = self.calculeaza_penalizare(numar_indicatori)
        scor_ajustat = scor * (1 - penalty)

        return scor_ajustat, penalty


class RegimeEvaluator:
    """
    Evaluează performanța pe diferite regimuri de piață.

    O strategie robustă trebuie să funcționeze în:
    - Bull markets
    - Bear markets
    - High volatility
    - Low volatility
    - Sideways markets
    """

    def __init__(self, config: Any = MARKET_REGIMES):
        self.config = config
        self.metrics = RiskAdjustedMetrics()

    def identifica_regimuri(
        self,
        sp500_returns: np.ndarray,
        vix_data: Optional[np.ndarray] = None
    ) -> Dict[str, List[int]]:
        """
        Clasifică fiecare perioadă în regimuri de piață.

        Args:
            sp500_returns: Returnurile lunare S&P 500
            vix_data: Valorile VIX (opțional)

        Returns:
            Dict cu listele de indici pentru fiecare regim
        """
        regimuri = {
            'bull_market': [],
            'bear_market': [],
            'high_volatility': [],
            'low_volatility': [],
            'sideways': []
        }

        # Calculează trend pe fereastră de 3 luni
        window = 3
        for i in range(window, len(sp500_returns)):
            trend_3m = np.sum(sp500_returns[i-window:i])  # Return cumulat 3 luni
            trend_annualized = trend_3m * 4  # Anualizat (4 trimestre/an)

            # Clasificare bazată pe volatilitate (dacă disponibilă)
            if vix_data is not None and i < len(vix_data):
                vix = vix_data[i]
                if vix > self.config.HIGH_VOLATILITY_VIX:
                    regimuri['high_volatility'].append(i)
                elif vix < self.config.LOW_VOLATILITY_VIX:
                    regimuri['low_volatility'].append(i)

            # Clasificare bazată pe trend
            if trend_annualized > self.config.BULL_MARKET_THRESHOLD:
                regimuri['bull_market'].append(i)
            elif trend_annualized < self.config.BEAR_MARKET_THRESHOLD:
                regimuri['bear_market'].append(i)
            else:
                regimuri['sideways'].append(i)

        return regimuri

    def evalueaza_pe_regim(
        self,
        player_returns: np.ndarray,
        regimuri: Dict[str, List[int]]
    ) -> Dict[str, RegimePerformance]:
        """
        Evaluează performanța pe fiecare regim.

        Args:
            player_returns: Returnurile jucătorului
            regimuri: Dict cu regimurile identificate

        Returns:
            Dict cu performanța pe fiecare regim
        """
        performances = {}

        for regime, indices in regimuri.items():
            if len(indices) == 0:
                performances[regime] = RegimePerformance(
                    regime=regime,
                    scor=0.5,  # Scor neutru dacă nu există date
                    returns=np.array([]),
                    num_periods=0
                )
                continue

            # Extrage returnurile pentru acest regim
            regime_returns = player_returns[indices] if max(indices) < len(player_returns) else np.array([])

            if len(regime_returns) == 0:
                performances[regime] = RegimePerformance(
                    regime=regime,
                    scor=0.5,
                    returns=np.array([]),
                    num_periods=0
                )
                continue

            # Calculează Sharpe pentru acest regim
            sharpe = self.metrics.sharpe_ratio(regime_returns)
            scor = min(sharpe / 2.0, 1.0)  # Normalizat la [0, 1]
            scor = max(scor, 0)  # Nu permite valori negative

            performances[regime] = RegimePerformance(
                regime=regime,
                scor=scor,
                returns=regime_returns,
                num_periods=len(indices)
            )

        return performances

    def calculeaza_scor_multiregim(
        self,
        performances: Dict[str, RegimePerformance]
    ) -> float:
        """
        Calculează scorul multi-regim.

        Combină media cu worst-case pentru a penaliza
        strategiile care funcționează doar în anumite condiții.

        Args:
            performances: Performanța pe fiecare regim

        Returns:
            Scor multi-regim [0, 1]
        """
        scoruri = [p.scor for p in performances.values() if p.num_periods > 0]

        if len(scoruri) == 0:
            return 0.5

        scor_mediu = np.mean(scoruri)
        scor_minim = min(scoruri)

        # 60% medie, 40% worst case
        return (
            self.config.AVERAGE_WEIGHT * scor_mediu +
            self.config.WORST_CASE_WEIGHT * scor_minim
        )


class CompositeScoreCalculator:
    """
    Calculator principal pentru scorul compozit.

    Combină:
    - Metrici risk-adjusted (Sharpe, Sortino, Calmar, Win Rate, Profit Factor)
    - Penalizare pentru complexitate
    - Evaluare pe regimuri de piață
    """

    def __init__(self, config: Any = METRICS_CONFIG):
        self.config = config
        self.metrics = RiskAdjustedMetrics()
        self.complexity = ComplexityRegularizer()
        self.regime_evaluator = RegimeEvaluator()

    def calculeaza_scor_compozit(
        self,
        returns: np.ndarray,
        equity_curve: np.ndarray,
        trades: List[Dict]
    ) -> float:
        """
        Calculează scorul compozit bazat pe metrici risk-adjusted.

        Args:
            returns: Returnurile
            equity_curve: Curba de equity
            trades: Lista de tranzacții

        Returns:
            Scor compozit [0, 1]
        """
        # Calculează metricile
        sharpe = self.metrics.sharpe_ratio(returns)
        sortino = self.metrics.sortino_ratio(returns)
        calmar = self.metrics.calmar_ratio(returns, equity_curve)
        win_rate = self.metrics.win_rate(trades)
        profit_factor = self.metrics.profit_factor(trades)

        # Normalizare și combinare
        scor = (
            self.config.SHARPE_WEIGHT * min(sharpe / self.config.SHARPE_NORMALIZER, 1.0) +
            self.config.SORTINO_WEIGHT * min(sortino / self.config.SORTINO_NORMALIZER, 1.0) +
            self.config.CALMAR_WEIGHT * min(calmar / self.config.CALMAR_NORMALIZER, 1.0) +
            self.config.WIN_RATE_WEIGHT * win_rate +
            self.config.PROFIT_FACTOR_WEIGHT * min(profit_factor / self.config.PROFIT_FACTOR_NORMALIZER, 1.0)
        )

        # Asigură că scorul e în [0, 1]
        return max(0, min(1, scor))

    def calculeaza_scor_compozit_detaliat(
        self,
        returns: np.ndarray,
        equity_curve: np.ndarray,
        trades: List[Dict]
    ) -> CompositeScore:
        """
        Calculează scorul compozit cu breakdown detaliat.

        Returns:
            CompositeScore cu toate componentele
        """
        sharpe = self.metrics.sharpe_ratio(returns)
        sortino = self.metrics.sortino_ratio(returns)
        calmar = self.metrics.calmar_ratio(returns, equity_curve)
        win_rate = self.metrics.win_rate(trades)
        profit_factor = self.metrics.profit_factor(trades)

        sharpe_comp = self.config.SHARPE_WEIGHT * min(sharpe / self.config.SHARPE_NORMALIZER, 1.0)
        sortino_comp = self.config.SORTINO_WEIGHT * min(sortino / self.config.SORTINO_NORMALIZER, 1.0)
        calmar_comp = self.config.CALMAR_WEIGHT * min(calmar / self.config.CALMAR_NORMALIZER, 1.0)
        win_rate_comp = self.config.WIN_RATE_WEIGHT * win_rate
        pf_comp = self.config.PROFIT_FACTOR_WEIGHT * min(profit_factor / self.config.PROFIT_FACTOR_NORMALIZER, 1.0)

        scor_total = sharpe_comp + sortino_comp + calmar_comp + win_rate_comp + pf_comp
        scor_total = max(0, min(1, scor_total))

        return CompositeScore(
            scor_total=scor_total,
            sharpe_component=sharpe_comp,
            sortino_component=sortino_comp,
            calmar_component=calmar_comp,
            win_rate_component=win_rate_comp,
            profit_factor_component=pf_comp,
            complexity_penalty=0.0,
            regime_adjustment=0.0
        )

    def calculeaza_scor_lunar(
        self,
        player: Any,
        luna: int,
        sp500_returns: Optional[np.ndarray] = None,
        vix_data: Optional[np.ndarray] = None
    ) -> float:
        """
        Calculează scorul final lunar (pentru eliminări).

        Args:
            player: Instanța jucătorului
            luna: Luna curentă
            sp500_returns: Returnurile S&P 500 (pentru regimuri)
            vix_data: Datele VIX (pentru regimuri)

        Returns:
            Scor final lunar [0, 1]
        """
        returns = player.get_returns_until(luna)
        equity_curve = player.get_equity_curve_until(luna)
        trades = player.get_trades_until(luna)

        # 1. Scor compozit risk-adjusted
        scor_compozit = self.calculeaza_scor_compozit(returns, equity_curve, trades)

        # 2. Ajustare pentru complexitate
        scor_ajustat, penalty = self.complexity.aplica_penalizare(
            scor_compozit,
            len(player.indicatori)
        )

        # 3. Evaluare multi-regim (după 6 luni)
        if luna >= 6 and sp500_returns is not None:
            regimuri = self.regime_evaluator.identifica_regimuri(sp500_returns, vix_data)
            regime_perfs = self.regime_evaluator.evalueaza_pe_regim(returns, regimuri)
            scor_regimuri = self.regime_evaluator.calculeaza_scor_multiregim(regime_perfs)

            scor_final = 0.7 * scor_ajustat + 0.3 * scor_regimuri
        else:
            scor_final = scor_ajustat

        return max(0, min(1, scor_final))


class FinalScoreCalculator:
    """
    Calculator pentru scorul final pe TEST SET.

    Combină:
    - Performanță pe test set (40%)
    - Semnificație statistică (25%)
    - Bate piața semnificativ (20%)
    - Supraviețuire stress test (15%)
    """

    def __init__(self, weights: Any = FINAL_SCORE_WEIGHTS):
        self.weights = weights
        self.composite = CompositeScoreCalculator()

    def calculeaza_scor_final(
        self,
        scor_test: float,
        is_significant: bool,
        beats_market: bool,
        pass_stress: bool
    ) -> float:
        """
        Calculează scorul final pentru determinarea câștigătorului.

        Args:
            scor_test: Scorul pe test set [0, 1]
            is_significant: Dacă e semnificativ statistic
            beats_market: Dacă bate piața semnificativ
            pass_stress: Dacă trece stress test

        Returns:
            Scor final [0, 1]
        """
        scor = (
            self.weights.TEST_PERFORMANCE * scor_test +
            self.weights.STATISTICAL_SIGNIFICANCE * float(is_significant) +
            self.weights.BEATS_MARKET * float(beats_market) +
            self.weights.STRESS_TEST * float(pass_stress)
        )

        return max(0, min(1, scor))

    def calculeaza_scor_final_detaliat(
        self,
        scor_test: float,
        is_significant: bool,
        beats_market: bool,
        pass_stress: bool
    ) -> Dict:
        """
        Calculează scorul final cu breakdown detaliat.

        Returns:
            Dict cu scorul și componentele
        """
        return {
            'scor_final': self.calculeaza_scor_final(
                scor_test, is_significant, beats_market, pass_stress
            ),
            'breakdown': {
                'test_performance': self.weights.TEST_PERFORMANCE * scor_test,
                'statistical_significance': self.weights.STATISTICAL_SIGNIFICANCE * float(is_significant),
                'beats_market': self.weights.BEATS_MARKET * float(beats_market),
                'stress_test': self.weights.STRESS_TEST * float(pass_stress)
            },
            'flags': {
                'is_statistically_significant': is_significant,
                'beats_market': beats_market,
                'passes_stress_test': pass_stress
            }
        }


class PlayerRanker:
    """
    Clasifică jucătorii după scor.
    """

    def __init__(self):
        self.scorer = CompositeScoreCalculator()

    def rank_players(
        self,
        players: List[Any],
        luna: int,
        sp500_returns: Optional[np.ndarray] = None
    ) -> List[Tuple[Any, float]]:
        """
        Clasifică jucătorii după scorul lunar.

        Args:
            players: Lista de jucători
            luna: Luna curentă
            sp500_returns: Returnurile S&P 500

        Returns:
            Lista de (jucător, scor) sortată descrescător
        """
        scores = []

        for player in players:
            if player.activ:
                scor = self.scorer.calculeaza_scor_lunar(
                    player, luna, sp500_returns
                )
                scores.append((player, scor))

        # Sortează descrescător după scor
        scores.sort(key=lambda x: x[1], reverse=True)

        return scores

    def get_scoruri_dict(
        self,
        players: List[Any],
        luna: int,
        sp500_returns: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Returnează scorurile ca dicționar {player_id: scor}.
        """
        ranked = self.rank_players(players, luna, sp500_returns)
        return {p.id: scor for p, scor in ranked}
