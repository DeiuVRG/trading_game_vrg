"""
Validare statistică pentru performanța strategiilor.

Include:
- Bootstrap validation
- Permutation tests
- Confidence intervals
- Statistical significance testing
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass

from config.settings import STATISTICAL_VALIDATION
from metrics.risk_adjusted import RiskAdjustedMetrics


@dataclass
class BootstrapResult:
    """Rezultatul validării bootstrap."""
    observed_value: float
    mean_bootstrap: float
    std_bootstrap: float
    ci_lower: float
    ci_upper: float
    is_significant: bool
    p_value: float


@dataclass
class PermutationTestResult:
    """Rezultatul testului de permutare."""
    observed_difference: float
    p_value: float
    is_significant: bool
    effect_positive: bool


class BootstrapValidator:
    """
    Validare folosind metoda bootstrap.

    Verifică dacă performanța observată este semnificativă statistic.
    """

    def __init__(
        self,
        n_iterations: int = STATISTICAL_VALIDATION.BOOTSTRAP_ITERATIONS,
        confidence_level: float = STATISTICAL_VALIDATION.CONFIDENCE_LEVEL
    ):
        self.n_iterations = n_iterations
        self.confidence_level = confidence_level
        self.metrics = RiskAdjustedMetrics()

    def validate_sharpe(self, returns: np.ndarray) -> BootstrapResult:
        """
        Validează Sharpe Ratio folosind bootstrap.

        Args:
            returns: Array cu returnurile

        Returns:
            BootstrapResult cu rezultatul validării
        """
        if len(returns) < 20:
            return BootstrapResult(
                observed_value=0,
                mean_bootstrap=0,
                std_bootstrap=0,
                ci_lower=0,
                ci_upper=0,
                is_significant=False,
                p_value=1.0
            )

        # Calculează Sharpe observat
        observed_sharpe = self.metrics.sharpe_ratio(returns)

        # Bootstrap
        bootstrapped_sharpes = []
        n = len(returns)

        for _ in range(self.n_iterations):
            # Resample cu replacement
            sample_indices = np.random.choice(n, size=n, replace=True)
            sample_returns = returns[sample_indices]
            sharpe_sample = self.metrics.sharpe_ratio(sample_returns)
            bootstrapped_sharpes.append(sharpe_sample)

        bootstrapped_sharpes = np.array(bootstrapped_sharpes)

        # Statistici
        mean_bs = np.mean(bootstrapped_sharpes)
        std_bs = np.std(bootstrapped_sharpes)

        # Confidence Interval
        alpha = 1 - self.confidence_level
        ci_lower = np.percentile(bootstrapped_sharpes, alpha / 2 * 100)
        ci_upper = np.percentile(bootstrapped_sharpes, (1 - alpha / 2) * 100)

        # Semnificație: CI nu include 0
        is_significant = ci_lower > 0

        # P-value aproximativ
        p_value = np.mean(bootstrapped_sharpes <= 0)

        return BootstrapResult(
            observed_value=observed_sharpe,
            mean_bootstrap=mean_bs,
            std_bootstrap=std_bs,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            is_significant=is_significant,
            p_value=p_value
        )

    def validate_metric(
        self,
        returns: np.ndarray,
        metric_func: callable,
        null_value: float = 0
    ) -> BootstrapResult:
        """
        Validează o metrică arbitrară folosind bootstrap.

        Args:
            returns: Array cu returnurile
            metric_func: Funcția care calculează metrica
            null_value: Valoarea ipotezei nule

        Returns:
            BootstrapResult
        """
        if len(returns) < 20:
            return BootstrapResult(
                observed_value=0, mean_bootstrap=0, std_bootstrap=0,
                ci_lower=0, ci_upper=0, is_significant=False, p_value=1.0
            )

        observed = metric_func(returns)
        bootstrapped = []
        n = len(returns)

        for _ in range(self.n_iterations):
            sample = returns[np.random.choice(n, size=n, replace=True)]
            bootstrapped.append(metric_func(sample))

        bootstrapped = np.array(bootstrapped)
        alpha = 1 - self.confidence_level

        return BootstrapResult(
            observed_value=observed,
            mean_bootstrap=np.mean(bootstrapped),
            std_bootstrap=np.std(bootstrapped),
            ci_lower=np.percentile(bootstrapped, alpha / 2 * 100),
            ci_upper=np.percentile(bootstrapped, (1 - alpha / 2) * 100),
            is_significant=np.percentile(bootstrapped, alpha / 2 * 100) > null_value,
            p_value=np.mean(bootstrapped <= null_value)
        )


class PermutationTester:
    """
    Teste de permutare pentru compararea strategiilor.
    """

    def __init__(
        self,
        n_permutations: int = STATISTICAL_VALIDATION.BOOTSTRAP_ITERATIONS,
        p_threshold: float = STATISTICAL_VALIDATION.P_VALUE_THRESHOLD
    ):
        self.n_permutations = n_permutations
        self.p_threshold = p_threshold

    def test_vs_market(
        self,
        strategy_returns: np.ndarray,
        market_returns: np.ndarray
    ) -> PermutationTestResult:
        """
        Testează dacă strategia bate piața semnificativ.

        Args:
            strategy_returns: Returnurile strategiei
            market_returns: Returnurile pieței (benchmark)

        Returns:
            PermutationTestResult
        """
        # Asigură lungimi egale
        min_len = min(len(strategy_returns), len(market_returns))
        strategy_returns = strategy_returns[:min_len]
        market_returns = market_returns[:min_len]

        # Diferența observată
        observed_diff = np.mean(strategy_returns) - np.mean(market_returns)

        # Test de permutare
        combined = np.concatenate([strategy_returns, market_returns])
        permutation_diffs = []

        for _ in range(self.n_permutations):
            np.random.shuffle(combined)
            perm_strategy = combined[:min_len]
            perm_market = combined[min_len:]
            diff = np.mean(perm_strategy) - np.mean(perm_market)
            permutation_diffs.append(diff)

        permutation_diffs = np.array(permutation_diffs)

        # P-value (two-tailed)
        p_value = np.mean(np.abs(permutation_diffs) >= np.abs(observed_diff))

        return PermutationTestResult(
            observed_difference=observed_diff,
            p_value=p_value,
            is_significant=p_value < self.p_threshold,
            effect_positive=observed_diff > 0
        )

    def test_two_strategies(
        self,
        returns_a: np.ndarray,
        returns_b: np.ndarray
    ) -> PermutationTestResult:
        """
        Compară două strategii.

        Args:
            returns_a: Returnurile strategiei A
            returns_b: Returnurile strategiei B

        Returns:
            PermutationTestResult (A vs B)
        """
        return self.test_vs_market(returns_a, returns_b)


class StatisticalValidator:
    """
    Validator complet pentru evaluarea statistică a strategiilor.
    """

    def __init__(self):
        self.bootstrap = BootstrapValidator()
        self.permutation = PermutationTester()
        self.metrics = RiskAdjustedMetrics()

    def validate_strategy(
        self,
        returns: np.ndarray,
        market_returns: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Validare completă a unei strategii.

        Args:
            returns: Returnurile strategiei
            market_returns: Returnurile pieței (opțional)

        Returns:
            Dict cu toate rezultatele validării
        """
        results = {}

        # 1. Bootstrap pentru Sharpe
        sharpe_validation = self.bootstrap.validate_sharpe(returns)
        results['sharpe'] = {
            'observed': sharpe_validation.observed_value,
            'ci_95': (sharpe_validation.ci_lower, sharpe_validation.ci_upper),
            'is_significant': sharpe_validation.is_significant,
            'p_value': sharpe_validation.p_value
        }

        # 2. Bootstrap pentru Sortino
        sortino_validation = self.bootstrap.validate_metric(
            returns,
            self.metrics.sortino_ratio
        )
        results['sortino'] = {
            'observed': sortino_validation.observed_value,
            'ci_95': (sortino_validation.ci_lower, sortino_validation.ci_upper),
            'is_significant': sortino_validation.is_significant
        }

        # 3. Test vs market (dacă disponibil)
        if market_returns is not None:
            market_test = self.permutation.test_vs_market(returns, market_returns)
            results['vs_market'] = {
                'difference': market_test.observed_difference,
                'p_value': market_test.p_value,
                'is_significant': market_test.is_significant,
                'beats_market': market_test.effect_positive and market_test.is_significant
            }

        # 4. Rezumat
        results['summary'] = {
            'is_statistically_valid': sharpe_validation.is_significant,
            'beats_market': results.get('vs_market', {}).get('beats_market', False),
            'confidence_level': self.bootstrap.confidence_level
        }

        return results

    def compare_strategies(
        self,
        returns_dict: Dict[str, np.ndarray]
    ) -> Dict:
        """
        Compară mai multe strategii între ele.

        Args:
            returns_dict: {strategy_name: returns_array}

        Returns:
            Dict cu comparațiile
        """
        strategies = list(returns_dict.keys())
        comparisons = {}

        for i, strat_a in enumerate(strategies):
            for strat_b in strategies[i+1:]:
                result = self.permutation.test_two_strategies(
                    returns_dict[strat_a],
                    returns_dict[strat_b]
                )
                comparisons[f"{strat_a}_vs_{strat_b}"] = {
                    'difference': result.observed_difference,
                    'p_value': result.p_value,
                    'significant': result.is_significant,
                    'winner': strat_a if result.effect_positive else strat_b
                }

        return comparisons
