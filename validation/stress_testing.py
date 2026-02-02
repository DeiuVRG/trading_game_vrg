"""
Stress testing pentru strategii de trading.

Testează rezistența strategiilor în scenarii extreme:
- Criza financiară 2008
- Crash COVID 2020
- Dot-com burst 2000
- Scenarii custom
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from config.settings import STRESS_SCENARIOS, STRESS_TEST_SURVIVAL_THRESHOLD
from metrics.risk_adjusted import RiskAdjustedMetrics


@dataclass
class ScenarioResult:
    """Rezultatul unui scenariu de stress."""
    scenario_name: str
    max_drawdown: float
    survives: bool
    final_equity_ratio: float
    details: Optional[Dict] = None


@dataclass
class StressTestReport:
    """Raport complet de stress testing."""
    player_id: str
    scenarios_tested: int
    scenarios_passed: int
    overall_pass: bool
    results: List[ScenarioResult]
    weakest_scenario: Optional[str]
    average_drawdown: float


class StressScenarioGenerator:
    """
    Generează scenarii de stress pentru testare.
    """

    def __init__(self, scenarios: Dict = STRESS_SCENARIOS):
        self.predefined_scenarios = scenarios

    def get_scenario(self, name: str) -> Dict:
        """Obține un scenariu predefinit."""
        return self.predefined_scenarios.get(name, {})

    def generate_custom_scenario(
        self,
        name: str,
        market_drop: float,
        duration_days: int,
        volatility_multiplier: float = 2.0,
        recovery_rate: float = 0.0
    ) -> Dict:
        """
        Generează un scenariu custom.

        Args:
            name: Numele scenariului
            market_drop: Scăderea pieței (ex: -0.30 = -30%)
            duration_days: Durata în zile
            volatility_multiplier: Multiplicator volatilitate
            recovery_rate: Rata de recuperare zilnică după criză

        Returns:
            Dict cu parametrii scenariului
        """
        return {
            'name': name,
            'market_drop': market_drop,
            'duration_days': duration_days,
            'volatility_multiplier': volatility_multiplier,
            'recovery_rate': recovery_rate
        }

    def generate_market_returns(
        self,
        scenario: Dict,
        base_volatility: float = 0.01
    ) -> np.ndarray:
        """
        Generează returnuri de piață pentru un scenariu.

        Args:
            scenario: Parametrii scenariului
            base_volatility: Volatilitatea zilnică de bază

        Returns:
            Array cu returnurile zilnice simulate
        """
        duration = scenario.get('duration_days', 30)
        market_drop = scenario.get('market_drop', -0.20)
        vol_mult = scenario.get('volatility_multiplier', 2.0)

        # Returnul mediu zilnic pentru a atinge market_drop
        daily_return = market_drop / duration

        # Generează returns cu volatilitate crescută
        volatility = base_volatility * vol_mult
        returns = np.random.normal(daily_return, volatility, duration)

        return returns


class StressTester:
    """
    Execută stress tests pe strategii.
    """

    def __init__(
        self,
        survival_threshold: float = STRESS_TEST_SURVIVAL_THRESHOLD
    ):
        self.survival_threshold = survival_threshold
        self.scenario_gen = StressScenarioGenerator()
        self.metrics = RiskAdjustedMetrics()

    def test_scenario(
        self,
        player: Any,
        scenario_name: str,
        scenario_params: Optional[Dict] = None
    ) -> ScenarioResult:
        """
        Testează un jucător într-un scenariu specific.

        Args:
            player: Jucătorul de testat
            scenario_name: Numele scenariului
            scenario_params: Parametri opționali (sau folosește predefinit)

        Returns:
            ScenarioResult cu rezultatul
        """
        # Obține parametrii scenariului
        if scenario_params is None:
            scenario_params = self.scenario_gen.get_scenario(scenario_name)

        if not scenario_params:
            # Scenariu necunoscut - generează unul generic
            scenario_params = self.scenario_gen.generate_custom_scenario(
                scenario_name,
                market_drop=-0.25,
                duration_days=30
            )

        # Simulează strategia în scenariu
        result = self._simulate_in_scenario(player, scenario_params)

        return result

    def _simulate_in_scenario(
        self,
        player: Any,
        scenario: Dict
    ) -> ScenarioResult:
        """Simulează strategia în scenariul dat."""
        # Generează market returns pentru scenariu
        market_returns = self.scenario_gen.generate_market_returns(scenario)

        # Obține ponderile și calculează strategy returns
        # (simplificat - presupunem corelație cu piața)
        correlation = 0.8  # Strategia e 80% corelată cu piața
        noise = np.random.normal(0, 0.005, len(market_returns))

        strategy_returns = correlation * market_returns + (1 - correlation) * noise

        # Ajustare bazată pe ponderi (strategii defensive au corelație mai mică)
        # Simplificat: verificăm dacă are indicatori defensivi
        defensive_indicators = ['ATR', 'BOLLINGER', 'RSI']
        has_defensive = any(
            ind.upper() in defensive_indicators
            for ind in player.indicatori
        )

        if has_defensive:
            strategy_returns *= 0.85  # Reduce impactul cu 15%

        # Calculează equity curve
        initial_equity = player.capital_initial
        equity_curve = initial_equity * np.cumprod(1 + strategy_returns)

        # Calculează max drawdown
        max_dd = self.metrics.max_drawdown(equity_curve)

        # Verifică supraviețuirea
        survives = max_dd > self.survival_threshold
        final_ratio = equity_curve[-1] / initial_equity if len(equity_curve) > 0 else 1.0

        return ScenarioResult(
            scenario_name=scenario.get('name', 'Unknown'),
            max_drawdown=max_dd,
            survives=survives,
            final_equity_ratio=final_ratio,
            details={
                'scenario_params': scenario,
                'min_equity': float(np.min(equity_curve)),
                'market_drop': scenario.get('market_drop', scenario.get('sp500_return', 0))
            }
        )

    def run_all_scenarios(self, player: Any) -> StressTestReport:
        """
        Rulează toate scenariile predefinite pe un jucător.

        Args:
            player: Jucătorul de testat

        Returns:
            StressTestReport cu rezultatele complete
        """
        results = []
        drawdowns = []

        for scenario_name, scenario_params in STRESS_SCENARIOS.items():
            # Adaugă numele în params dacă lipsește
            params = scenario_params.copy()
            params['name'] = scenario_name

            result = self.test_scenario(player, scenario_name, params)
            results.append(result)
            drawdowns.append(result.max_drawdown)

        # Calculează statistici
        scenarios_passed = sum(1 for r in results if r.survives)
        overall_pass = scenarios_passed == len(results)

        # Găsește cel mai slab scenariu
        if results:
            weakest = min(results, key=lambda r: r.max_drawdown)
            weakest_name = weakest.scenario_name
        else:
            weakest_name = None

        return StressTestReport(
            player_id=player.id,
            scenarios_tested=len(results),
            scenarios_passed=scenarios_passed,
            overall_pass=overall_pass,
            results=results,
            weakest_scenario=weakest_name,
            average_drawdown=np.mean(drawdowns) if drawdowns else 0
        )

    def compare_resilience(
        self,
        players: List[Any]
    ) -> Dict[str, StressTestReport]:
        """
        Compară reziliența mai multor jucători.

        Args:
            players: Lista de jucători

        Returns:
            Dict {player_id: StressTestReport}
        """
        reports = {}

        for player in players:
            report = self.run_all_scenarios(player)
            reports[player.id] = report

        return reports

    def rank_by_resilience(
        self,
        players: List[Any]
    ) -> List[tuple]:
        """
        Clasifică jucătorii după reziliență.

        Returns:
            Lista de (player_id, scor_reziliență) sortată descrescător
        """
        reports = self.compare_resilience(players)

        rankings = []
        for player_id, report in reports.items():
            # Scor: % scenarii trecute + bonus pentru drawdown mic
            pass_rate = report.scenarios_passed / max(report.scenarios_tested, 1)
            dd_bonus = 1 + report.average_drawdown  # DD e negativ, deci mai mic = mai bun

            score = pass_rate * 0.7 + dd_bonus * 0.3
            rankings.append((player_id, score, report))

        rankings.sort(key=lambda x: x[1], reverse=True)

        return [(pid, score) for pid, score, _ in rankings]
