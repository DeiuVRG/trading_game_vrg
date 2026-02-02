"""
Metrici risk-adjusted pentru evaluarea performanței.

Include:
- Sharpe Ratio
- Sortino Ratio
- Calmar Ratio
- Max Drawdown
- Win Rate
- Profit Factor
"""

import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from config.settings import METRICS_CONFIG


@dataclass
class PerformanceMetrics:
    """Container pentru toate metricile de performanță."""
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_return: float
    annualized_return: float
    volatility: float
    downside_volatility: float
    num_trades: int
    num_winning_trades: int
    num_losing_trades: int
    avg_win: float
    avg_loss: float
    largest_win: float
    largest_loss: float


class RiskAdjustedMetrics:
    """
    Calculator pentru metrici risk-adjusted.

    Acestea sunt metricile principale folosite pentru evaluarea
    și clasamentul jucătorilor în joc.
    """

    def __init__(
        self,
        risk_free_rate: float = METRICS_CONFIG.RISK_FREE_RATE,
        trading_days: int = METRICS_CONFIG.TRADING_DAYS_PER_YEAR
    ):
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days
        self.daily_risk_free = risk_free_rate / trading_days

    def sharpe_ratio(self, returns: np.ndarray) -> float:
        """
        Calculează Sharpe Ratio.

        Sharpe = (Mean Return - Risk Free Rate) / Std Dev of Returns

        Args:
            returns: Array cu returnurile zilnice

        Returns:
            Sharpe ratio anualizat

        Interpretare:
            < 1.0: Sub-optimal
            1.0 - 2.0: Bun
            > 2.0: Excelent
        """
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0

        excess_returns = returns - self.daily_risk_free
        sharpe = np.mean(excess_returns) / np.std(returns)

        # Anualizare
        return sharpe * np.sqrt(self.trading_days)

    def sortino_ratio(self, returns: np.ndarray) -> float:
        """
        Calculează Sortino Ratio.

        Similar cu Sharpe dar folosește doar deviația negativă (downside).
        Mai relevant pentru investitori - penalizează doar pierderile.

        Args:
            returns: Array cu returnurile zilnice

        Returns:
            Sortino ratio anualizat
        """
        if len(returns) == 0:
            return 0.0

        excess_returns = returns - self.daily_risk_free

        # Downside returns (doar cele negative)
        downside_returns = returns[returns < 0]

        if len(downside_returns) == 0:
            return float('inf')  # Fără pierderi = infinit de bun

        downside_std = np.std(downside_returns)
        if downside_std == 0:
            return 0.0

        sortino = np.mean(excess_returns) / downside_std

        # Anualizare
        return sortino * np.sqrt(self.trading_days)

    def max_drawdown(self, equity_curve: np.ndarray) -> float:
        """
        Calculează Maximum Drawdown.

        Cea mai mare scădere de la un peak la un trough.
        Măsoară worst-case scenario.

        Args:
            equity_curve: Array cu valorile portofoliului în timp

        Returns:
            Max drawdown ca fracție negativă (ex: -0.25 = -25%)

        Interpretare:
            > -10%: Excelent
            -10% to -25%: Acceptabil
            < -25%: Riscant
        """
        if len(equity_curve) == 0:
            return 0.0

        # Running maximum
        running_max = np.maximum.accumulate(equity_curve)

        # Drawdown la fiecare punct
        drawdown = (equity_curve - running_max) / running_max

        return float(np.min(drawdown))

    def drawdown_series(self, equity_curve: np.ndarray) -> np.ndarray:
        """
        Calculează seria completă de drawdown.

        Args:
            equity_curve: Array cu valorile portofoliului

        Returns:
            Array cu drawdown la fiecare punct
        """
        if len(equity_curve) == 0:
            return np.array([])

        running_max = np.maximum.accumulate(equity_curve)
        return (equity_curve - running_max) / running_max

    def calmar_ratio(
        self,
        returns: np.ndarray,
        equity_curve: np.ndarray
    ) -> float:
        """
        Calculează Calmar Ratio.

        Calmar = Annualized Return / |Max Drawdown|

        Măsoară reward-to-risk.

        Args:
            returns: Array cu returnurile
            equity_curve: Array cu equity curve

        Returns:
            Calmar ratio

        Interpretare:
            > 0.5: Bun
            > 1.0: Foarte bun
        """
        if len(returns) == 0:
            return 0.0

        annual_return = np.mean(returns) * self.trading_days
        max_dd = abs(self.max_drawdown(equity_curve))

        if max_dd == 0:
            return float('inf')

        return annual_return / max_dd

    def win_rate(self, trades: List[Dict]) -> float:
        """
        Calculează Win Rate (procentul de trades profitabile).

        Args:
            trades: Lista de trades cu 'profit' sau 'profit_loss'

        Returns:
            Win rate ca fracție (0-1)
        """
        if len(trades) == 0:
            return 0.0

        profitable = sum(
            1 for t in trades
            if t.get('profit', t.get('profit_loss', 0)) > 0
        )

        return profitable / len(trades)

    def profit_factor(self, trades: List[Dict]) -> float:
        """
        Calculează Profit Factor.

        Profit Factor = Gross Profit / Gross Loss

        Args:
            trades: Lista de trades

        Returns:
            Profit factor

        Interpretare:
            < 1.0: Pierdere netă
            1.0 - 1.5: Marginal
            > 1.5: Bun
            > 2.0: Excelent
        """
        if len(trades) == 0:
            return 0.0

        gross_profit = sum(
            t.get('profit', t.get('profit_loss', 0))
            for t in trades
            if t.get('profit', t.get('profit_loss', 0)) > 0
        )

        gross_loss = abs(sum(
            t.get('profit', t.get('profit_loss', 0))
            for t in trades
            if t.get('profit', t.get('profit_loss', 0)) < 0
        ))

        if gross_loss == 0:
            return float('inf') if gross_profit > 0 else 0.0

        return gross_profit / gross_loss

    def total_return(self, equity_curve: np.ndarray) -> float:
        """
        Calculează returnul total.

        Args:
            equity_curve: Array cu equity curve

        Returns:
            Return total ca fracție (ex: 0.25 = 25%)
        """
        if len(equity_curve) < 2:
            return 0.0

        return (equity_curve[-1] - equity_curve[0]) / equity_curve[0]

    def annualized_return(self, returns: np.ndarray) -> float:
        """
        Calculează returnul anualizat.

        Args:
            returns: Array cu returnurile zilnice

        Returns:
            Return anualizat
        """
        if len(returns) == 0:
            return 0.0

        return np.mean(returns) * self.trading_days

    def volatility(self, returns: np.ndarray) -> float:
        """
        Calculează volatilitatea anualizată.

        Args:
            returns: Array cu returnurile zilnice

        Returns:
            Volatilitate anualizată
        """
        if len(returns) == 0:
            return 0.0

        return np.std(returns) * np.sqrt(self.trading_days)

    def downside_volatility(self, returns: np.ndarray) -> float:
        """
        Calculează volatilitatea descendentă (doar pierderile).

        Args:
            returns: Array cu returnurile

        Returns:
            Downside volatility anualizată
        """
        downside = returns[returns < 0]

        if len(downside) == 0:
            return 0.0

        return np.std(downside) * np.sqrt(self.trading_days)

    def trade_statistics(self, trades: List[Dict]) -> Dict:
        """
        Calculează statistici detaliate ale trade-urilor.

        Args:
            trades: Lista de trades

        Returns:
            Dict cu statistici
        """
        if len(trades) == 0:
            return {
                'num_trades': 0,
                'num_winning': 0,
                'num_losing': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'largest_win': 0,
                'largest_loss': 0,
                'avg_trade': 0
            }

        profits = [
            t.get('profit', t.get('profit_loss', 0))
            for t in trades
        ]

        wins = [p for p in profits if p > 0]
        losses = [p for p in profits if p < 0]

        return {
            'num_trades': len(trades),
            'num_winning': len(wins),
            'num_losing': len(losses),
            'avg_win': np.mean(wins) if wins else 0,
            'avg_loss': np.mean(losses) if losses else 0,
            'largest_win': max(wins) if wins else 0,
            'largest_loss': min(losses) if losses else 0,
            'avg_trade': np.mean(profits)
        }

    def calculate_all_metrics(
        self,
        returns: np.ndarray,
        equity_curve: np.ndarray,
        trades: List[Dict]
    ) -> PerformanceMetrics:
        """
        Calculează toate metricile de performanță.

        Args:
            returns: Array cu returnurile
            equity_curve: Array cu equity curve
            trades: Lista de trades

        Returns:
            PerformanceMetrics cu toate metricile
        """
        trade_stats = self.trade_statistics(trades)

        return PerformanceMetrics(
            sharpe_ratio=self.sharpe_ratio(returns),
            sortino_ratio=self.sortino_ratio(returns),
            calmar_ratio=self.calmar_ratio(returns, equity_curve),
            max_drawdown=self.max_drawdown(equity_curve),
            win_rate=self.win_rate(trades),
            profit_factor=self.profit_factor(trades),
            total_return=self.total_return(equity_curve),
            annualized_return=self.annualized_return(returns),
            volatility=self.volatility(returns),
            downside_volatility=self.downside_volatility(returns),
            num_trades=trade_stats['num_trades'],
            num_winning_trades=trade_stats['num_winning'],
            num_losing_trades=trade_stats['num_losing'],
            avg_win=trade_stats['avg_win'],
            avg_loss=trade_stats['avg_loss'],
            largest_win=trade_stats['largest_win'],
            largest_loss=trade_stats['largest_loss']
        )

    def metrics_to_dict(self, metrics: PerformanceMetrics) -> Dict:
        """Convertește metricile în dicționar."""
        return {
            'sharpe_ratio': metrics.sharpe_ratio,
            'sortino_ratio': metrics.sortino_ratio,
            'calmar_ratio': metrics.calmar_ratio,
            'max_drawdown': metrics.max_drawdown,
            'win_rate': metrics.win_rate,
            'profit_factor': metrics.profit_factor,
            'total_return': metrics.total_return,
            'annualized_return': metrics.annualized_return,
            'volatility': metrics.volatility,
            'downside_volatility': metrics.downside_volatility,
            'num_trades': metrics.num_trades,
            'num_winning_trades': metrics.num_winning_trades,
            'num_losing_trades': metrics.num_losing_trades,
            'avg_win': metrics.avg_win,
            'avg_loss': metrics.avg_loss,
            'largest_win': metrics.largest_win,
            'largest_loss': metrics.largest_loss
        }


class MetricsEvaluator:
    """
    Evaluator de nivel înalt pentru metrici.
    Oferă interpretări și comparații.
    """

    def __init__(self):
        self.calculator = RiskAdjustedMetrics()
        self.config = METRICS_CONFIG

    def evaluate_quality(self, metrics: PerformanceMetrics) -> Dict[str, str]:
        """
        Evaluează calitatea metricilor.

        Returns:
            Dict cu evaluări text pentru fiecare metrică
        """
        evaluations = {}

        # Sharpe
        if metrics.sharpe_ratio >= self.config.EXCELLENT_SHARPE:
            evaluations['sharpe'] = 'EXCELENT'
        elif metrics.sharpe_ratio >= self.config.GOOD_SHARPE:
            evaluations['sharpe'] = 'BUN'
        else:
            evaluations['sharpe'] = 'SUB-OPTIMAL'

        # Max Drawdown
        if metrics.max_drawdown > self.config.ACCEPTABLE_MAX_DRAWDOWN:
            evaluations['max_drawdown'] = 'ACCEPTABIL'
        else:
            evaluations['max_drawdown'] = 'RISCANT'

        # Calmar
        if metrics.calmar_ratio >= self.config.GOOD_CALMAR:
            evaluations['calmar'] = 'BUN'
        else:
            evaluations['calmar'] = 'SUB-OPTIMAL'

        # Profit Factor
        if metrics.profit_factor >= self.config.GOOD_PROFIT_FACTOR:
            evaluations['profit_factor'] = 'BUN'
        elif metrics.profit_factor >= 1.0:
            evaluations['profit_factor'] = 'MARGINAL'
        else:
            evaluations['profit_factor'] = 'PIERDERE'

        # Win Rate
        if metrics.win_rate >= 0.6:
            evaluations['win_rate'] = 'BUN'
        elif metrics.win_rate >= 0.4:
            evaluations['win_rate'] = 'MEDIU'
        else:
            evaluations['win_rate'] = 'SLAB'

        return evaluations

    def compare_to_benchmark(
        self,
        metrics: PerformanceMetrics,
        benchmark_return: float,
        benchmark_volatility: float
    ) -> Dict:
        """
        Compară metricile cu un benchmark (ex: S&P 500).

        Args:
            metrics: Metricile strategiei
            benchmark_return: Returnul benchmark-ului
            benchmark_volatility: Volatilitatea benchmark-ului

        Returns:
            Dict cu comparații
        """
        return {
            'return_vs_benchmark': metrics.annualized_return - benchmark_return,
            'volatility_vs_benchmark': metrics.volatility - benchmark_volatility,
            'beats_benchmark': metrics.annualized_return > benchmark_return,
            'lower_volatility': metrics.volatility < benchmark_volatility,
            'information_ratio': (
                (metrics.annualized_return - benchmark_return) /
                abs(metrics.volatility - benchmark_volatility)
                if metrics.volatility != benchmark_volatility else 0
            )
        }
