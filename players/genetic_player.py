"""
Jucător bazat pe Algoritm Genetic.

Folosește optimizare evolutivă pentru a găsi ponderile optime
ale indicatorilor tehnici prin maximizarea Sharpe Ratio.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import random

from core.player_base import PlayerBase, TradingDecision
from config.settings import INITIAL_CAPITAL
from metrics.risk_adjusted import RiskAdjustedMetrics


class Individual:
    """Reprezintă un individ (set de ponderi) în algoritm genetic."""

    def __init__(self, genes: np.ndarray):
        self.genes = genes
        self.fitness = 0.0

    def normalize(self):
        """Normalizează genele să însumeze 1."""
        total = np.sum(self.genes)
        if total > 0:
            self.genes = self.genes / total
        else:
            self.genes = np.ones_like(self.genes) / len(self.genes)

    def copy(self) -> 'Individual':
        """Creează o copie a individului."""
        new_ind = Individual(self.genes.copy())
        new_ind.fitness = self.fitness
        return new_ind


class GeneticOptimizer:
    """
    Optimizer bazat pe algoritm genetic pentru găsirea ponderilor optime.
    """

    def __init__(
        self,
        population_size: int = 50,
        generations: int = 100,
        mutation_rate: float = 0.2,
        crossover_rate: float = 0.8,
        tournament_size: int = 3,
        elite_size: int = 2
    ):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.tournament_size = tournament_size
        self.elite_size = elite_size

        self.metrics = RiskAdjustedMetrics()
        self.best_individual: Optional[Individual] = None
        self.history: List[float] = []

    def optimize(
        self,
        n_genes: int,
        fitness_function: callable
    ) -> np.ndarray:
        """
        Rulează optimizarea genetică.

        Args:
            n_genes: Numărul de gene (indicatori)
            fitness_function: Funcția de fitness (ponderi -> scor)

        Returns:
            Array cu ponderile optime
        """
        # Inițializare populație
        population = self._init_population(n_genes)

        # Evoluție
        for gen in range(self.generations):
            # Evaluare fitness
            for individual in population:
                individual.fitness = fitness_function(individual.genes)

            # Sortare după fitness
            population.sort(key=lambda x: x.fitness, reverse=True)

            # Salvează cel mai bun
            if self.best_individual is None or population[0].fitness > self.best_individual.fitness:
                self.best_individual = population[0].copy()

            self.history.append(self.best_individual.fitness)

            # Selecție, crossover, mutație
            new_population = []

            # Elitism - păstrează cei mai buni
            for i in range(self.elite_size):
                new_population.append(population[i].copy())

            # Generează restul populației
            while len(new_population) < self.population_size:
                # Selecție turneu
                parent1 = self._tournament_selection(population)
                parent2 = self._tournament_selection(population)

                # Crossover
                if random.random() < self.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                # Mutație
                self._mutate(child1)
                self._mutate(child2)

                # Normalizare
                child1.normalize()
                child2.normalize()

                new_population.append(child1)
                if len(new_population) < self.population_size:
                    new_population.append(child2)

            population = new_population

        return self.best_individual.genes

    def _init_population(self, n_genes: int) -> List[Individual]:
        """Inițializează populația."""
        population = []

        for _ in range(self.population_size):
            genes = np.random.random(n_genes)
            individual = Individual(genes)
            individual.normalize()
            population.append(individual)

        return population

    def _tournament_selection(self, population: List[Individual]) -> Individual:
        """Selecție prin turneu."""
        tournament = random.sample(population, self.tournament_size)
        winner = max(tournament, key=lambda x: x.fitness)
        return winner.copy()

    def _crossover(
        self,
        parent1: Individual,
        parent2: Individual
    ) -> Tuple[Individual, Individual]:
        """Crossover blend (BLX-alpha)."""
        alpha = 0.5
        n = len(parent1.genes)

        child1_genes = np.zeros(n)
        child2_genes = np.zeros(n)

        for i in range(n):
            min_val = min(parent1.genes[i], parent2.genes[i])
            max_val = max(parent1.genes[i], parent2.genes[i])
            range_val = max_val - min_val

            low = min_val - alpha * range_val
            high = max_val + alpha * range_val

            child1_genes[i] = random.uniform(max(0, low), high)
            child2_genes[i] = random.uniform(max(0, low), high)

        return Individual(child1_genes), Individual(child2_genes)

    def _mutate(self, individual: Individual):
        """Mutație Gaussiană."""
        for i in range(len(individual.genes)):
            if random.random() < self.mutation_rate:
                individual.genes[i] += np.random.normal(0, 0.1)
                individual.genes[i] = max(0, individual.genes[i])


class GeneticPlayer(PlayerBase):
    """
    Jucător care folosește Algoritm Genetic pentru:
    1. Optimizarea ponderilor indicatorilor
    2. Maximizarea Sharpe Ratio pe datele de training
    """

    def __init__(
        self,
        player_id: str,
        capital_initial: float = INITIAL_CAPITAL,
        population_size: int = 50,
        generations: int = 100,
        buy_threshold: float = 0.25,
        sell_threshold: float = -0.25
    ):
        super().__init__(player_id, capital_initial)

        # Parametri GA
        self.population_size = population_size
        self.generations = generations

        # Praguri trading
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

        # Optimizer
        self.optimizer = GeneticOptimizer(
            population_size=population_size,
            generations=generations
        )

        # Cache pentru backtest
        self._training_data: Optional[pd.DataFrame] = None

        # Setează descrierea metodei
        self.seteaza_metoda(
            f"Genetic Algorithm (pop={population_size}, gen={generations}) "
            f"pentru optimizarea ponderilor prin maximizare Sharpe Ratio"
        )

    def selecteaza_indicatori(self) -> List[str]:
        """Selectează indicatorii tehnici."""
        return [
            'RSI',
            'MACD',
            'BOLLINGER_BANDS',
            'EMA',
            'ADX'
        ]

    def calculeaza_ponderi_initiale(self, date_indicatori: Any) -> Dict[str, float]:
        """
        Calculează ponderile optime folosind Algoritm Genetic.

        Args:
            date_indicatori: DataFrame cu indicatorii

        Returns:
            Dict {indicator: pondere}
        """
        self._training_data = date_indicatori

        # Definește funcția de fitness
        def fitness_function(weights: np.ndarray) -> float:
            return self._evaluate_weights(weights, date_indicatori)

        # Rulează optimizarea
        optimal_weights = self.optimizer.optimize(
            n_genes=len(self.indicatori),
            fitness_function=fitness_function
        )

        # Convertește la dicționar
        ponderi = {}
        for i, indicator in enumerate(self.indicatori):
            ponderi[indicator] = float(optimal_weights[i])

        return ponderi

    def _evaluate_weights(
        self,
        weights: np.ndarray,
        data: Any
    ) -> float:
        """
        Evaluează un set de ponderi prin backtesting.

        Returns:
            Sharpe Ratio (fitness)
        """
        if not isinstance(data, pd.DataFrame):
            return 0.0

        try:
            # Simulează strategia cu aceste ponderi
            returns = self._backtest_strategy(weights, data)

            if len(returns) < 20:
                return 0.0

            # Calculează Sharpe Ratio
            sharpe = self.optimizer.metrics.sharpe_ratio(returns)

            # Penalizare pentru Sharpe negativ sau foarte mare (overfitting)
            if sharpe < 0:
                return sharpe * 0.5
            elif sharpe > 5:
                return 5.0

            return sharpe

        except Exception:
            return 0.0

    def _backtest_strategy(
        self,
        weights: np.ndarray,
        data: pd.DataFrame
    ) -> np.ndarray:
        """
        Simulează strategia pe date istorice.

        Returns:
            Array cu returnurile zilnice
        """
        if 'close' not in data.columns:
            return np.array([])

        # Normalizează ponderile
        weights = weights / np.sum(weights)

        # Calculează semnalul agregat
        signals = np.zeros(len(data))

        for i, indicator in enumerate(self.indicatori):
            # Găsește coloanele indicator
            cols = [c for c in data.columns if indicator.upper() in c.upper()]
            if cols:
                # Normalizează valorile indicatorului
                ind_values = data[cols[0]].values
                if not np.all(np.isnan(ind_values)):
                    ind_normalized = self._normalize_indicator(indicator, ind_values)
                    signals += weights[i] * ind_normalized

        # Convertește semnale în poziții
        positions = np.where(signals > self.buy_threshold, 1,
                           np.where(signals < self.sell_threshold, -1, 0))

        # Calculează returns
        price_returns = data['close'].pct_change().values

        # Strategy returns = position * price return (shifted)
        strategy_returns = positions[:-1] * price_returns[1:]

        # Elimină NaN și valori extreme
        strategy_returns = strategy_returns[~np.isnan(strategy_returns)]
        strategy_returns = np.clip(strategy_returns, -0.2, 0.2)

        return strategy_returns

    def _normalize_indicator(self, indicator: str, values: np.ndarray) -> np.ndarray:
        """Normalizează valorile unui indicator la [-1, 1]."""
        values = np.nan_to_num(values, nan=0.0)

        if indicator == 'RSI':
            # RSI: 0-100, normalize to [-1, 1]
            return (values - 50) / 50

        elif indicator == 'MACD':
            # Normalize by standard deviation
            std = np.std(values)
            if std > 0:
                return np.clip(values / (3 * std), -1, 1)
            return np.zeros_like(values)

        elif indicator == 'ADX':
            # ADX: 0-100, above 25 is strong trend
            return (values - 25) / 75

        else:
            # Generic normalization
            std = np.std(values)
            if std > 0:
                return np.clip((values - np.mean(values)) / (3 * std), -1, 1)
            return np.zeros_like(values)

    def decide_tranzactii_luna(
        self,
        luna: int,
        date_curente: Any,
        preturi_curente: Dict[str, float]
    ) -> List[TradingDecision]:
        """Decide tranzacțiile pentru luna curentă."""
        decizii = []

        # Calculează semnale pentru fiecare companie
        watchlist = list(preturi_curente.keys())[:15]

        for symbol in watchlist:
            semnal = self._calculeaza_semnal_companie(symbol, date_curente)

            if semnal > self.buy_threshold:
                pret = preturi_curente.get(symbol, 0)
                if pret > 0 and self.portfolio.cash > pret * 5:
                    cantitate = self._calculeaza_cantitate(semnal, pret)
                    decizii.append(TradingDecision(
                        actiune='BUY',
                        symbol=symbol,
                        cantitate=cantitate,
                        scor_semnal=semnal,
                        motivatie=f"GA optimized signal: {semnal:.3f}"
                    ))

            elif semnal < self.sell_threshold:
                if symbol in self.portfolio.pozitii:
                    pozitie = self.portfolio.pozitii[symbol]
                    if pozitie.cantitate > 0:
                        cantitate = max(1, int(pozitie.cantitate * abs(semnal)))
                        decizii.append(TradingDecision(
                            actiune='SELL',
                            symbol=symbol,
                            cantitate=cantitate,
                            scor_semnal=semnal,
                            motivatie=f"GA optimized signal: {semnal:.3f}"
                        ))

        # Asigură cel puțin o tranzacție
        if len(decizii) == 0:
            decizii = self._tranzactie_minima(preturi_curente)

        return decizii[:8]

    def _calculeaza_semnal_companie(
        self,
        symbol: str,
        date_curente: Any
    ) -> float:
        """Calculează semnalul agregat pentru o companie."""
        semnal = 0.0

        for indicator, pondere in self.ponderi.items():
            val_indicator = self._get_indicator_value(indicator, symbol, date_curente)
            semnal_indicator = self._normalize_indicator(
                indicator,
                np.array([val_indicator])
            )[0]
            semnal += pondere * semnal_indicator

        return np.clip(semnal, -1, 1)

    def _get_indicator_value(
        self,
        indicator: str,
        symbol: str,
        date_curente: Any
    ) -> float:
        """Obține valoarea curentă a unui indicator."""
        if not isinstance(date_curente, pd.DataFrame):
            return 0.0

        # Caută coloana indicatorului
        cols = [c for c in date_curente.columns if indicator.upper() in c.upper()]
        if cols and len(date_curente) > 0:
            val = date_curente[cols[0]].iloc[-1]
            return val if not pd.isna(val) else 0.0

        return 0.0

    def _calculeaza_cantitate(self, semnal: float, pret: float) -> int:
        """Calculează cantitatea de tranzacționat."""
        procent = min(abs(semnal), 0.5) * 0.15
        valoare = self.portfolio.cash * procent
        return max(1, int(valoare / pret))

    def _tranzactie_minima(
        self,
        preturi_curente: Dict[str, float]
    ) -> List[TradingDecision]:
        """Generează o tranzacție minimă."""
        for symbol, pret in sorted(preturi_curente.items(), key=lambda x: x[1]):
            if pret > 0 and self.portfolio.cash > pret * 2:
                return [TradingDecision(
                    actiune='BUY',
                    symbol=symbol,
                    cantitate=1,
                    scor_semnal=0.0,
                    motivatie="Tranzacție minimă"
                )]
        return []

    def recalculeaza_ponderi(self, date_disponibile: Any) -> Dict[str, float]:
        """Recalibrează ponderile cu GA."""
        # Rulează GA din nou cu date noi
        return self.calculeaza_ponderi_initiale(date_disponibile)
