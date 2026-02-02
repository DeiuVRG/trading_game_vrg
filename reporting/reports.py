"""
Generare rapoarte pentru jocul de trading.

Include:
- Raport câștigător
- Analiză comparativă
- Recomandări
- Export JSON/HTML
"""

import json
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
import numpy as np

from metrics.risk_adjusted import RiskAdjustedMetrics, PerformanceMetrics


@dataclass
class WinnerReport:
    """Raport pentru câștigător."""
    player_id: str
    method_description: str
    final_weights: Dict[str, float]
    performance_validation: Dict
    performance_test: Dict
    indicators_importance: Dict
    recommendations: List[str]


@dataclass
class ComparativeReport:
    """Raport comparativ pentru toți jucătorii."""
    rankings: List[Dict]
    winner_patterns: Dict
    common_mistakes: List[str]
    best_methods: List[str]
    best_indicators: List[str]


class ReportGenerator:
    """
    Generator de rapoarte pentru rezultatele jocului.
    """

    def __init__(self):
        self.metrics = RiskAdjustedMetrics()

    def generate_winner_report(
        self,
        winner: Any,
        validation_results: Dict,
        test_results: Dict
    ) -> WinnerReport:
        """
        Generează raport detaliat pentru câștigător.

        Args:
            winner: Jucătorul câștigător
            validation_results: Rezultatele pe validation set
            test_results: Rezultatele pe test set

        Returns:
            WinnerReport
        """
        # Calculează importanța indicatorilor
        importance = self._calculate_indicator_importance(winner)

        # Generează recomandări
        recommendations = self._generate_recommendations(winner, test_results)

        return WinnerReport(
            player_id=winner.id,
            method_description=winner.descrie_metoda() or "Nedeclarat",
            final_weights=winner.ponderi,
            performance_validation=validation_results,
            performance_test=test_results,
            indicators_importance=importance,
            recommendations=recommendations
        )

    def _calculate_indicator_importance(self, player: Any) -> Dict:
        """Calculează importanța fiecărui indicator."""
        importance = {}

        for indicator, weight in player.ponderi.items():
            # Scor de importanță bazat pe pondere și utilizare
            importance[indicator] = {
                'weight': weight,
                'rank': 0,  # Va fi calculat după sortare
                'category': self._get_indicator_category(indicator)
            }

        # Calculează rank-ul
        sorted_indicators = sorted(
            importance.items(),
            key=lambda x: x[1]['weight'],
            reverse=True
        )

        for rank, (indicator, _) in enumerate(sorted_indicators, 1):
            importance[indicator]['rank'] = rank

        return importance

    def _get_indicator_category(self, indicator: str) -> str:
        """Determină categoria unui indicator."""
        categories = {
            'trend': ['SMA', 'EMA', 'MACD', 'ADX', 'AROON'],
            'momentum': ['RSI', 'STOCHASTIC', 'WILLIAMS', 'ROC', 'CCI', 'MFI'],
            'volatility': ['BOLLINGER', 'ATR', 'STD', 'KELTNER'],
            'volume': ['OBV', 'VOLUME', 'VWAP', 'CMF']
        }

        indicator_upper = indicator.upper()
        for category, indicators in categories.items():
            if any(ind in indicator_upper for ind in indicators):
                return category

        return 'other'

    def _generate_recommendations(
        self,
        player: Any,
        test_results: Dict
    ) -> List[str]:
        """Generează recomandări bazate pe rezultate."""
        recommendations = []

        # Bazat pe numărul de indicatori
        n_indicators = len(player.indicatori)
        if n_indicators > 10:
            recommendations.append(
                f"Consideră reducerea numărului de indicatori de la {n_indicators} la 5-10 "
                "pentru a reduce riscul de overfitting"
            )
        elif n_indicators < 5:
            recommendations.append(
                "Consideră adăugarea mai multor indicatori pentru diversificare"
            )

        # Bazat pe performanță
        sharpe = test_results.get('sharpe_ratio', 0)
        if sharpe < 1.0:
            recommendations.append(
                "Sharpe Ratio sub 1.0 - consideră ajustarea strategiei pentru un raport risc/recompensă mai bun"
            )
        elif sharpe > 2.0:
            recommendations.append(
                "Sharpe Ratio excelent - monitorizează pentru posibil overfitting"
            )

        # Bazat pe drawdown
        max_dd = test_results.get('max_drawdown', 0)
        if max_dd < -0.25:
            recommendations.append(
                f"Max Drawdown de {max_dd:.1%} este ridicat - implementează stop-loss sau reduce leverage"
            )

        # Recomandări generale
        recommendations.append(
            "Monitorizează constant performanța în diferite regimuri de piață"
        )
        recommendations.append(
            "Recalibrează trimestrial, dar evită schimbări dramatice (>30%)"
        )

        return recommendations

    def generate_comparative_report(
        self,
        all_players: List[Any],
        final_rankings: List[tuple]
    ) -> ComparativeReport:
        """
        Generează raport comparativ pentru toți jucătorii.

        Args:
            all_players: Lista tuturor jucătorilor
            final_rankings: Clasamentul final

        Returns:
            ComparativeReport
        """
        # Rankings
        rankings = [
            {
                'rank': i + 1,
                'player_id': pid,
                'score': score,
                'eliminated': not any(p.id == pid and p.activ for p in all_players)
            }
            for i, (pid, score) in enumerate(final_rankings)
        ]

        # Pattern-uri câștigători (top 3)
        top_players = [p for p in all_players if p.id in [r[0] for r in final_rankings[:3]]]
        winner_patterns = self._identify_winner_patterns(top_players)

        # Greșeli comune la eliminați
        eliminated = [p for p in all_players if p.eliminat]
        common_mistakes = self._identify_common_mistakes(eliminated)

        # Cele mai bune metode
        best_methods = self._rank_methods(all_players, final_rankings)

        # Cei mai buni indicatori
        best_indicators = self._rank_indicators(top_players)

        return ComparativeReport(
            rankings=rankings,
            winner_patterns=winner_patterns,
            common_mistakes=common_mistakes,
            best_methods=best_methods,
            best_indicators=best_indicators
        )

    def _identify_winner_patterns(self, top_players: List[Any]) -> Dict:
        """Identifică pattern-uri comune la câștigători."""
        if not top_players:
            return {}

        # Indicatori comuni
        all_indicators = [set(p.indicatori) for p in top_players]
        common_indicators = set.intersection(*all_indicators) if all_indicators else set()

        # Ponderi medii
        avg_weights = {}
        for p in top_players:
            for ind, weight in p.ponderi.items():
                if ind not in avg_weights:
                    avg_weights[ind] = []
                avg_weights[ind].append(weight)

        avg_weights = {ind: np.mean(weights) for ind, weights in avg_weights.items()}

        # Număr mediu de indicatori
        avg_n_indicators = np.mean([len(p.indicatori) for p in top_players])

        return {
            'common_indicators': list(common_indicators),
            'average_weights': avg_weights,
            'avg_num_indicators': avg_n_indicators,
            'num_winners_analyzed': len(top_players)
        }

    def _identify_common_mistakes(self, eliminated: List[Any]) -> List[str]:
        """Identifică greșeli comune la jucătorii eliminați."""
        mistakes = []

        if not eliminated:
            return ["Nu există suficiente date despre eliminări"]

        # Analizează motivele eliminării
        reasons = {}
        for p in eliminated:
            reason = p.motiv_eliminare or "Necunoscut"
            reason_type = reason.split(':')[0] if ':' in reason else reason[:30]
            reasons[reason_type] = reasons.get(reason_type, 0) + 1

        for reason, count in sorted(reasons.items(), key=lambda x: x[1], reverse=True):
            if count >= 2:
                mistakes.append(f"{reason} ({count} jucători)")

        # Analizează caracteristici comune
        avg_indicators = np.mean([len(p.indicatori) for p in eliminated])
        if avg_indicators > 12:
            mistakes.append(f"Complexitate excesivă: media {avg_indicators:.1f} indicatori")

        return mistakes if mistakes else ["Nu s-au identificat pattern-uri clare de greșeli"]

    def _rank_methods(
        self,
        players: List[Any],
        rankings: List[tuple]
    ) -> List[str]:
        """Clasifică metodele după performanță."""
        method_scores = {}

        for player in players:
            method = player.descrie_metoda() or "Nedeclarat"
            # Găsește scorul în ranking
            score = next((s for pid, s in rankings if pid == player.id), 0)

            if method not in method_scores:
                method_scores[method] = []
            method_scores[method].append(score)

        # Calculează scorul mediu per metodă
        avg_scores = {
            method: np.mean(scores)
            for method, scores in method_scores.items()
        }

        # Sortează și returnează top 5
        sorted_methods = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)
        return [f"{method[:50]}... (scor: {score:.3f})"
                for method, score in sorted_methods[:5]]

    def _rank_indicators(self, top_players: List[Any]) -> List[str]:
        """Identifică cei mai buni indicatori."""
        indicator_weights = {}

        for player in top_players:
            for ind, weight in player.ponderi.items():
                if ind not in indicator_weights:
                    indicator_weights[ind] = []
                indicator_weights[ind].append(weight)

        # Calculează media și frecvența
        indicator_scores = {}
        for ind, weights in indicator_weights.items():
            avg_weight = np.mean(weights)
            frequency = len(weights) / len(top_players)
            indicator_scores[ind] = avg_weight * frequency

        # Sortează
        sorted_indicators = sorted(
            indicator_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [f"{ind} (scor: {score:.3f})" for ind, score in sorted_indicators[:10]]


class ReportExporter:
    """
    Exportă rapoartele în diferite formate.
    """

    @staticmethod
    def to_json(report: Any, filepath: str):
        """Exportă raportul în JSON."""
        if hasattr(report, '__dict__'):
            data = asdict(report) if hasattr(report, '__dataclass_fields__') else report.__dict__
        else:
            data = report

        # Convertește numpy types
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert_numpy(i) for i in obj]
            return obj

        data = convert_numpy(data)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)

    @staticmethod
    def to_text(report: Any, filepath: str):
        """Exportă raportul în text simplu."""
        lines = []

        if isinstance(report, WinnerReport):
            lines.append("=" * 60)
            lines.append("RAPORT CÂȘTIGĂTOR")
            lines.append("=" * 60)
            lines.append(f"\nJucător: {report.player_id}")
            lines.append(f"Metodă: {report.method_description}")
            lines.append("\nPonderi finale:")
            for ind, weight in sorted(report.final_weights.items(), key=lambda x: x[1], reverse=True):
                lines.append(f"  {ind}: {weight:.3f}")
            lines.append("\nRecomandări:")
            for rec in report.recommendations:
                lines.append(f"  - {rec}")

        elif isinstance(report, ComparativeReport):
            lines.append("=" * 60)
            lines.append("RAPORT COMPARATIV")
            lines.append("=" * 60)
            lines.append("\nClasament final:")
            for r in report.rankings[:10]:
                status = "ELIMINAT" if r['eliminated'] else "ACTIV"
                lines.append(f"  {r['rank']}. {r['player_id']}: {r['score']:.3f} ({status})")
            lines.append("\nCei mai buni indicatori:")
            for ind in report.best_indicators[:5]:
                lines.append(f"  - {ind}")

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

    @staticmethod
    def generate_summary(
        winner_report: WinnerReport,
        comparative_report: ComparativeReport
    ) -> str:
        """Generează un rezumat text al rezultatelor."""
        summary = []

        summary.append("=" * 60)
        summary.append("REZUMAT JOC DE TRADING COMPETITIV")
        summary.append("=" * 60)

        summary.append(f"\n🏆 CÂȘTIGĂTOR: {winner_report.player_id}")
        summary.append(f"   Metodă: {winner_report.method_description[:50]}...")

        summary.append("\nTop 3 Indicatori folosiți:")
        sorted_weights = sorted(
            winner_report.final_weights.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]
        for ind, weight in sorted_weights:
            summary.append(f"   - {ind}: {weight:.1%}")

        summary.append("\nClasament top 5:")
        for r in comparative_report.rankings[:5]:
            summary.append(f"   {r['rank']}. {r['player_id']}: {r['score']:.3f}")

        if comparative_report.common_mistakes:
            summary.append("\nGreșeli frecvente:")
            for mistake in comparative_report.common_mistakes[:3]:
                summary.append(f"   - {mistake}")

        return '\n'.join(summary)
